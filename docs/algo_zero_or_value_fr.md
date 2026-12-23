# L'algorithme de zero_or_value::Array

> English version: [algo_zero_or_value.md](algo_zero_or_value.md).

> État du code : début octobre 2026. La géométrie dynamique est détaillée dans
> [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md), la synchronisation sans verrou entre
> écrivains, compresseurs et lecteurs dans [synchronisation_dekker_fr.md](synchronisation_dekker_fr.md),
> la méthode de mesure dans [mesures_performance_fr.md](mesures_performance_fr.md), et l'index
> de la documentation dans [README.md](README.md). Ce document remplace l'ancienne présentation, qui décrivait
> une version antérieure (verrous par élément, __decalage_chunk global, taille de chunk fixée
> à 64, parallélisation « sans solution satisfaisante »). Les noms de fonctions et de fichiers
> cités sont ceux de l'arbre actuel ; en cas de doute, c'est le code qui fait foi.

***

## 1. Objectif

`zero_or_value::Array<T>` est un tableau découpé en **chunks** (blocs de taille fixe, une puissance de 2 ou un multiple de 64)
qui se **compressent** dès que tous leurs éléments valent l'une de **deux constantes** :

- la **première valeur** `first_value` (0, la valeur d'initialisation) ;
- une **seconde valeur**, **commune à tout le tableau**, déclarée par `set_second_value()`.

Un chunk compressé n'a pas de tampon propre : il pointe vers un tampon constant partagé.
Le gain mémoire vient de là.

Les trois variantes de la bibliothèque se distinguent par ce qu'elles savent compresser :

| variante | constantes compressibles | métadonnée de seconde valeur |
|---|---|---|
| `zero::Array` | `first_value` seulement | aucune |
| **`zero_or_value::Array`** | `first_value` **et une seconde valeur par tableau** | une entrée par tableau |
| `zero_any::Array` | `first_value` et **une seconde valeur par chunk** | une entrée par chunk |

`zero_or_value::Array` est donc le bon choix quand les données ont **une seule valeur dominante
non nulle** : ses métadonnées sont plus légères que celles de `zero_any`.

---

## 2. Utilisation

```cpp
zero_or_value::Array<double> arr(n);
arr.set_second_value(1.0);      // à déclarer avant les phases parallèles

#pragma omp parallel for
for (long i = 0; i < n; ++i)
    arr[i] = f(i);              // écriture : passe par un proxy

double s = std::as_const(arr)[i];   // lecture : renvoie un T
```

L'interface est proche d'un `std::vector` : `size()`, `resize()`, `at()`, itérateurs constants,
`swap()`, etc. Trois points diffèrent :

- **`operator[]` non constant renvoie un proxy** (`zero_or_value::Proxy<T>`, enveloppé dans un
  `ElementRef` sauf si le programme définit `CHUNK_LOOSE_ELEMENT_REF`), pas une référence. C'est par
  lui que passent toutes les écritures. Les opérateurs composés (`+=`, `*=`, …) sont
  redéfinis sur le proxy.
- **`set_second_value()` doit être appelé hors région parallèle**, avant les écritures : il
  enregistre la seconde valeur dans le registre et crée les listes de candidats à la
  compression pour cette valeur. Un tableau qui ne déclare jamais de seconde valeur se
  comporte comme un `zero::Array` (compression vers 0 seulement). Appelé sur un tableau qui a déjà
  une autre seconde valeur, il compresse les candidats en liste, puis redonne un tampon à chaque
  chunk compressé à l'ancienne valeur ; `set_second_value(T{})` revient à aucune seconde valeur.
- **Les opérations sur plages** (`fill_range`, `copy_range`, `fill_range_mt` dans
  `range_ops.h`) écrivent une plage en une décision par chunk, et
  `fill_range_mt` peut être appelée par plusieurs threads à la fois (section 10).

---

## 3. Géométrie : taille de chunk et découpage de l'indice

La taille de chunk est portée **par chaque tableau** (`size_policy_`, voir
`chunk_size_policy.h`), et non par une variable globale :

- **géométrie fixe** : la taille est une constante de compilation, une bibliothèque par
  taille (`chunk_zero_or_value_256`, …, liste `CHUNK_STATIC_SIZES`, la première donnant
  `CHUNK_DEFAULT_SIZE`) ;
- **géométrie dynamique** (`CHUNK_DYNAMIC`, bibliothèques `_dyn`) : la taille est fixée à
  l'exécution et peut **changer au cours de la vie du tableau** (`rechunk_to()`, section 9),
  jusqu'à `chunk_dyn_max_size` (4096 par défaut).

L'indice global `i` se décompose en deux opérations d'un cycle :

```cpp
const int chunk_index = i >> size_policy_.shift();   // numéro du chunk
const int elem_offset       = i &  size_policy_.modulo();     // position dans le chunk
```

---

## 4. Les états d'un chunk et les structures partagées

### 4.1 Trois états

Chaque `zero_or_value::Chunk<T>` contient essentiellement un pointeur atomique `values`. Selon sa cible,
le chunk est dans l'un de trois états :

| état | `values` pointe vers | test |
|---|---|---|
| compressé à la première valeur | le tampon constant `first_value_buffer_` (que des 0) | `is_first_value()` |
| compressé à la seconde valeur | le tampon constant `second_value_buffers[second_index]` | `is_second_value(second_index)` |
| matérialisé | un tampon privé, alloué pour ce chunk | `written(second_index)` |

Les tampons constants sont **alloués une seule fois** et partagés par tous les chunks
concernés. Leur taille est `const_buffer_size` (la taille de chunk en géométrie fixe,
`chunk_dyn_max_size` en géométrie dynamique). Il existe un tampon `second_value_buffer_` par seconde
valeur déclarée, repéré par un **indice** `second_index`.

> Attention : `zero_or_value::Chunk::written()` **sans argument** est réservé à `bool` et renvoie `false`
> pour tout autre type. Pour savoir si un chunk non booléen est matérialisé, il faut
> `written(second_index)` avec l'indice de la seconde valeur du tableau
> (`zero_or_value::Array::chunk_written(j)` le fait).

### 4.2 Le registre des secondes valeurs

La seconde valeur **n'est pas stockée dans le tableau** : elle vit dans le registre partagé
<tt>zero_or_value::Proxy\<T\>\::array_registry</tt>, indexé par l'**adresse** du tableau. Chaque entrée est un
triplet `ArrayInfo` :

```
(second_value, second_index, array_id)
```

- `second_index` : l'indice du tampon constant `second_value_buffer_` de cette valeur ;
- `array_id` : le numéro du tableau, qui indexe les tables de métadonnées par tableau
  (par exemple les drapeaux « déjà candidat à la compression »).

Le registre reste la source de vérité, mais chaque tableau en garde un **miroir**
(`zero_or_value::Array::array_info_`), relu (`sync_registry_mirror()`) après chaque endroit qui
écrit le registre : `create()`, `set_second_value()`, et les échanges d'identité de `swap()`, d'un
déplacement et du rechunk.
L'`operator[]` d'écriture **arme chaque proxy avec l'adresse de ce miroir**
(`registry_mirror()`, `arm_array_info()`) : le chemin d'écriture copie le triplet au lieu de
chercher dans le registre. En build de vérification (`any_check`), chaque lecture du miroir
est comparée au registre.

---

## 5. La lecture

L'opérateur de lecture renvoie une **valeur**, jamais une référence :

```cpp
CHUNK_FORCE_INLINE T operator[](IndexType i) const noexcept
{
    const int chunk_index = i >> size_policy_.shift();
    const int elem_offset       = i & size_policy_.modulo();
    const auto& chunk_t = chunk_list[chunk_index];
    sync_chunk(chunk_t, chunk_index, elem_offset);      // barrière de lecture (builds à threads)
    return chunk_t[elem_offset];
}
```

Lire un chunk compressé ne coûte rien de plus : on lit dans le tampon constant.

**La barrière de lecture** (`sync_chunk`, compilée à vide dans un build séquentiel ou avec
`CHUNK_PHASES=between`) garantit qu'une
lecture voit les écritures **différées** (section 7.3) déjà émises sur ce chunk :

1. un **filtre grossier** par chunk (le « dirty bitset ») : un bit à zéro signifie qu'aucune
   écriture différée n'a visé ce chunk depuis la dernière fin de phase, et la lecture se fait
   aussitôt. C'est le cas de loin le plus fréquent ;
2. sinon, le **compteur précis** d'opérations en attente du chunk décide s'il faut appliquer
   ces opérations (`reader_sync`) avant de lire.

Il existe aussi `operator()` const (même lecture, utile quand le contexte appellerait sinon
l'opérateur d'écriture) et `T& operator()(i)` non const, qui donne une référence brute dans
le tampon : **à n'utiliser que sur un chunk matérialisé**, puisqu'il contourne le proxy.

---

## 6. L'écriture

### 6.1 L'`operator[]` d'écriture : un proxy armé

```cpp
ProxyType element_proxy(this Derived& self, IndexType i) noexcept  // operator[] le renvoie, enveloppé dans un ElementRef
{
    const int chunk_index = self.chunk_index_of(i);
    const int elem_offset       = self.offset_in_chunk(i);
    ProxyType val = self.chunk_list[chunk_index][elem_offset];
    val.set_this_and_chunk_index(self.registry_key(), chunk_index, self.array_id_); // tableau, chunk, array_id
    val.arm_array_info(self.registry_mirror());                                 // zero_or_value : le miroir
    return val;
}
```

Le proxy sait donc, sans aucune recherche, **quel tableau**, **quel chunk**, **quelle
position** et **quel triplet de seconde valeur** il concerne. Il permet surtout de connaître
**la valeur écrite avant de décider** : si c'est une constante que le chunk contient déjà,
il n'y a rien à faire, et surtout rien à allouer.

### 6.2 L'affectation (`assign_impl`)

```cpp
const T* values_loc = chunk.values_load();

// 1. first_value sur un chunk déjà à first_value : rien à faire
if (is_first_value_equal_to(values_loc, v)) return v;

set_info_second_value_idx();   // second_value et second_index, depuis le miroir

// 2. second_value sur un chunk à second_value_buffer_, ou sur un élément qui la contient déjà :
//    rien à faire -- sauf si des écritures différées sont en attente sur le chunk
//    (une ancienne opération appliquée plus tard écraserait la valeur laissée en place)
if (!chunk.pending_any())
    if (v == second_value && (values_loc == chunk.second_value_ptr(second_index) || values_loc[elem_offset] == second_value))
        return v;

// 3. sinon : le corps de l'écriture, confié au moteur d'écriture
auto body = [this, &v] { mark_for_compression_if_needed(v); perform_core_assignment(v); };
const bool deferred = write_with_optional_lock_with_set_ptr(body);
if (deferred) { /* capturer l'opération pour l'appliquer plus tard (7.3) */ }
```

### 6.3 Le corps : `perform_core_assignment`

- **seconde valeur écrite dans un chunk à `first_value_buffer_`** : on matérialise le chunk
  (`create_value()`, pré-rempli de 0), puis on écrit la valeur ;
- **chunk compressé (l'une ou l'autre constante) et valeur différente** : on matérialise le
  chunk, pré-rempli **avec la constante qu'il quitte**, puis on écrit ;
- **chunk matérialisé** : simple écriture dans le tampon.

Dans les builds **séquentiels** seulement, des compteurs par chunk (nombre d'éléments égaux à
chaque constante) déclenchent directement la compression quand un chunk devient uniforme.
Dans les builds à threads (OpenMP ou std), ces compteurs n'existent pas : c'est la compression « en vol » de la section 8
qui s'en charge.

### 6.4 La matérialisation : `create_value`

1. prendre un tampon dans la **liste de réutilisation du thread** (tampons libérés par des
   compressions précédentes), ou en allouer un auprès de l'allocateur rapide
   (`fast_allocators`, section 9.1) ;
2. le **pré-remplir** avec la constante que le chunk quitte ;
3. le **publier par CAS** sur `values`. Le CAS refuse une transition incohérente (par
   exemple si un autre thread a matérialisé ou compressé le chunk entre-temps) ; le perdant
   rend son tampon.

---

## 7. Les écritures parallèles

L'ancienne version verrouillait chaque écriture. La version actuelle n'a **aucun verrou sur
le chemin d'écriture courant** : elle repose sur trois mécanismes.

### 7.1 Le moteur d'écriture et le protocole de Dekker asymétrique

Toutes les écritures passent par `ProxyBase::write_with_optional_lock_impl`
(`proxy_base_inline.h`). Le danger à éviter : un thread écrit dans le tampon d'un chunk
pendant qu'un compresseur le vole et le rend à la liste de réutilisation. Le moteur applique
un protocole de type **Dekker** entre écrivains et compresseurs
(`WriteCompressSyncPolicy`), sans aucun verrou :

- **côté écrivain (fréquent, léger)** : le thread publie l'adresse du chunk qu'il écrit dans
  son drapeau (`announce_write` : une écriture relâchée suivie d'une simple barrière de
  compilateur), **revérifie** que le chunk n'est pas réservé par une passe (sa marque
  `steal_mark_`, lue en *acquire*), écrit, puis baisse son drapeau (`end_write`). Si le chunk
  est réservé, l'écriture est différée (7.3) ;
- **côté compresseur (rare, lourd)** : il marque ses candidats, se déclare (`hard_inflight_`),
  appelle `membarrier`, qui fait exécuter une barrière complète à chaque cœur du processus et
  rend visibles toutes les annonces des écrivains, puis attend, de façon bornée, les seuls
  écrivains dont le drapeau désigne un chunk marqué. S'il attend trop, il renonce à sa passe.

L'un des deux côtés voit toujours l'autre : jamais les deux ne passent ensemble. Sans
`membarrier` (noyau trop ancien, seccomp, build TSan), la forme symétrique met une barrière
`seq_cst` des deux côtés. Sous OpenMP, une phase qui a passé plus de 10 % de son temps en appels à
`membarrier` est aussi suivie d'une phase symétrique (`CHUNK_DEKKER` impose une forme). Avec
`CHUNK_PHASES=between`, aucune passe ne tourne à côté d'une écriture : le moteur exécute directement
le corps, sans protocole ni écriture différée. L'algorithme, la preuve des deux formes, les
compteurs « garé » et « voleur » du compresseur et les deux autres usages de la même brique (vidages
et lecteurs) sont détaillés dans [synchronisation_dekker_fr.md](synchronisation_dekker_fr.md).

### 7.2 Le déroulé d'une écriture dans le moteur

```mermaid
flowchart TD
    A["zero_or_value::Proxy::assign_impl : corps prêt"] --> B{"application d'une opération<br/>différée en cours ?"}
    B -->|oui| B1["exécuter le corps directement"]
    B -->|non| C{"opérations différées<br/>en attente sur le chunk ?"}
    C -->|"d'autres threads"| C1["les appliquer (reader_sync)"]
    C -->|"les siennes"| C2["bloquer leur application pendant l'écriture"]
    C -->|non| D
    C1 --> D
    C2 --> D
    D{"compresseur en cours<br/>sur ce chunk ?"} -->|oui| D1["attente bornée<br/>(wait_out_compressor)"]
    D -->|non| E
    D1 --> E["announce_write (Dekker, côté écrivain)"]
    E --> F{"revérification :<br/>compresseur ?"}
    F -->|non| G["corps : marquage + perform_core_assignment"]
    G --> H["end_write"]
    H --> I["entretien : liste dangereuse ?<br/>trop d'opérations différées ?"]
    F -->|oui| J["end_write + écriture DIFFÉRÉE (7.3)"]
```

### 7.3 Les écritures différées

Quand un compresseur est en cours sur le chunk et que l'attente bornée n'a pas suffi,
l'écriture n'est pas perdue : elle est **capturée** (un contexte alloué dans un pool, qui
contient la position et l'opérande) et placée dans la file du thread. Elle sera **appliquée**
plus tard :

- par une **lecture** du chunk (barrière de lecture, section 5) ;
- aux **barrières** OpenMP : chaque rang vide sa propre file (`on_barrier_end`), avec OMPT ou
  `CHUNK_PHASES=auto` ; sinon là où le programme appelle `finalize_barrier_phase()` ;
- en **fin de région parallèle** (`on_parallel_end` / `finalize_parallel_phase`), par un
  vidage en série qui n'ouvre une région que s'il reste des opérations ;
- dans le chemin d'écriture lui-même, quand la file d'un thread dépasse un seuil.

L'application fige la géométrie de l'opération (en géométrie dynamique, un chunk est matérialisé à
**sa** taille, pas à celle du thread qui l'applique).

En fin de phase, le « dirty bitset » de chaque tableau (le filtre de la barrière de lecture,
section 5) est remis à zéro. Chaque bitset porte un mot supplémentaire, « au moins un bit a
été levé », que seule la mise en file d'une écriture différée lève : un tableau sans écriture
différée pendant la phase n'est pas réécrit. Sans ce mot, la remise à zéro réécrivait une ligne
de 128 octets par tranche de 64 chunks de chaque tableau, en série sur le maître, à chaque fin
de phase : ~21 s d'un run de ~30 s sur AMD Milan (GNU, 64 threads).

### 7.4 Les rappels OMPT

Avec OMPT, la bibliothèque s'accroche au runtime OpenMP : `on_implicit_task` (cache du rang
du thread), `on_barrier_end` et `on_parallel_end` (application des opérations différées et passes de
compression). Sans OMPT (libgomp), `CHUNK_PHASES` décide : `auto` fait les mêmes appels depuis les
points d'entrée de la libgomp, `between` n'en demande aucun, et avec `manual`, le défaut, le code
appelant encadre ses régions par `begin_parallel_phase()` / `finalize_parallel_phase()`
([getting_started_fr.md](getting_started_fr.md), section 5). Le travail de fin de région est mené
par le **maître**, après la région : les opérations différées restantes et la passe de compression
tournent sur une équipe, chaque rang sur ses propres listes ; le reste est séquentiel, et c'est là
qu'une étape coûteuse se voit d'abord (les autres threads attendent dans `gomp_barrier_wait_end`).

---

## 8. La compression « en vol »

### 8.1 Pourquoi

Même exemple que dans l'ancienne version, toujours valable :

```cpp
for (long i = 0; i < n; ++i)
    arr[i] = second_value;
```

À la construction, tous les chunks sont à `first_value_buffer_`. La première écriture de chaque chunk
le **matérialise** (il contient alors `1 0 0 0 …`). Sans compression pendant l'exécution, la
boucle finirait avec **tout le tableau alloué**, alors que chaque chunk est redevenu uniforme.
La compression en vol rend ces chunks à `second_value_buffer_` au fil de l'eau.

### 8.2 Les listes de candidats

Chaque thread tient une **liste de chunks candidats par seconde valeur** :

```
Manager::zero_or_value_candidates_map_thr[rang][second_value]
```

Chaque entrée porte `(chunk, chunk_index, array_id, nombre d'éléments)`. Le nombre d'éléments
est celui de la géométrie du tableau **au moment de la mise en file** : le thread qui
traitera l'entrée peut avoir une autre taille « ambiante » (après un rechunk).

**Mise en file** (`mark_for_compression_if_needed`, dans le corps de l'écriture) : un chunk
entre dans la liste quand l'écriture **fait passer un élément à l'une des deux constantes**
(`old != first && new == first`, ou `old != second && new == second`), avec deux filtres
placés avant :

- une **pré-vérification**, bon marché (`pre_check_mark_for_compression_strict`) : la
  valeur écrite est **l'une des deux constantes, quel que soit l'état du chunk**. Jusqu'en
  septembre 2026, elle n'admettait que l'écriture d'une constante sur un chunk déjà à
  l'autre constante ; un chunk matérialisé par une valeur quelconque puis réécrit élément
  par élément à une constante n'était alors jamais mis en file, et restait matérialisé.
  Le coût de l'élargissement n'est payé que par les écritures d'une constante : la
  recherche de la liste du rang (le filtre ci-dessous), une lecture de l'ancienne valeur,
  une comparaison et, à la première de chaque passe, la CAS du drapeau ;
- l'existence d'une **liste pour cette seconde valeur sur ce rang**
  (`has_candidate_list`). Tout tableau en a une : un tableau qui n'a jamais appelé
  `set_second_value()` est mis en file sous la clé `T{}`, dont son constructeur crée les
  listes (`register_no_second_value_key()`). Le test est une garde : il refuse une écriture
  avant la CAS du drapeau du chunk, car un refus après elle laisserait le drapeau levé et le
  chunk ne serait plus jamais mis en file.

Un drapeau atomique par chunk (« déjà candidat », `candidate_flags`,
indexé par `array_id`) garantit qu'un chunk n'est mis en file **qu'une fois** jusqu'à la
passe suivante.

Le drapeau a deux valeurs de plus à l'intérieur d'une passe : dès qu'elle a parcouru un
candidat, la passe met son drapeau à « restitué », avant que sa marque puisse être levée, et une
écriture qui rend un chunk constant entre-temps trouve cette valeur et se note sur le drapeau
(« écrit entre-temps ») au lieu de renoncer ; la passe remet ensuite le chunk en file
(`chunk/internal/queue_flag.h`). Sans cela, un tel chunk était retiré de toutes les listes et
restait matérialisé (F6, [formal_models_fr.md](formal_models_fr.md) section 8.8).

### 8.3 Le déclenchement

Quand la liste d'un thread dépasse une taille seuil
(`get_size_max_number_of_chunk_to_check_compress()`), elle est marquée **« dangereuse »**.
Après sa prochaine écriture réussie, c'est **ce thread** qui lance la passe, sur son chemin
lent (`run_slow_path` → `perform_compression`). Les passes ont aussi lieu en fin de phase
parallèle ; avec `CHUNK_PHASES=between`, seulement entre les régions.

`compress()`, hors région, vide les listes de candidats, puis parcourt le tableau à la recherche des
chunks uniformes qu'aucune écriture n'avait mis en liste. Dans une région, il ne fait que ce
parcours, partagé par l'équipe ; avec `CHUNK_PHASES=between`, il n'y fait rien.

### 8.4 La passe : `make_block_compression_impl`

```mermaid
flowchart TD
    A["liste (rang, second_value)"] --> B["vidage en cours : renoncer,<br/>sinon steal_mark de chaque candidat,<br/>puis protocole du compresseur<br/>(CompressionManager::start)"]
    B --> C["pour chaque entrée : figer la taille<br/>du chunk (n_elems de l'entrée)"]
    C --> D["classify_candidate : parcourir le chunk,<br/>puis queue_flag::hand_back"]
    D -->|"tout = first_value"| E["liste compressible_to_first"]
    D -->|"tout = second_value"| F["liste compressible_to_second"]
    D -->|"sinon"| G["rien : reste matérialisé"]
    E --> H["clear : rendre le tampon,<br/>values -> first_value_buffer_"]
    F --> I["clear : rendre le tampon,<br/>values -> second_value_buffers[second_index]"]
    H --> J["lever les marques et les drapeaux :<br/>écrit entre-temps -> remis en liste,<br/>sinon retiré de la liste, finish()"]
    I --> J
    G --> J
```

Le **parcours** (`classify_candidate`) ne concerne que les chunks matérialisés. Il
compare chaque élément aux deux constantes et s'arrête dès que les deux hypothèses sont
réfutées. Un chunk uniforme à 0 va dans `compressible_to_first`, un chunk uniforme à la seconde valeur
dans `compressible_to_second`.

La **libération** (famille `clear`) remet le tampon dans la liste de réutilisation du thread,
à la **taille propre du chunk**. C'est ce qui évite de ranger un tampon de 4096 éléments dans
la réserve des chunks de 512 quand la liste mélange un tableau et le tableau temporaire d'un
rechunk.

Avec les **marques de vol** (`use_chunk_steal_mark`), le compresseur marque les chunks qu'il
traite, et un écrivain n'attend que si **son** chunk est marqué, au lieu d'attendre la fin de
toute la passe.

---

## 9. Mémoire et géométrie dynamique

### 9.1 L'allocation des tampons

Les tampons de chunks viennent de `fast_allocators` : des **arènes de blocs** (slabs) par
rang et par taille de chunk, avec des **listes de réutilisation** alimentées par les
compressions. Un tampon libéré par un autre rang que son propriétaire est mis de côté
(« parked ») puis rendu à sa réserve d'origine. Les tableaux assez gros (dont les objets chunk
occupent au moins `alloc_affinity_min_bytes`, 16 Mio par défaut) peuvent avoir leur propre jeu
d'allocateurs (clé d'affinité), ce qui permet de restituer leur mémoire d'un bloc quand ils sont
reconstruits ou détruits ; les slabs vides retournent alors à l'arène des valeurs, toujours
résidents, pour les allocations suivantes.

Pour `zero_or_value`, ce jeu n'est créé qu'au **premier rechunk** du tableau (affinité paresseuse) :
chaque jeu coûte un slab entamé par rang et par taille, soit ~780 Mio sur les 16 tableaux de
`shrink_bench` à 64 threads, et un tableau jamais reconstruit n'en tire aucun bénéfice. Un
run dynamique consomme ainsi, au départ, exactement comme le statique à la même taille
(`zero_or_value` : 19 999 contre 20 009 Mo après l'initialisation). Détails et mesures : [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md) §5.

### 9.2 Le rechunk (géométrie dynamique)

`rechunk_to(new_size)` change la taille de chunk d'un tableau existant, par exemple sur
décision du **décideur** (`ChunkSizeAdvisor::analyze`, qui estime la mémoire à chaque taille
à partir de l'état des chunks). Les étapes :

1. à l'ancienne géométrie : vider les écritures différées du tableau, puis **compresser ses
   candidats** (le `compress()` de la variante, en série, sur le rang du thread appelant,
   chaque entrée avec son propre nombre d'éléments) avant de les retirer des listes. Ils
   étaient seulement retirés jusqu'en septembre 2026 : un chunk mis en file par l'écriture
   qui l'avait rendu uniforme restait alors matérialisé pendant la reconstruction, était
   recopié au lieu d'être replié, et n'était jamais remis en file. Mesuré sur
   `rechunk_validation` (1 thread) : `zero_or_value`, 0 → 2 408 chunks repliés et 7 107 → 4 701 restés
   matérialisés ;
2. vider les listes de réutilisation et préparer les réserves à la nouvelle taille ;
3. construire un **tableau temporaire** à la nouvelle taille (initialisation des chunks en
   parallèle) ;
4. le **remplir en parallèle** par tranches (`rechunk_refill`, ordonnancement
   `guided,16`) : un nouveau chunk dont toutes les sources
   sont à la première valeur est sauté ; sinon les valeurs sont relues puis réécrites par
   `copy_range`, et un nouveau chunk dont toutes les sources étaient compressées est
   **replié** tout de suite (`compress()` de la variante sur ce chunk, qui refuse si les
   constantes des sources diffèrent) ;
5. **échanger les identités** : `array_id` et les clés du registre changent de main, et le
   miroir est relu des deux côtés ;
6. détruire l'ancien stockage.

L'ancien stockage est détruit sous son propre identifiant (`array_id`), qui redevient libre
tout à la fin (`internal/array_ids.h`) : tout ce qui lui était indexé doit d'abord être **libéré**,
pas seulement vidé. Pour `zero_or_value`, ce sont
les indicateurs « en liste de compression » (un octet par chunk), libérés à la fin de
`clear_core()`, après la purge des candidats. Le seuil de déclenchement des passes de
compression et le budget des réserves, qui dépendent du nombre total de chunks, sont
recalculés à la destruction comme à la création. Les refus de `rechunk_to()`, le décideur, ses
critères et les résultats mesurés sont décrits dans [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md).

`CHUNK_LOG=rechunk=debug` affiche le temps de chaque phase, `CHUNK_LOG=memory=debug` les
compteurs de repliement.

---

## 10. Les opérations sur plages

`fill_range(a, first, last, v)` et `copy_range(a, first, last, src)` écrivent une plage en
prenant **une décision par chunk** : elles matérialisent le chunk par le chemin normal si
besoin, écrivent le reste **directement dans le tampon**, puis ne mettent en file que les
chunks qui **peuvent** être uniformes (premier, milieu et dernier éléments égaux) **à une
valeur que `zero_or_value` sait compresser** (la première valeur ou la seconde valeur du tableau).
Elles sont **séquentielles** : pas d'écrivain ni de compression concurrents sur le tableau.
Le rechunk passe par `copy_range` pour reconstruire le nouveau tableau.

Sur la variante zero_any, un chunk que `fill_range` couvre entièrement prend la valeur pour
constante **par son seul état** (`zero_any::Chunk::fill_constant_st`), quels que soient la valeur et
l'état du chunk : un chunk matérialisé passe par l'effacement de la compression elle-même
(`compress_to_constant` : tampon rendu, constante installée, sans balayage) ; un chunk compressé change de
constante sur place -- case de seconde valeur (enregistrée par `find_or_register_second_value`), type,
puis pointeur de valeurs, l'ordre que garde l'effacement. Aucun tampon n'est alloué, rempli, balayé
ni rendu, et rien n'est mis en file. La constante que le chunk tenait reste enregistrée : aucun
chunk n'y garde de référence, et `reclaim_second_values()` la libère dès qu'aucun chunk n'y pointe.

`copy_range` lit d'abord la plage source d'un chunk qu'elle couvre entièrement (premier, milieu
et dernier éléments, puis toute la plage s'ils concordent) : uniforme, le chunk prend cette
constante de la même façon ; mélangée, elle est copiée et le chunk reste matérialisé, sans mise
en file (la copie est la plage, donc mélangée elle aussi). Dans le rechunk, cela se fait sur les
nouveaux chunks propres à chaque thread, à la nouvelle géométrie, avant le repli, qui trouve
alors ces chunks constants et n'a plus rien à faire.

`fill_range_mt(a, first, last, v)` peut être appelée **par plusieurs threads à la fois**, sur
des indices disjoints (un chunk peut être partagé) : elle reprend, une fois par morceau de
chunk, les étapes du moteur d'écriture (section 7.2) :

1. opérations différées en attente sur le chunk → ce morceau passe par le chemin élément
   par élément ;
2. compresseur en cours sur le chunk → attente bornée, avant de s'annoncer ;
3. annonce comme écrivain (Dekker) ;
4. revérification (compresseur, opérations en attente, chunk toujours matérialisé) ; au
   moindre doute, retrait et chemin élément par élément ;
5. écriture directe dans le tampon ;
6. retrait ;
7. mise en file si le chunk peut être uniforme.

Un chunk non matérialisé est d'abord matérialisé par le chemin normal, **hors session** (une
écriture par proxy à l'intérieur de la session effacerait l'annonce du thread en se
retirant), et un chunk n'est **jamais libéré** par `fill_range_mt` : un autre thread peut
être en train d'écrire d'autres éléments de ce même tampon.

`copy_range_mt(a, first, last, src_first)` et `transform_range_mt(a, first, last, src_first, op)`
suivent les mêmes étapes (un seul moteur, `internal::store_range_mt`). Les valeurs d'un morceau
sont calculées dans un tampon par thread **avant l'étape 3** : le code de l'appelant -- un
itérateur, éventuellement sur un autre tableau chunké, ou `op` -- ne s'exécute jamais dans la
session, où un calcul long tiendrait le compresseur à l'écart et une écriture par proxy
effacerait l'annonce. La décision de mise en file regarde les valeurs du morceau lui-même :
toutes égales, et d'une valeur que la variante sait comprimer (un remplissage est un tel
morceau, la règle est donc celle de `fill_range_mt`).

**Trois points propres à `zero_or_value`**, corrigés en septembre 2026, qui justifiaient auparavant de
le laisser sur le chemin élément par élément :

- le test « ce chunk est-il matérialisé ? » doit appeler `written(second_index)` avec l'indice de
  seconde valeur du tableau (`internal::materialised(a, ch, second_index)`) : `written()` sans argument
  est réservé à `bool` et renvoie `false` pour les autres types ;
- la mise en file (`internal::queue_for_compression`) doit **charger la seconde valeur** avant
  d'ajouter le chunk (`set_info_on_chunk()`), puisque les listes de `zero_or_value` sont indexées par
  elle. Sans cela, les chunks aboutissaient dans la liste de `T{}`, qu'aucune passe ne vide ;
- en mode compteur (les builds serial), une écriture directe doit **recompter** les deux
  compteurs du chunk, `n_val_eq_first_value_` et `n_val_eq_second_value_`, que zero_or_value::Proxy tient
  sinon à jour écriture par écriture (`internal::resync_counters`, comme le compte des zéros de
  `zero`).

Seul `Array<bool>` reste sur le chemin élément par élément ; `BitArray` (chunks compactés bit à bit) a
le sien, qui écrit des mots entiers.

**La décision de mise en file dans les formes `_mt`** ne lit jamais un élément qu'un autre
thread peut être en train d'écrire, sauf sur `zero_any`. Pour `zero` et `zero_or_value`, elle ne regarde que
les valeurs du morceau lui-même : toutes égales, et égales à la première valeur (`zero`), ou à la
première ou à la seconde (`zero_or_value`), comme décide le chemin élément par élément. `zero_any` lit trois
éléments (0, S/2, S−1) pour savoir si le chunk peut être uniforme : il écrit ces éléments en
atomiques relâchés (`relaxed_element.h` : `fill_span_relaxed_edges`, `may_be_uniform_relaxed`),
ce qui rend la lecture sûre ; pour les types sans atomique sans verrou, il ne met en file qu'un
morceau qui couvre tout le chunk avec une seule valeur. Les formes à un seul thread
(`fill_range`, `copy_range`) lisent ces trois éléments en lectures ordinaires (`may_be_uniform`)
: aucun autre thread n'écrit le tableau pendant l'appel.

**Les valeurs fausses de septembre 2026.** Avec le chemin direct ouvert à `zero_or_value`,
`bench_and_test.py` a signalé sur Grace des valeurs fausses **après compression** :
`rechunk_validation_zero_or_value_dyn` (`scale-64-to-tgt`, POST-FAIL) et le mode check de
`shrink_bench_zero_or_value_256` (« is_second_value should be not »). Ce n'était pas une course entre
threads : le test de re-chunk échoue à l'identique sur un seul cœur dans le build serial Debug,
et les configurations en échec sur Grace étaient les serial. La cause était les compteurs du
troisième point ci-dessus : les chemins directs (`fill_range`, `copy_range`, qu'utilise la
reconstruction du re-chunk) écrivaient sans les mettre à jour, les comptes périmés atteignaient
la taille du chunk sur un chunk mixte, et la passe le repliait sur la première valeur, perdant
tous les éléments de la seconde. Depuis, les écritures directes recomptent les compteurs, et
les formes `_mt` écrivent dans une session annoncée au compresseur (étapes 3 à 6 ci-dessus),
sur `zero_or_value` comme sur les autres variantes. Exclure `zero_or_value` de `internal::raw_fillable_v`, le
repli envisagé à l'époque, n'est pas nécessaire.

**Octobre 2026 : normalement corrigé.** Les stores directs recomptent les compteurs, les formes
`_mt` écrivent dans une session annoncée, et `rechunk_validation` comme le mode check du banc
passent sur les variantes qui échouaient.

---

## 11. Variables d'environnement utiles

La liste complète, avec les macros et les options CMake, est dans
[reglages_developpeur_fr.md](reglages_developpeur_fr.md). Celles qui concernent le plus
`zero_or_value` :

| variable | effet |
|---|---|
| `CHUNK_LOG=rechunk=debug` | temps des phases du rechunk (`memory=debug` : repliements) |
| `CHUNK_LOG=ompt=info` | statistiques des régions de synchronisation (build OMPT) |
| `shrink_bench --rechunk_dry_run` | le décideur analyse et journalise, mais n'applique aucun rechunk (mesurer le coût des analyses ; `RechunkPolicy::dry_run`) |
| `shrink_bench --rechunk_max_coarsen <n>` | facteur maximal d'un grossissement (4 par défaut ; `RechunkPolicy::max_coarsen_factor`) |

Pour la validation, le crochet de test « écritures différées forcées »
(`chunk/internal/test_hooks.h`, compilé avec les tests de validation) envoie une écriture sur N
par le chemin différé ; `deferred_path_validation` l'active (N = 7). L'option de
compilation `CHUNK_FORCE_DEFER_EVERY=N` le force dans tout l'arbre (à utiliser à 32
threads au plus).

Options CMake liées aux performances des bancs :

| option | effet |
|---|---|
| `SHRINK_INTEL_LIBM` (ON) | x86-64, hors icpx : lie les exécutables à la libm d'Intel (`libimf`) si elle est trouvée (`CHUNK_INTEL_LIBM_DIR`, `$CMPLR_ROOT/lib`, ou à côté d'`icpx`). AMD Milan, GNU : 15,7 s → 12,4 s sur `shrink_bench_omp_zero_any_256` |
| `SHRINK_ARM_LIBM` (OFF) | aarch64, GNU/Clang : lie `libamath` d'ArmPL (`CHUNK_ARMPL_LIBM_DIR`). Aucun gain mesuré sur Grace (RHEL 9.6) ; conservée pour refaire la mesure (`-DSHRINK_ARM_LIBM=ON -DCHUNK_ARMPL_LIBM_DIR=<dir>`) |

---

## 12. Où lire le code

| sujet | fichiers |
|---|---|
| le tableau | `zero_or_value_array.h`, `internal/zero_or_value_array_inline.h`, `internal/second_value_array_base.h` |
| base commune, lecture, `operator[]` | `internal/array_chunk_base.h`, `internal/array_chunk_base_inline.h` |
| le chunk, matérialisation, compression | `zero_or_value_chunk.h`, `internal/zero_or_value_chunk_inline.h`, `internal/chunk_base.h` |
| le proxy d'écriture | `internal/zero_or_value_proxy.h`, `internal/zero_or_value_proxy_inline.h`, `internal/second_value_proxy_base.h` |
| le moteur d'écriture | `internal/proxy_base.h`, `internal/proxy_base_inline.h` |
| Dekker, écrivains / compresseurs | `internal/write_compress_sync_policy.h` (expliqué dans [synchronisation_dekker_fr.md](synchronisation_dekker_fr.md)) |
| lecteurs et récupération des tampons | `internal/read_reclaim.h` |
| compresseur, écritures différées | `internal/compression_manager.h` |
| géométrie | `internal/chunk_size_policy.h` |
| rechunk, décideur | `internal/array_chunk_rechunk_inline.h`, `internal/array_chunk_rechunk_refill.h`, `chunk_size_advisor.h` |
| opérations sur plages | `range_ops.h` |
| tests de validation | `examples/validation/` (`rechunk_validation`, `compress_roundtrip_validation`, `deferred_path_validation`, `pool_accounting_validation`, `fill_range_mt_validation`, …) |
