# Portage GPU : premier document de conception

> English version: [gpu_design.md](gpu_design.md).

> État : écrit en octobre 2026 avant tout prototype ; révisé en novembre 2026 après le
> prototype de l'étape 0 ([gpu/proto](../gpu/proto/README.md) : RTX A1000 du portable, puis
> GH200). Ce document fixe ce qu'un backend GPU de shrink-array devrait être, ce qu'il reprend
> de la version CPU et ce qu'il abandonne, et le plan pour trancher par la mesure. La section 13
> donne les chiffres de l'étape 0, portable, GH200 et MI300A. Les décisions
> marquées **(tranché par le prototype)** étaient ouvertes dans la première version. L'étape 1
> a commencé (fin de la section 13).

***

## 1. Objectif et périmètre

**Objectif.** Offrir sur GPU (NVIDIA et AMD) un tableau qui se lit et s'écrit dans un kernel
comme un tableau plat, `a(i)` / `a(i) = v`, et qui ne stocke pas ses chunks uniformes --
le même format de données et les mêmes garanties (sans perte, écriture en place, toute valeur
répétée compressée par `zero_any`) que la version CPU. Le gain visé est d'abord la **mémoire**
: 80 à 192 Go de HBM, c'est là que « 20 fois moins » change ce qu'un code peut traiter.

**Ce qui est dans le périmètre de cette première conception :**

- les trois variantes `zero`, `zero_or_value`, `zero_any`, et `pattern` (section 8), et le
  `bool` compacté bit à bit (`BitArray`, 8.5) ;
- géométrie fixe (S constante de compilation) d'abord, dynamique ensuite (section 9.3) ;
- un modèle d'exécution **par phases**, aligné sur les kernels (section 3) ;
- l'interopérabilité avec la version CPU : même format de chunk, transferts dans les deux
  sens, mode hybride sur les machines à mémoire cohérente (section 11).

**Ce qui n'est pas dans le périmètre :**

- faire tourner le code CPU existant sur GPU : la machinerie d'exécution (section 2) n'est
  pas portable et n'a pas à l'être ;
- les écritures concurrentes à une compression **à l'intérieur** d'un kernel ;
- un backend SYCL/Intel (possible via la couche de portabilité, non visé).

## 2. Ce qui se porte, ce qui ne se porte pas

La bibliothèque CPU a deux couches de natures très différentes :

| couche | contenu | sur GPU |
|---|---|---|
| **format** | table de chunks ; un chunk = tampon privé ou constante ; S puissance de 2 ou multiple de 64 ; indice `i >> shift`, `i & modulo` ; métadonnées par chunk | **se porte tel quel**, et s'y trouve même mieux qu'en CPU (section 4) |
| **sémantique d'accès** | lecture d'un chunk compressé = la constante ; écrire la constante d'un chunk compressé ne fait rien ; écrire autre chose matérialise, pré-rempli de la constante quittée ; compression des chunks redevenus uniformes ; rechunk par `copy_range` | **se porte** : c'est la définition du conteneur |
| **machinerie d'exécution** | Dekker asymétrique et `membarrier`, écritures différées par thread, barrière de lecture et dirty bitset, hazard pointers, OMPT, `thread_local`, `fast_allocators` (slabs par rang, arènes `mmap`), listes de réutilisation par thread, adaptateur TBB, registre des secondes valeurs sans verrou | **ne se porte pas**, et est remplacée par le modèle de la section 3 |

Les raisons, précises, pour lesquelles la troisième couche ne se porte pas :

- **pas de garantie de progression entre blocs** : un thread GPU qui attend un autre warp peut
  attendre un warp qui ne sera jamais ordonnancé tant qu'il occupe la place. Toute attente
  bornée inter-threads (`wait_out_compressor`, l'attente du compresseur sur les drapeaux)
  est interdite dans un kernel ;
- **pas d'équivalent de `membarrier`** (pas d'interruption inter-processeurs côté device) ;
  la forme symétrique à `seq_cst` existerait, mais sans garantie de progression elle ne sert à rien ;
- `std::atomic`, `thread_local`, `mmap`, les appels système n'existent pas en code device
  (nvcc) ; les atomiques device ont des **portées** (bloc, device, système) et, sous Kokkos,
  sont *relaxed* par définition ;
- les modèles GenMC de `formal/` vérifient le modèle C11 ; les modèles mémoire à portées
  (PTX, HSA) n'ont pas de vérificateur pratique. Un protocole fin à acquire/release dans un
  kernel ne pourrait pas être « vérifié plutôt que testé », ce qui est contraire à la règle de
  la bibliothèque.

## 3. Modèle d'exécution : un rôle par kernel

Les trois protocoles d'échange de la version CPU existent parce qu'une région OpenMP fait
tourner **en même temps** des écrivains, une passe de compression et des flushs, plus des
lecteurs purs contre le réemploi. Sur GPU l'exclusion est fournie par la **frontière de
kernel** : un kernel se termine, `fence`, le suivant commence. La conception repose sur un
seul invariant :

> **Invariant.** Pendant un kernel, les chunks d'un tableau ne sont touchés que par **un
> rôle** : lecteurs, ou écrivains, ou la passe de compression, ou la reconstruction du
> rechunk. Aucun tampon n'est repris pendant un kernel d'écriture ou de lecture.

| phase | rôle | conflit possible | règlement |
|---|---|---|---|
| kernel utilisateur en lecture | lecteurs | aucun | -- |
| kernel utilisateur en écriture | écrivains | plusieurs warps matérialisent le même chunk | une réservation du descripteur (CAS vers une marque « occupé »), un seul pré-remplissage, la publication ; les autres l'attendent (6.2) |
| `compress()` (fin de phase) | la passe | aucun : ni écrivain ni lecteur | vote par bloc + compaction (7) |
| `rechunk_to()` | hôte + kernels | aucun | séquence de phases (9.3) |

Conséquences :

- **personne n'attend en tenant une réservation** : la première version disait « personne
  n'attend jamais personne », avec une course au CAS où chaque warp pré-remplit son propre
  tampon et où le perdant lit celui du gagnant. Le prototype a mesuré cette course à 5,5× et
  25× une écriture plate lors d'une première écriture (6.2), et l'a remplacée par une
  réservation : les warps qui trouvent un chunk réservé attendent sa publication. L'attente
  se termine parce que le détenteur est résident et n'attend rien entre sa réservation et sa
  publication ; un warp publie ses propres réservations avant qu'aucun de ses lanes n'attende
  (6.2) ;
- la compression n'est plus « en vol » mais **en fin de phase** : la crête mémoire d'une
  phase est bornée par ce que cette phase matérialise (section 7.3 pour les atténuations) ;
- l'API de phases existe déjà côté CPU (`parallel_phase`, `begin_parallel_phase`,
  `finalize_parallel_phase`) ; côté GPU, la phase est le kernel, et `finalize` est
  `compress()` après le `fence` (section 12).

Le mot « phase » recouvre un kernel ou une suite de kernels de même rôle : plusieurs kernels
de lecture, ou plusieurs kernels d'écriture, peuvent s'enchaîner sans compression entre eux.

## 4. Le format device

### 4.1 Le descripteur de chunk

Côté CPU, un chunk est un pointeur atomique `values` (plus les portes de lecture/écriture
en OpenMP), qui pointe vers un tampon privé ou vers un tampon constant partagé. Sur GPU la
**constante est rangée dans le descripteur** : il n'y a plus de tampon constant, ni de
registre de secondes valeurs sur le chemin chaud.

```cpp
template <typename T>
struct ChunkDesc                 // 16 octets pour T de 8 octets au plus
{
    T*       buf;                // nullptr : compressé ; sinon tampon de S éléments
    T        constant;                // la constante du chunk compressé (ou quittée : 6.2)
    // zero : constant est toujours T{} ; zero_or_value : T{} ou la seconde valeur du tableau ;
    // zero_any : n'importe quelle valeur.  pattern : voir 8.4.
};
```

Pour `T` de 16 octets (`std::complex<double>`) le descripteur fait 24 octets, alignés à 32
**(à trancher : 32 octets alignés, ou pointeur tagué + table latérale ; mesurer)**. Le CAS de
matérialisation porte sur `buf` seul (8 octets) : `constant` n'est écrit que par la passe de
compression (section 7), jamais par un écrivain, donc jamais en concurrence avec un lecteur.

Le descripteur est un objet **trivialement copiable**, sans atomique dans son type : les
accès atomiques sont faits par `atomic_ref` de portée device sur `buf` aux seuls endroits qui
le changent. Il est donc partageable avec l'hôte (section 11).

### 4.2 Géométrie et alignement

S est une puissance de 2, **multiple de 64** (la taille d'un wavefront AMD ; 32 chez NVIDIA).
Les threads consécutifs d'un warp lisent des indices consécutifs : avec S ≥ 64 et des
tampons alignés, un warp tombe toujours **dans un seul chunk**. Trois propriétés en
découlent, qui rendent le format mieux adapté au GPU qu'au CPU :

- le descripteur est lu **une fois par warp** (même adresse pour tous les lanes : broadcast
  L1), pas une fois par thread ;
- le test `buf == nullptr` est **uniforme par warp** : aucune divergence ;
- les accès au tampon sont **coalescés** comme sur un tableau plat.

Taille de départ : 256 ou 1024 **(à trancher)**. Le GPU voudrait des chunks plus gros pour
amortir le descripteur et les atomiques (une matérialisation par chunk), la compression fine
les voudrait petits ; c'est le même arbitrage que la géométrie dynamique CPU (9.3).

### 4.3 Métadonnées par tableau

| donnée | taille | où |
|---|---|---|
| `ChunkDesc[n_chunks]` | 16 ou 24 o par chunk | device (ou mémoire cohérente, 11) |
| compteur de bump de l'arène, tête de pile des tampons libres | 2 mots | device |
| append-buffer des écritures non appliquées (6.4) | borné, réglé à la création | device |
| statistiques (`stats()`, chunks matérialisés, échecs d'arène) | quelques mots | device, relus par l'hôte en fin de phase |

Il n'y a **pas** de dirty bitset, pas de liste de candidats, pas de ligne « déjà en liste » :
la passe de compression regarde tous les chunks matérialisés (7.1), ce qui sur GPU coûte
moins qu'entretenir des listes.

## 5. La lecture

```cpp
__device__ T operator()(IndexT i) const noexcept
{
    const auto& d = desc_[i >> shift_];
    return d.buf ? d.buf[i & mask_] : d.constant;     // branchement uniforme par warp
}
```

Aucune barrière de lecture : il n'y a pas d'écriture différée à voir, puisque dans une phase
de lecture il n'y a pas d'écrivain, et que `compress()` et l'application de l'append-buffer
(6.4) sont terminés avant la phase.

Attente : 1,1 à 1,5 fois le temps d'un tableau plat sur un kernel limité par la bande
passante (une lecture de descripteur par warp, latence masquée par l'occupation), contre 1,9
mesuré côté CPU (`examples/access_cost`). **À mesurer en premier** (section 13) : c'est le
chiffre qui décide de tout.

## 6. L'écriture

### 6.1 Le proxy device

Comme en CPU, `a(i) = v` passe par un proxy qui connaît le tableau, le chunk et la position,
et qui **voit la valeur avant de décider**. Le proxy device est réduit à trois cas :

```cpp
__device__ void assign(T v)
{
    ChunkDesc<T>& d = desc_[nc];
    T* buf = atomic_load_acquire(d.buf);          // portée device ; marque « occupé » : 6.2
    if (buf == nullptr)
    {
        if (v == d.constant) return;                   // 1. la constante sur sa constante : rien
        buf = materialise(d);                     // 2. matérialiser (6.2), puis écrire
    }
    buf[pos] = v;                                 // 3. chunk matérialisé : écriture directe
}
```

Les cas 1 et 3 sont le chemin chaud, uniformes par warp, sans atomique de lecture-écriture.
La lecture de `buf` est un **acquire** (la première esquisse avait une lecture relaxed) :
sans lui, un écrivain peut écrire avant que le pré-remplissage du tampon qu'il voit soit
arrivé, et être écrasé par lui. Son coût ne se mesure pas (écriture dans un chunk
matérialisé : 0,82× et 1,08× une écriture plate). Les règles de
`zero_or_value` (« la seconde valeur sur un élément qui la contient déjà ») et de `zero_any`
(« découverte », « départ », `may_become_uniform`) servaient à alimenter les listes de candidats
: elles **disparaissent**, la passe de fin de phase n'a pas besoin de candidats. Il reste à
prendre en compte `+=` et les autres opérateurs composés, qui lisent avant d'écrire : même
cas, avec `v` calculée à partir de `d.constant` ou `buf[pos]`.

### 6.2 La matérialisation

1. **Agrégation par warp.** Les lanes du warp dont le chunk est le même (en pratique tous :
   4.2) élisent un lane (`__match_any_sync` / `__ballot`, `__activemask`) ; les autres
   attendent le résultat de l'élu par un shuffle. Une matérialisation par warp et par chunk,
   pas par thread.
2. **Allocation** : le lane élu prend un tampon dans la **pile des tampons libres** (rendus
   par les compressions précédentes, 7.2), sinon par **bump** sur l'arène du tableau
   (`atomicAdd` sur le compteur, un seul par tampon). Si l'arène est épuisée : 6.4.
3. **Pré-remplissage** du tampon avec `d.constant` : par **tout le warp** (S/32 éléments par lane,
   coalescé), pas par le seul élu.
4. **Publication par CAS** de `nullptr` → `buf` sur `d.buf`, portée device, `release` après
   le pré-remplissage (une `__threadfence()` avant le CAS, ou `atomic_ref::compare_exchange`
   avec `memory_order_release`). Le perdant **ne réessaie pas** : il lit le `buf` gagnant
   (`acquire`) et garde son tampon pour plus tard (6.3). Avec la réservation décrite plus
   bas, la publication est un store release, puisque le CAS de la réservation a déjà élu
   l'écrivain.
5. Tous les lanes écrivent leur valeur dans `buf`.

Pourquoi le pré-remplissage avant le CAS est sûr : tant que le CAS n'a pas eu lieu, le
tampon n'est visible de personne ; après, tout écrivain qui le voit a lu `buf` en `acquire`
et voit le pré-remplissage complet. Deux warps qui matérialisent le même chunk pré-remplissent
chacun leur tampon ; un seul est publié. Un lecteur n'existe pas pendant cette phase.

Ce sont exactement les mécanismes des tables de hachage GPU (allocation par bump, insertion
par CAS, agrégation par warp) : ils sont connus et portables sur CUDA et HIP.

**Ce que le prototype a trouvé : un chunk s'étend sur S/32 warps** (S/64 wavefronts).
L'agrégation par warp donne une matérialisation par warp, pas par chunk. Sur une première
écriture en grid-stride, 5,5 (S = 256) et 22,8 (S = 1024) warps par chunk perdent le CAS, chacun
après avoir pré-rempli un tampon entier pour rien : la première écriture coûte 5,5× et 25× une
écriture plate. Leurs tampons épuisaient en plus une arène dimensionnée à un tampon par chunk.
D'où une coordination par chunk, entre warps **(tranché par le prototype)** :

- **Réservation** (le mode par défaut du proxy) : le lane élu installe une **marque
  « occupé »** dans `d.buf` (une adresse mal alignée, jamais un tampon) par CAS depuis
  `nullptr`. Le gagnant prend un tampon, son groupe le pré-remplit, puis il le publie (store
  release). Un lane qui trouve la marque attend la publication, avec des pauses. On obtient un
  pré-remplissage par chunk, aucun tampon perdu, et une arène d'un tampon par chunk
  matérialisé. Première écriture : 2,2× (S = 256) et 3,4× (S = 1024). Le cas 1 de 6.1 reste
  valable sous la marque : la constante ne change pas avant la publication, et le
  pré-remplissage l'écrit.
- **Publier avant d'attendre.** Un warp à cheval sur deux chunks (une plage non alignée) a deux
  groupes. Dans la première version, un groupe tenait une réservation pendant que l'autre
  attendait. Avec la reconvergence SIMT, le détenteur pouvait rester bloqué derrière son voisin
  en attente, et deux warps dans cet état s'attendaient l'un l'autre. Mesuré : des attentes que
  seule la borne terminait, et une réécriture de plages 80× plus lente. Le warp passe
  maintenant par trois phases. Chaque groupe fait d'abord une tentative sans attendre. Les
  groupes qui ont réservé pré-remplissent et publient. Ce n'est qu'ensuite que les autres
  attendent, sans jamais réserver : une réservation relâchée parce que l'arène est épuisée
  envoie l'écriture dans l'append-buffer.
- **Une attente bornée.** Au-delà d'un nombre de pauses, l'écriture part dans l'append-buffer
  (6.4). La borne couvre un cas : deux appels à `assign()` sur des branches divergentes d'un
  même wavefront AMD, qui n'a pas d'ordonnancement indépendant des threads. Ce cas coûte un
  rejeu, pas un interblocage. Sur le MI300A, aucune attente n'a été abandonnée dans
  `proto_test` ni dans le banc ; un test de ce cas précis reste à écrire.
- **La course** (le schéma des étapes 1 à 4) reste dans le prototype comme référence. Ses
  perdants gardent leur tampon dans un **emplacement de réserve** par warp (un échange
  atomique), pour leur matérialisation suivante ; `compress()` reprend les réserves.
- **Les écritures alignées sur les chunks** (7.3, atténuation 2) évitent la question pour les
  boucles de la bibliothèque : un bloc par chunk.

### 6.3 Pile des tampons libres

Une pile LIFO de pointeurs, tête atomique, **sans ABA** parce qu'aucun pop ne se fait pendant
qu'un push est possible : les push n'ont lieu qu'en `compress()` (7.2). **(Tranché par le
prototype)** : aucun push pendant un kernel d'écriture. Avec la réservation (6.2), aucun
tampon n'est perdu : le bump ou le pop que fait une réservation sert toujours. Un tampon pris
pour rien arrive encore avec la course de référence, et quand deux blocs alignés partagent un
chunk (7.3). Il attend dans l'emplacement de réserve de son warp, que la matérialisation
suivante de ce warp réutilise. Un emplacement déjà occupé envoie son tampon dans une liste de
tampons perdus. Les emplacements et la liste sont rendus par `compress()`.

### 6.4 Épuisement de l'arène : l'append-buffer

Quand le bump dépasse l'arène, l'écriture n'est pas perdue : le lane écrit `(i, v)` dans un
**append-buffer** par tableau (`atomicAdd` sur son compteur, taille fixée à la création) et
lève un drapeau d'échec. C'est l'analogue GPU des écritures différées de la version CPU, à
une différence près : il n'y a **rien** qui les applique pendant le kernel. À la fin de la
phase, l'hôte lit le drapeau, fait `compress()`, **agrandit l'arène** (9.1), puis lance le
kernel d'application de l'append-buffer : une écriture par entrée, par le même proxy, avec
une arène qui suffit désormais.

Si l'append-buffer lui-même déborde, l'écriture est perdue et le tableau le sait : c'est une
**erreur** signalée par `finalize()`, pas un comportement silencieux. La taille de
l'append-buffer est un réglage du tableau (défaut proposé : 1 % de la taille de l'arène).

Deux écritures du même élément par deux threads dans un kernel sont une course de données
dans le programme utilisateur, sur GPU comme sur un `std::vector` : la bibliothèque ne les
ordonne pas, y compris entre une écriture directe et une entrée de l'append-buffer.

## 7. La compression de fin de phase

### 7.1 La passe

`compress()` est lancé par l'hôte après la phase d'écriture (après le `fence`). Un **bloc par
chunk matérialisé** (ou un warp par chunk pour S ≤ 1024, **à trancher par la mesure** ; le bloc
par chunk du prototype atteint 73 % (S = 256) et 99 % (S = 1024) de la bande passante de
lecture en flux quand tous les chunks se replient) :

1. chaque lane lit ses S/32 éléments et compare à `buf[0]` ;
2. vote `__all_sync` (réduction `&&` dans le bloc) ;
3. si uniforme à une valeur que la variante sait compresser (`zero` : `T{}` ; `zero_or_value`
   : `T{}` ou la seconde valeur ; `zero_any` : toute valeur) : `d.constant = buf[0]`, `d.buf =
   nullptr`, et le tampon est rendu (7.2).

La passe est bornée par la bande passante : relire tous les tampons matérialisés d'un tableau
de 10 Go prend quelques millisecondes à 3 To/s. Elle **remplace** à la fois la compression en
vol, les listes de candidats, les compteurs par chunk des builds série et `shrink_to_fit()`.

Pour ne pas relire ce qui n'a pas changé, un **bit « touché » par chunk** (levé en `relaxed`
par le premier écrivain du chunk dans la phase, remis à zéro par la passe) peut restreindre la
passe aux chunks écrits pendant la phase. Ce bit n'est pas un dirty bitset au sens CPU (il
ne conditionne aucune lecture) ; **à trancher** par la mesure sur un banc où peu de chunks
changent par phase.

### 7.2 Rendre les tampons

Les tampons des chunks compressés sont poussés sur la pile libre par un `atomicExch` de tête
par tampon, ou mieux, **compactés** d'abord (`cub::DeviceSelect` / `hipcub`) puis ajoutés en un
bloc. Un tampon rendu est réutilisé par la matérialisation suivante (6.2, étape 2) ; l'arène
ne grandit donc que si le nombre de chunks matérialisés **simultanément** grandit.

### 7.3 La crête mémoire d'une phase, et ses atténuations

Sans compression en vol, une phase qui écrit `second_value` sur tout un tableau à `T{}`
matérialise **tout** avant que `compress()` ne replie tout. Trois atténuations, par ordre
de préférence :

1. **Les kernels sont courts.** Un code GPU découpe déjà son travail en kernels ; la
   granularité de phase est le kernel, pas une région OpenMP de 2 000 itérations. C'est à
   l'utilisateur de mettre `compress()` là où il mettrait un `fence` de toute façon.
2. **Vote avant matérialisation.** Quand un bloc couvre un chunk entier (le cas des boucles
   régulières : S = 256, blocs de 256 threads alignés sur les chunks, ce que `parallel_for`
   de la section 12 garantit quand il peut), le bloc vote « toutes mes valeurs sont égales à
   `v` » **avant** de matérialiser : si oui, il écrit `d.constant = v` et rien d'autre. C'est la
   compression en vol, sans concurrence, parce que le bloc est le seul écrivain du chunk.
   Cette optimisation ne vaut que pour les kernels dont le découpage est fait par la
   bibliothèque ; un kernel utilisateur à indices arbitraires ne l'a pas.

   Le prototype (`block_write`, `parallel_for_chunks`) fait plus que le vote. Le bloc calcule
   ses valeurs une seule fois, vote avec `__syncthreads_or` si l'une d'elles diffère de la
   constante, et prend un seul tampon. Il écrit ensuite les valeurs, et la constante autour,
   en une passe : les éléments écrits ne sont jamais pré-remplis. Le CAS reste, pour deux plages
   qui partagent un chunk. Une première écriture coûte 1,9× (S = 256) et 1,2× (S = 1024) une
   écriture plate, et une réécriture de plages aléatoires suivie de `finalize()` coûte 1,9× à
   S = 1024. À S = 256, un bloc de 256 threads par chunk de 2 Kio paie ses barrières, et la
   réservation fait aussi bien. **Pour la façade** : le `parallel_for` Kokkos ou Arcane sur un
   tableau prend ce chemin, et les kernels quelconques passent par le proxy avec la
   réservation.
3. **La pression mémoire force la phase.** Quand l'arène est épuisée, l'append-buffer (6.4)
   termine la phase de fait : l'hôte compresse, agrandit, rejoue. L'arène est donc aussi un
   **budget** : la fixer petite force des compressions fréquentes, au prix de rejeux.
4. **La boucle par étapes.** Une boucle `a[i] = v` sur tout le tableau par le proxy
   matérialise chaque chunk qu'elle atteint avant toute compression : en un kernel, l'arène
   tient tout le tableau pendant la phase. Replier dans ce kernel n'abaisserait pas la crête :
   un tampon replié là ne peut resservir qu'une fois qu'aucun warp n'en tient plus l'adresse,
   ce qui demande une attente entre warps (section 3) ou une annonce par écriture. Découpée en
   K phases, les tampons d'une phase reviennent avant que la suivante ne prenne les siens.
   `kokkos::Array::parallel_for_in_steps(lo, hi, K, f)` exécute f(w, i) en K kernels Kokkos
   sur des tranches de chunks entiers, chacun suivi de `end_write()` et de `compress_range()`
   de sa tranche (`device::Array::compress_range` : la passe sur les chunks de la tranche
   seulement, pas sur le tableau). Avant la première étape, elle annonce les chunks d'une
   tranche (`device::Array::expect_phase_demand`) : depuis une petite arène, la première tranche
   partirait sinon dans l'append-buffer (2^26 doubles depuis 64 tampons : 281 ms pour 16 étapes,
   4,3 s pour une).
   `arcane::Array::parallel_for_in_steps(queue, lo, hi, K, f)` fait de même, un
   `RUNCOMMAND_LOOP1` par étape sur la queue du code (f : `[=] ARCCORE_HOST_DEVICE (const
   WriteAccess&, i)` ; une tranche de 2^31 - 1 éléments au plus, l'indice Int32 de la boucle,
   d'autres étapes sinon), avec `compress_range(queue, lo, hi)` ; arcane_validation les vérifie
   sur le GH200 et le MI300A (arène 7,8 % des octets à plat pour 16 étapes, aucun chunk
   transitoire).
   La réserve de l'arène (la demande de la plus grosse phase et un quart de plus) est agrandie
   par le `writer()` suivant et non plus par `finish()` : elle compte ainsi les tampons qu'un
   `compress()` entre les deux phases a rendus. Agrandie en fin de phase, elle gardait les
   tampons de la phase et autant de libres : une crête de 2,25/K du tableau, 1,25/K maintenant.
   `kokkos_steps_bench` (a(i) = 2,5, S = 1024 ; T1000 2^26 doubles, GH200 et MI300A 2^30
   doubles = 8 Gio), zero_any (zero_or_value pareil), allocation du tableau comprise (un kernel :
   son arène réservée à la construction ; par étapes : agrandie pendant l'appel), compressions
   comprises :

   | | T1000 | GH200 | MI300A | crête d'arène |
   |---|---|---|---|---|
   | View plate : allocation + mise à zéro, écriture | 4,2 + 4,1 ms | 16,1 + 5,1 ms | 443 + 2,1 ms | 100 % |
   | `parallel_for_chunks` (comme `fill_range`) | 3,2 ms | 2,2 ms | 1,9 ms | 0 % |
   | un kernel + `compress()` | 46,9 ms | 55,7 ms | 602,7 ms | 100 % |
   | `parallel_for_in_steps`, K = 16 | 47,1 ms | 47,4 ms | 212,1 ms | 7,8 % |
   | `parallel_for_in_steps`, K = 64 | 51,9 ms | 51,9 ms | 194,8 ms | 2,0 % |

   Par étapes n'est pas plus lent qu'un kernel dès que l'allocation compte : le MI300A paie
   447 ms de `hipMalloc` pour une arène de 8 Gio (la View plate autant), 12 ms pour les 640 Mio
   des étapes. Sans l'allocation, un kernel coûte 41,4 ms sur le GH200 et 155,6 ms sur le
   MI300A. Les mêmes K phases écrites à la main avec `compress()` de tout le tableau : GH200
   53,4 ms à K = 16, MI300A 213,6 ms ; T1000 65,9 ms. Avec la réserve agrandie plus tard, leurs
   écritures prennent environ 1 ms de plus par phase sur la T1000 qu'avant (K = 16 : 38 -> 54 ms
   pour 14,1 -> 7,8 % du tableau), probablement parce que les prises trouvent plus de shards
   vides dans une arène plus juste (non mesuré). `kokkos_shrink_bench` est inchangé (T1000,
   24 200 : boucle 1,24x -> 1,25x zero_any, 1,16x zero, même mémoire et mêmes checksums) ; les
   validations device et Kokkos passent sur la T1000, le GH200 et le MI300A. Une écriture
   uniforme de toute une plage reste l'affaire de `fill_range` ou `parallel_for_chunks`, qui ne
   prennent aucun tampon.
5. **Le piège rendu visible.** Replier dans le kernel serait lent (plus haut) : la
   bibliothèque ne peut pas épargner sa crête à une boucle ordinaire, elle le dit donc. Le
   settle marque chaque chunk dont il publie le tampon frais (`Writer::born`, un bit par
   chunk) ; la passe lit et efface le bit de chaque chunk matérialisé qu'elle voit et compte
   ceux, marqués, qu'elle replie (`kernels::FoldCounts`, copié avec le compte des replis :
   `compress_all()` n'ajoute aucune attente). Quand une compression replie ainsi plus d'un
   quart du tableau, ces chunks s'ajoutent à `transient_chunks()` (`device::Array` et les deux
   façades), et la première fois par tableau à partir de 64 Mio, une ligne part sur stderr
   (quatre lignes par programme au plus) :

   ```
   shrink_array::device warning: compress() folded back 65536 chunks (512 MiB, 100 % of the
   array) that the phases since the previous compress() had materialised: their arena held a
   buffer for each only to give it back. A uniform write over a range takes no buffer by
   fill_range / parallel_for_chunks; a loop through the proxy holds 1.25/K of it by
   parallel_for_in_steps(lo, hi, K, f) of the kokkos:: or arcane::Array facade
   (docs/gpu_design.md 7.3). CHUNK_LOG=compress=error silences this.
   ```

   `CHUNK_LOG` est lu comme le lit le log de l'hôte (un niveau par défaut sous warn, ou
   `compress=` sous warn, le fait taire), sans le log lui-même : les en-têtes device restent
   à l'écart de `<format>`, que n'ont ni le g++ système du GH200 ni certains clang ROCm. Une
   boucle en 4 étapes ou plus reste au quart ou en dessous, et une phase qui réécrit des chunks
   déjà matérialisés ne compte rien (ils ne sont pas frais) : seuls comptent les chunks nés et
   repliés entre deux compressions.

## 8. Les variantes

### 8.1 `zero`

`constant` vaut toujours `T{}` ; la passe ne replie qu'à `T{}`. Rien d'autre.

Implémenté (étape 1) comme `device::Array<T, S, Variant::zero>` : le descripteur est le seul
pointeur (8 octets, la taille du chunk de la variante zero sur l'hôte ; 16 pour un double
`zero_any`), si bien qu'un chunk compressé lit `T{}` sans charger de constante. Un état hôte
converti vers elle (`assign()`) donne un buffer à un chunk compressé vers une autre valeur.

### 8.2 `zero_or_value`

`constant` vaut `T{}` ou la seconde valeur du tableau (un champ du tableau, copié dans le
descripteur par la passe). `set_second_value()` est une opération d'hôte entre deux phases.
Sur GPU, `zero_or_value` n'a plus d'intérêt propre par rapport à `zero_any` (le registre
qui le justifiait n'existe plus) : il est conservé pour l'interopérabilité et la sémantique
(ne compresser qu'à une valeur déclarée), **(à trancher)** s'il mérite un code séparé ou un
`if constexpr` dans `zero_any`.

Tranché : un `if constexpr`, `Variant::zero_or_value`. Son descripteur est celui de
`zero_any`, `{buf, constant}` ; la seconde valeur est un champ de l'`Array`
(`set_second_value()`, `second_value()`, opérations d'hôte entre deux phases ; T{} tant
qu'aucune n'est déclarée ; une constante de construction autre que T{} est aussi la seconde
valeur), copiée dans le `Writer` (`Writer::second`) et passée à la passe.
`folds_to<V>(value, second)` (`chunk_desc.h`) est la seule différence : la passe et l'écriture
d'un chunk entier (`Writer::fold_whole`) replient vers T{} ou la seconde valeur, jamais vers une
autre. Écrire sa propre constante dans un chunk compressé ne coûte toujours rien, quelle que
soit cette constante. Un chunk compressé à une ancienne seconde valeur continue de la lire,
comme sur l'hôte (son bloc du registre ne bouge jamais). `assign(state)` prend la seconde
valeur de `state` s'il en déclare une et matérialise un chunk compressé à une valeur qui n'est
ni T{} ni la seconde, comme `import_array()` le remplit sur un `zero_or_value` hôte ;
`image()` déclare la seconde valeur sauf si c'est T{}. `device_write_validation` passe les
rondes de `zero` en `zero_or_value` (seconde valeur 2,5, puis 1,5 à partir de la ronde 4 ; les
chunks à 3,5 de la ronde 3 ne doivent pas se replier), et `device_convert_validation` son
aller-retour (2,5 déclaré après `assign()`). `kokkos_shrink_bench ... zero_or_value` déclare
les secondes valeurs du banc CPU (1, 1, 1, 2, 100).

### 8.3 `zero_any`

Le descripteur porte la constante : c'est la forme naturelle de `zero_any`, et la variante à
prototyper en premier. Ce qui disparaît : le registre des secondes valeurs
(`second_value_registry.h`), ses segments, son index haché, `reclaim_second_values()`, les lignes
`array_type_const_val` et `array_second_value`, `CHUNK_SECOND_VALUE_INDEXED`. Le coût par chunk
redevient uniforme : le descripteur.

### 8.4 `pattern`

Un chunk motif = un motif partagé (S entiers) + un offset. Le descripteur gagne une forme :
`buf` pointe vers le motif, le **bit de poids faible de `buf`** (ou un champ `kind`) dit
« motif », et `constant` sert d'offset :

```cpp
return is_motif(d) ? motif(d)[i & mask_] + d.offset : (d.buf ? d.buf[i & mask_] : d.constant);
```

La lecture reste uniforme par warp. **Écrire** dans un chunk motif le matérialise, pré-rempli
de `motif[j] + offset` (le pré-remplissage de 6.2 avec un calcul au lieu d'une copie). La
**détection** d'un motif se fait dans `compress()` : un chunk matérialisé non uniforme est
comparé à chaque motif connu à un offset près (`buf[j] - motif[j]` constant) ; le registre
des motifs est entretenu par l'**hôte** entre les phases (un motif est admis à la deuxième
occurrence, comme en CPU), avec une recherche device sur une petite table de motifs
candidats. **(À trancher)** après le prototype `zero_any` : le coût de la détection par
rapport au gain sur une connectivité.

**Tel que construit (prototype, 5cc8dc3e6, `chunk/device/motif.h`) :** pas de pointeur marqué --
le descripteur est `{buf, constant, motif}`, donc `buf == nullptr` veut toujours dire « pas de
buffer » sur tout le chemin d'écriture (claims, settle, fold) et seule la valeur d'un élément
non écrit change, `motif[e] + constant` au lieu de `constant` (`unwritten_of`) ; 8 octets de
plus par chunk de 1024. Un motif est normalisé (`motif[0] = 0`, arithmétique modulaire sur le
type non signé). La passe replie les chunks uniformes comme `zero_any`, hache tout autre chunk
matérialisé entier, le compare aux entrées de la table de même empreinte, et note les autres
comme candidats ; l'hôte groupe les candidats par empreinte et admet une empreinte que deux
chunks partagent (la règle du CPU), puis les chunks qui correspondent deviennent des chunks
motif. Une connectivité écrite une fois est compressée par la passe suivante. Les autres
variantes compilent au même SASS qu'avant. Mesures en section 13.

### 8.5 `BitArray` : les booléens compactés

`shrink_array::DeviceBitArray<S>` (`chunk/device/bit_array.h`) est, comme `BitArray` sur l'hôte,
la machinerie `zero_or_value` sur le type d'élément `Bit` : `device::Array<Bit, S,
Variant::zero_or_value>`, dont la seconde valeur est toujours `true`, de sorte qu'un chunk se
replie sur tout faux ou tout vrai. Un chunk matérialisé tient S / 8 octets, le soixante-quatrième
d'un chunk de `double`.

Seul change ce dont un tampon est fait (`chunk/device/packed.h`) : S / 32 mots de 32 bits,
l'élément `e` au bit `e % 32` du mot `e / 32`. Le descripteur, l'arène, les claims, les tampons
frais et leur bitmap `written`, l'append-buffer, la passe, la conversion : code inchangé, chaque
accès à un élément passant par `elem_load` / `elem_store` / `warp_store`, qui restent la lecture
et l'écriture simples qu'ils étaient pour tous les autres types. Écrire un élément de `Bit` est
une lecture-modification-écriture d'un mot que partagent les éléments d'autres threads :

- `Writer::write` et `parallel_for_chunks` (un bloc par chunk) : un warp écrit 32 éléments
  consécutifs, un mot ; la lane du premier élément de chaque mot le compose à partir de deux
  ballots (les éléments écrits, leurs valeurs) et l'écrit d'un store simple quand le warp écrit
  le mot entier, sinon n'en efface et n'en pose que ses bits (un and atomique, un or atomique).
  Sur HIP, chaque moitié du wavefront de 64 lanes est un mot.
- `Writer::assign` (n'importe quel thread, n'importe quel élément) : un or (vrai) ou un and
  (faux) atomique du bit de l'élément, pour que deux threads qui écrivent deux éléments d'un même
  mot n'en perdent aucun -- comme le `BitArray` de l'hôte, à la différence de
  `std::vector<bool>`.
- le settle d'un tampon frais se fait un mot à la fois : `(buf & written) | (constante &
  ~written)`, le bitmap `written` ayant exactement la disposition du tampon ; la passe compare un
  mot à celui de la tête (tout à un ou tout à zéro), les bits au-delà de la taille masqués.
- le `HostWriter` du mode hybride : les mêmes atomiques par `std::atomic_ref` sur l'hôte.

Des mots de 32 bits et non les 64 bits de l'hôte : les atomiques device sur 32 bits existent
partout, et le ballot de 32 lanes d'un warp fait un mot. Sur une machine petit-boutiste (toutes
les cibles), les mots de 64 bits d'un chunk de l'hôte sont les mêmes octets : `assign(state)` et
`image()` déplacent un chunk comme ses S / 8 octets, et `export_array` / `import_array`
(`chunk/chunk_exchange.h`) acceptent désormais un `BitArray` de l'hôte, le `data` d'un chunk
matérialisé étant ses mots. S est un multiple de 64 (un nombre entier de mots de l'hôte).
`device_bit_validation` vérifie chaque chemin contre un miroir sur l'hôte -- `parallel_for_chunks`
entier et non aligné, des noyaux `Writer::write` à deux blocs par chunk, `assign()` d'éléments
mélangés et consécutifs (32 threads sur un mot), `load()`, une arène de deux tampons (spans
ratés, append-buffer rejoué), `compress()`, les opérations sur plages, `image()` / `assign()`,
quatre threads de l'hôte sur des éléments entrelacés en mode hybride -- à S = 256 et 1024 avec
une taille qui finit au milieu d'un mot ; quatre mutations (une lecture-modification-écriture
non atomique dans `elem_store`, un store simple d'un mot partiel, un settle sans la constante,
une passe sans le masque de queue) la font chacune échouer. `device_bit_convert_validation` est
l'aller-retour avec un `BitArray` de l'hôte. Les deux passent, avec les autres validations
device, sur une NVIDIA T1000, le MI300A (be8c6d3bc : le chemin HIP, chaque moitié de wavefront un
mot) et le GH200 (400df444c), décembre 2026.

Les façades l'ont aussi : `shrink_array::KokkosBitArray<S>` et `KokkosBitDynArray`
(`kokkos_adaptor.h`), `ArcaneBitArray<S>` et `ArcaneBitDynArray` (`arcane_adaptor.h`) ; l'élément
d'une phase d'écriture accepte `w(i) |= b`, `&=` et `^=` comme celui du `BitArray` de l'hôte.
`rechunk_copy` ne recopie pas de seconde valeur pour `Bit` (elle vaut `true` dans tout tableau).
`kokkos_validation` et `arcane_validation` les vérifient (écritures éparses par des threads
consécutifs, `^=`, repli sur faux et sur vrai, la conversion, `rechunk_to()` à chaque taille). Les deux
passent sur la T1000 (Kokkos seulement : pas d'Arcane), le MI300A (9f16917a6) et le GH200
(a0f24f98c), décembre 2026.

## 9. Mémoire

### 9.1 Arènes

Un tableau a **une arène** de tampons de S éléments (allocation device en un bloc, `cudaMalloc`
/ `hipMalloc`, ou via le `MemorySpace` de Kokkos), un compteur de bump et une pile libre.
L'agrandissement se fait par l'hôte entre deux phases : une nouvelle arène est ajoutée à une
**liste d'arènes** (les tampons existants ne bougent pas, les pointeurs des descripteurs
restent valides), jamais par réallocation-copie. La taille initiale est un réglage du tableau
(défaut proposé : le nombre de chunks que la variante CPU matérialise sur le même banc,
sinon 10 % des chunks).

Aucun `fast_allocators` : pas de slab par rang, pas d'arène par type. Un allocateur device
dans le kernel (`malloc` device) est exclu : trop lent, non borné.

### 9.2 Libération

Un tableau rend ses arènes à sa destruction, sur l'hôte. Il n'y a pas de pool global de
tampons entre tableaux dans cette première conception **(à trancher plus tard)** : les
arènes d'un tableau détruit ne servent pas à un autre, sauf à ajouter une couche de pool
d'hôte, triviale puisque hors kernel.

### 9.3 Géométrie dynamique et rechunk

Le rechunk CPU (advisor, decider, reconstruction par `copy_range` en tranches, affinité de
dalle) se transpose en une séquence de phases hôte : `compress()` ; statistiques par chunk
(compte des chunks matérialisés et des sous-blocs uniformes à la taille cible : un kernel de
réduction, le même que la passe) ; décision sur l'hôte ; reconstruction par un kernel de
`copy_range` vers un nouveau tableau (un bloc par chunk cible, qui vote l'uniformité de ses
sources et n'alloue qu'en cas contraire : l'« installation directe des constantes » de
`zero_any`) ; échange ; libération des anciennes arènes. Rien de concurrent : c'est la partie
de la version CPU qui se porte le mieux, parce qu'elle était déjà faite de phases.

Elle vient **après** la géométrie fixe dans le plan (section 13).

**Tel que construit (étape 5, novembre 2026) :** S reste une constante de compilation dans les
kernels (le décalage et le masque de l'index, les blocs et la mémoire partagée du chemin
d'écriture) ; la taille de chunk à l'exécution est `device::DynArray<T, V, Sizes...>`
(`chunk/device/dyn_array.h`), qui tient un `device::Array<T, S, V>` pour S parmi `Sizes` (256 à
2048 sous les noms par variante `zero::DeviceDynArray`, ... ; `KokkosDynArray`, `ArcaneDynArray`
pour les façades) et rechunke par `rechunk_copy` (`chunk/device/rechunk.h`) : un `copy_range`
depuis la vue de l'ancien tableau vers un nouveau, dont les fenêtres entières qui lisent une
valeur repliable se replient à l'écriture, puis l'échange. Les kernels de l'appelant prennent le
tableau du moment par `visit()`, instancié pour chaque taille. `ChunkSizeAdvisor::analyze` compte,
en une passe, les fenêtres qui restent matérialisées à S/2^l (sous-fenêtres de chaque chunk
matérialisé, un bloc par chunk) et à S*2^k (suites de chunks qui lisent une même valeur
repliable), exact là où l'hôte échantillonne ; `adapt()` rechunke vers la moindre mémoire quand
le gain franchit les deux seuils de la RechunkPolicy de l'hôte, sans son hystérésis d'un tick à
l'autre (depuis décembre 2026 : `RechunkDecider`, plus bas). Pas fait : libérer les chunks de
l'ancien tableau au fil de la copie, qui n'abaisserait pas le pic tant qu'une arène est libérée
d'un bloc (le pic est les deux tableaux).

**L'hystérésis, et le rechunk dans `kokkos_shrink_bench` (décembre 2026, à 22f423f70, 0f16fc94a,
e8064c4e8) :** `RechunkDecider` (`chunk/device/rechunk_decider.h`) garde par tableau ce que le
décideur de l'hôte garde d'un tick de l'advisor à l'autre : la meilleure taille stable sur 3
rapports ; les seuils (8 Mio et 15 % de la mémoire modèle courante, le triple pour grossir) ; 5
ticks entre deux changements ; pas de retour dans les 30 ticks vers une taille quittée ; un
grossissement plafonné à 4x ; les analyses d'un tableau stabilisé espacées à 2, 4, 8 ticks.
`consider()` analyse un `DynArray`, décide et rechunke ; en `dry_run`, il décide comme s'il avait
appliqué (0f16fc94a). Non repris de l'hôte : son modèle de coût (il compte des threads CPU), le
ratio de confiance, les rechunks forcés. `kokkos_shrink_bench` l'appelle toutes les
`max(10, iters/20)` itérations, comme l'`advisor_tick` de shrink_bench (`--advisor_period`,
`--rechunk_dry_run`), sur struct (`array_point`, `array_cell`), mask et conn, qui ont leurs propres
kernels. Les quinze tableaux principaux restent à S : un même kernel fusionné les écrit, qu'il
faudrait instancier pour toutes les combinaisons de tailles (4^15).

GH200, 2^27, 2000 itérations, zero_any, contre le même run en `--rechunk_dry_run` ; sommes de
contrôle égales au run plat dans les deux :

| | dry run | rechunk |
|---|---|---|
| struct, mask, conn tenus en fin | 0,155 Go | **0,069 Go** (-55 %) |
| les dix-neuf tableaux (plat 16,8 Go) | 1,018 Go (6,1 %) | **0,932 Go** (5,5 %) |
| advisor et rechunks | 7,5 ms | 10,0 ms, dont 2 rechunks de 2,1 et 2,3 ms |
| boucle de struct, mask, conn | 666 ms | 664 ms |

`array_point` et `array_cell` passent de 1024 à 256 (ticks 8 et 16 ; mémoire modèle 52,6 -> 29,8
Mo et 31,9 -> 16,5 Mo) ; mask et conn restent à 1024. En zero rien ne bouge : 1024 est la moindre
mémoire pour les quatre. `--advisor_period 20` atteint les mêmes tailles avec cinq fois plus
d'analyses (20 ms, la boucle 691 ms) : la période par défaut suffit.

MI300A, même run (à 22f423f70, avant e8064c4e8) : les mêmes décisions aux mêmes ticks, et la même
mémoire, 0,155 -> 0,069 Go (le bench est déterministe). Un rechunk coûte 5,3 et 6,6 ms, presque
3x celui du GH200 (2,1 et 2,3 ms), sans doute le `hipMalloc` du nouveau tableau (lent dans les
profils précédents, section 13) ; advisor et rechunks 19,6 ms contre 9,0 en dry run, la boucle de
struct, mask, conn 1304 ms contre 1334. En zero et zero_or_value rien ne bouge sur les deux
machines : 16 analyses sur 19 ticks (l'espacement des analyses), 3,7 à 6,5 ms sur 2000 itérations.

Ce premier run laissait 53 Mo d'arène libre dans struct, mask et conn après les rechunks, 23 Mo
sans : `rechunk_to()` donnait au nouveau tableau une première arène de
`materialised() x ancienne/nouvelle + 1` tampons, chaque nouveau chunk dans un chunk matérialisé,
alors qu'on passe à une taille plus fine justement parce que beaucoup se replient ; et
`release_free()` ne rend jamais une arène en usage. Depuis e8064c4e8 la première arène vient du
rapport, `rechunk_buffers()` : les chunks matérialisés à la nouvelle taille
(`ChunkSizeEstimate::mat`) et un huitième, comme `grow_arena` ; une copie qui en demande plus la
fait grandir. T1000, 2^25, zero_any : 6 Mo libres après les rechunks, 13 Mo sans. GH200, le
run ci-dessus à 0b6c59de6 (deux runs de chaque) : 15 Mo libres après les rechunks, 53 Mo avant
e8064c4e8 et 23 Mo en dry run ; les mêmes décisions, les rechunks 1,9 et 2,1 ms (la copie n'a pas
fait grandir l'arène), la boucle de struct, mask, conn 694 et 672 ms contre 687 et 683 en dry run
(du bruit).

## 10. Modèle mémoire et règles de code device

- **Aucune attente** inter-threads dans un kernel : ni spin, ni attente bornée. Un CAS perdu
  se résout par lecture du gagnant, jamais par réessai.
- Les seuls atomiques : `atomicAdd` (bump, append-buffer, compteurs), `atomicCAS` sur
  `d.buf`, `atomicExch` de tête de pile, un `atomicOr` du bit « touché ». Tous de **portée
  device** (`cuda::atomic_ref<…, cuda::thread_scope_device>` ; `__hip_atomic_*` avec
  `__HIP_MEMORY_SCOPE_AGENT`).
- Un seul ordonnancement non relaxed : `release` sur la publication du tampon pré-rempli,
  `acquire` sur sa lecture par le perdant. Tout le reste est `relaxed`, et les frontières de
  phase sont des `fence` d'hôte (`cudaDeviceSynchronize` / stream sync / `Kokkos::fence()`).
- Sous Kokkos, où les atomiques sont *relaxed*, la paire release/acquire est remplacée par
  `Kokkos::memory_fence()` avant le CAS et après la lecture du gagnant ; c'est le seul endroit
  où le backend Kokkos et le backend natif diffèrent.
- Pas de `std::atomic`, pas de `thread_local`, pas d'exception, pas d'allocation dans le
  code device. Le code device est en-tête seulement (`__host__ __device__` /
  `KOKKOS_INLINE_FUNCTION`), C++20, sans module.
- Pas de modèle GenMC pour le device : les protocoles sont réduits à « un rôle par kernel »
  plus un CAS de publication, dont l'argument tient en un paragraphe (6.2). Si un protocole
  plus fin apparaît nécessaire, c'est le signe que la conception a dévié.

## 11. Interopérabilité avec la version CPU

- **Format commun** : le descripteur device `{buf, constant}` est aussi un format CPU valide, à
  deux différences près : la version CPU pointe sur un tampon constant partagé là où le
  device met `nullptr`, et porte les portes OpenMP dans l'objet chunk. Un **convertisseur**
  dans les deux sens est simple : par chunk, `nullptr` ↔ `first_value_buffer_` / tampon du registre, et
  les tampons matérialisés sont copiés tels quels (même S, même disposition). Il tient en un
  kernel plus une boucle d'hôte, et fait le transfert hôte ↔ device **sans décompresser** :
  on ne transfère que les tampons matérialisés et la table des descripteurs.
- **Machines à mémoire cohérente** (Grace-Hopper par NVLink-C2C, MI300A) : la table des
  descripteurs et les arènes peuvent vivre en mémoire **partagée** (`cudaMallocManaged`,
  mémoire système avec ATS, ou HBM unifiée du MI300A). L'hôte fait alors l'orchestration
  (compression de fin de phase sur CPU, si le GPU est occupé ; rechunk ; registres de
  `pattern`), et le GPU les lectures et écritures en masse. La version CPU, en **mode
  phase** (sans compression en vol : la variante série, ou une région dont aucune passe ne se
  déclenche), peut lire et écrire le même tableau entre deux kernels. C'est un objectif de
  deuxième étape, mais il justifie dès maintenant que le descripteur soit trivialement
  copiable et sans atomique dans son type.
- **Tel que construit (étape 6, novembre 2026) :** `device::Array(n, Memory::shared)` (et
  celui des façades, de `DynArray`) met ses descripteurs, ses arènes (tampons, compteurs de
  fragments, pile libre) et la table de motifs en mémoire managée (`cudaMallocManaged`,
  `hipMallocManaged`). Entre deux phases, l'hôte le lit en place par `host_view()` (la `View` des
  kernels, son `operator()` appelable sur l'hôte) et l'écrit par `host_writer()` : un store dans un
  chunk qui a un tampon ; une première écriture dans un chunk compressé prend un tampon dans
  l'arène sur l'hôte (`DeviceArena::take_host`, sous le verrou du tableau, l'arène agrandie si elle
  est épuisée), le pré-remplit de ce que lit le chunk (le motif en `pattern`), le publie par un
  CAS -- un thread qui perd rend son tampon et écrit dans celui du gagnant. `end_host_write()`
  termine la phase hôte. Le contrat est celui des phases : jamais l'hôte et un kernel sur un même
  tableau à la fois. Pas fait : les conteneurs de la bibliothèque CPU (`zero_any::Array` et les
  autres) sur la même mémoire -- leurs objets chunk, pools et compression en vol ne sont pas le
  format device ; le côté hôte est celui du tableau device. `device_hybrid_validation` (quatre
  threads hôte qui entrent ensemble dans chaque chunk compressé), `device_hybrid_bench` (phases GPU
  et hôte en alternance, mémoire partagée contre mémoire device et copies).
- Le cluster Grace actuel (sans GPU) sert aux mesures CPU et au convertisseur ; les mesures
  device demandent un H100 ou GH200 côté NVIDIA, un MI250X ou MI300A côté AMD.

## 12. Couche de portabilité et API

### 12.1 Langages

- **CUDA** : NVIDIA seulement. **HIP** : AMD, et NVIDIA par délégation à nvcc ; API quasi
  1:1 avec CUDA. **Kokkos** : bibliothèque C++ de portabilité (pas un langage), backends CUDA,
  HIP, SYCL, OpenMP, Serial ; atomiques *relaxed* ; n'expose pas les intrinsèques de warp
  (`__match_any_sync`, `__ballot`) de façon portable, mais les laisse accessibles dans des
  îlots `#if defined(KOKKOS_ENABLE_CUDA)` / `KOKKOS_ENABLE_HIP`.
- **Décision proposée** : le cœur (sections 5 à 7) est écrit une fois en **C++ device
  commun** -- un petit en-tête d'abstraction `chunk/device/intrinsics.h` qui mappe une
  dizaine de primitives (atomiques à portée, ballot/match/shuffle, fence, `all_sync`) sur
  CUDA et sur HIP, à la manière de ce que fait `fast_allocators` pour les plateformes CPU.
  Le **prototype est en HIP** (compile pour AMD et NVIDIA) ou en CUDA, au choix de la machine
  disponible. **Kokkos est une façade** livrée en plus (`chunk/device/kokkos_adaptor.h`,
  comme `tbb_adaptor.h`) : un équivalent de `Kokkos::View` dont `operator()` est le proxy de la
  section 6, et un `parallel_for` qui marque les phases. Cette façade est ce qu'utilisent
  les codes Kokkos ; les codes CUDA/HIP natifs utilisent les en-têtes natifs.
- Compilateurs : nvcc ≥ 12 (C++20 ; pas C++23, pas de modules ; lent sur le CRTP lourd) ;
  hipcc/clang (C++20 et 23). La branche `cpp26` n'est pas une base GPU ; la cible C++20 des
  applications est la bonne. **(À trancher)** : clang comme compilateur CUDA unique, qui
  évite nvcc et ses limites, au prix d'une prise en charge de CUDA en retard d'une version.
- CMake : une option `CHUNK_DEVICE=none|cuda|hip` (et `CHUNK_DEVICE_KOKKOS=ON` pour la
  façade), des cibles `shrink_array::zero_any_device_256`, … ; Spack : une variante `device`.

### 12.2 Esquisse d'API

```cpp
namespace sa = shrink_array;

sa::zero_any::DeviceArray<double> a(n, {.chunk = 256, .arena_chunks = n / 256 / 10});

// phase d'écriture : un kernel utilisateur, ou le parallel_for de la bibliothèque (qui
// aligne ses blocs sur les chunks et obtient le vote avant matérialisation, 7.3)
sa::device::parallel_for(0, n, [=] __device__ (long i) { a(i) = field(i); });

a.finalize();        // fence ; drapeau d'échec d'arène ? → compress, grow, rejouer l'append-buffer
                     // puis compress() : vote par bloc, compaction, tampons rendus

// phase de lecture : n'importe quel kernel, aucune barrière
reduce_kernel<<<…>>>(a.view(), out);

a.stats();           // % de chunks matérialisés, arène, échecs
auto h = a.to_host();                 // zero_any::Array<double> CPU, sans décompression
sa::zero_any::DeviceArray<double> b = sa::device::from_host(h);
```

`a.view()` est un objet trivialement copiable (descripteurs, décalage, masque, compteurs)
passé par valeur aux kernels ; le proxy d'écriture ne contient que `view`, `nc`, `pos`.
`finalize()` est l'équivalent de `finalize_parallel_phase()` et de `shrink_to_fit()` réunis.
Un kernel d'écriture lancé sans `finalize()` avant un kernel de lecture viole l'invariant de
la section 3 : c'est le seul piège d'usage, et il est documenté comme la règle des threads
l'est côté CPU (`docs/getting_started_fr.md` §5).

## 13. Plan par étapes et critères

| étape | contenu | critère de passage |
|---|---|---|
| **0. Prototype** (1 à 2 semaines) | hors arbre, HIP ou CUDA, `zero_any` seul, S = 256 et 1024 fixes, trois kernels (lecture ; écriture avec bump + agrégation par warp + CAS ; `compress()` par vote + compaction CUB/hipCUB) ; banc : lecture streaming, réécriture par plages aléatoires comme `shrink_bench`, contre un tableau plat | lecture ≤ 1,5× le tableau plat ; écriture dans un chunk matérialisé ≤ 2× ; `compress()` de 10 Go matérialisés ≤ 10 ms. **Si la lecture dépasse 2×, la conception est à revoir avant d'aller plus loin** |
| 1. Cœur dans l'arbre | `chunk/public/chunk/device/` : descripteur, view, proxy, arène, append-buffer, `compress()`, `intrinsics.h` CUDA + HIP ; `zero_any` et `zero` ; convertisseur hôte ↔ device ; tests de validation contre la version CPU sur les mêmes séquences d'écritures ; CI sur un runner GPU si disponible, sinon compilation seule | les validations passent à l'identique CPU/GPU ; même mémoire finale que la variante CPU à géométrie égale |
| 2. Phases et banc | `parallel_for` aligné et vote avant matérialisation ; `shrink_bench` device (phases du banc contre `DeviceArray`) ; mesures H100 / MI250X ou MI300A ; documentation (ce document et sa version anglaise mis à jour avec les chiffres) | chiffres publiés dans `variantes_fr.md` |
| 3. Façade Kokkos | `kokkos_adaptor.h`, `parallel_for` Kokkos marquant les phases, `memory_fence` à la place de release/acquire | un exemple Kokkos ; mêmes validations |
| 4. `zero_or_value`, `pattern` | 8.2, 8.4 | validations ; gain mesuré de `pattern` sur une connectivité |
| 5. Géométrie dynamique | 9.3 | `rechunk_validation` device |
| 6. Hybride | mémoire cohérente (GH200, MI300A), mode phase de la version CPU | un tableau lu et écrit alternativement par CPU et GPU sans copie |

**Critère de l'étape 2 atteint (novembre 2026) :** les chiffres des trois variantes sur le GH200
et le MI300A (`kokkos_shrink_bench`, petites et grandes fenêtres, à 675d0d701) sont dans
[variantes_fr.md](variantes_fr.md) section 5.

**Critère de l'étape 3 atteint (novembre 2026) :** l'exemple
[examples/kokkos/kokkos_getting_started.cu](../examples/kokkos/kokkos_getting_started.cu) (la
façade de la création aux lectures, liée à `shrink_array::device` et à Kokkos seuls) et
`kokkos_validation` (les phases, les alias des variantes, la conversion depuis et vers l'hôte)
passent sur le GH200, le MI300A et une RTX A1000, à a464e0949 (Kokkos 5.3.0).

**L'interface des tableaux de l'hôte sur GPU (novembre 2026, à 90f9aa408) :** les opérations sur
plages (`chunk/device/range_ops.h` : `fill_range`, `copy_range`, `transform_range(s)`,
`read_range`) et le dimensionnement (`resize(n, v)`, `reserve`, `clear`, `shrink_to_fit`,
`capacity`, `empty`), sur `device::Array` et les deux façades. `device_range_validation`,
`device_resize_validation`, `kokkos_validation` et `arcane_validation` passent sur le GH200 et le
MI300A (les autres validations device inchangées). Ce que les tableaux de l'hôte ont et pas ceux
du GPU : la taille de chunk dynamique et le rechunk (étape 5), `push_back` (une phase par
élément), les itérateurs, `BitArray` (hors périmètre alors ; depuis décembre 2026, 8.5).

**Étapes 5 et 6 validées (novembre 2026, à 57b107372) :** `device_rechunk_validation`,
`device_hybrid_validation`, `kokkos_validation` et `arcane_validation` (`ArcaneDynArray`, le cas
hybride) passent sur le GH200 et le MI300A avec les autres validations. `device_hybrid_bench 27
10` (2^27 doubles, zero_any, la moitié des chunks une rampe ; un passage = une lecture GPU, une
écriture GPU et `compress()`, une lecture hôte de tous les éléments, une écriture hôte d'un élément
sur 61 sur 64 threads hôte), un tableau en mémoire partagée contre un tableau en mémoire device
dont les phases hôte passent par des copies, médianes par passage :

| | GH200 partagée / device | MI300A partagée / device |
|---|---|---|
| lecture GPU (une somme sur `view()`) | 0,56 / 0,35 ms (1,60x) | 0,65 / 0,58 ms (1,12x) |
| écriture GPU, `compress()` | 0,65 / 0,63 ms (1,03x) | 1,05 / 1,09 ms (0,96x) |
| lecture hôte (en place / `to_host()`) | 4,4 / 71,6 ms (0,06x) | 110 / 714 ms (0,15x) |
| écriture hôte 1/61 (en place / copies) | 45,8 / 86,5 ms (0,53x) | 51,9 / 777 ms (0,07x) |
| un passage complet | 51,8 / 159 ms (0,33x) | 164 / 1487 ms (0,11x) |

Les deux déclarent l'accès direct de l'hôte à la mémoire managée : les pages restent en mémoire
GPU, projetées par l'hôte. Sans cela (bdcb281b3, la migration du pilote), la lecture GPU du tableau
partagé coûtait 640x celle du tableau device sur le GH200 : chaque phase hôte déplaçait les pages,
le kernel suivant les rapatriait par fautes.

L'écriture hôte prenait alors un tampon sous un verrou par chunk compressé. Prise comme le device
la prend (0167ebb57 : un dépilement ou un bump du fragment du chunk par `std::atomic_ref`, sans
verrou ; les tampons des publications perdues rendus à `end_host_write()`), les 64 threads du GH200
écrivent en 21,8 ms au lieu de 45,8 (le chemin device 85,7 ms), un passage complet en 39,3 ms au
lieu de 51,8 (0,25x les 156,8 du chemin device).

Ce qui reste de la lecture GPU du tableau partagé (1,6x sur le GH200, 1,1x sur le MI300A), ce sont
les premiers passages du GPU après une phase hôte, pas la mémoire managée : le diagnostic de
`device_hybrid_bench` (58e4c0288) donne 1,01x et 1,00x pour des lectures GPU seules, 1,61x et 1,20x
pour la deuxième lecture après une phase hôte -- la traduction d'adresses et les caches du GPU qui
se réchauffent après que l'hôte a écrit les pages par NVLink-C2C ou la HBM unifiée ; 0,1 à 0,2 ms
par phase sur 1 Gio. Un `cudaMemPrefetchAsync` avant la phase GPU l'aggravait (7,8x sur le GH200 :
il remanie les pages que l'hôte projette ; 2,0x sur le MI300A) : les tableaux ne préchargent pas.

**Ce que les deux façades partagent (décembre 2026) :** `chunk/device/facade.h` contient
l'élément d'une phase d'écriture (`facade::Ref`), l'accès en écriture (`facade::WriteAccess`), le
découpage d'une boucle en étapes (`facade::for_each_step`) et les appels qui n'ordonnent rien
(`facade::ArrayCore`, `facade::DynArrayCore` : construction, tailles, compteurs, `visit`, la copie
du re-chunk). `kokkos::Array` et `arcane::Array` en dérivent et n'ajoutent que l'ordonnancement :
`Kokkos::fence` avant les noyaux de la bibliothèque d'un côté, la barrière de la queue avant et une
synchronisation du GPU après de l'autre. Une correction de la partie commune vaut pour les deux
façades.

**Une phase sur plusieurs DynArrays (décembre 2026) :** `end_write(a, b, c)` et
`compress(a, b, c)` (ceux de chaque façade, la queue d'abord pour Arcane) acceptent aussi les
DynArrays, par `facade::finish_all` et `facade::compress_all`. Avec des Arrays statiques
seulement, ce sont `device::finish_all` et `device::compress_all` comme avant : un noyau
rassemble les compteurs, une attente, et les buffers frais de tous les tableaux réglés par un
seul noyau groupé. La taille de chunk d'un DynArray n'est connue qu'à l'exécution, et un noyau
pour chaque combinaison de tailles est hors de portée (4^15 pour les quinze de
kokkos_shrink_bench) : les compteurs sont tout de même rassemblés et attendus une seule fois
(`device::wait_counters`, sur les tableaux du moment), puis chaque tableau finit depuis sa copie
et lance son propre settle, sans attente. C'était cette attente qui coûtait : une phase de
`kokkos_shrink_bench --split_kernels` terminait ses tableaux un par un, un fence et une copie
des compteurs chacun, environ 2 ms par itération pour les quinze. Terminés ensemble, la boucle
passe de 4,1-4,4x à 2,4-2,8x les vues à plat sur le GH200 (2^27, 2000 itérations ; le run
Array est à 1,5-1,7x), et de 2,7-2,8x à 1,9-2,0x le run Array sur le MI300A ; un seul
`compress()` pour les quinze prend le temps du run Array (GH200 : 245 -> 170 ms sur la boucle).
Ce qui reste entre les deux runs, ce sont les lancements : 15 à 30 noyaux par phase au lieu
d'un.

**La façade Arcane (novembre 2026) :** `chunk/device/arcane_adaptor.h` (`ArcaneArray`, les mêmes
phases sur la `RunQueue` et le `RUNCOMMAND_LOOP1` d'Arcane) et
[examples/arcane/arcane_getting_started.cc](../examples/arcane/arcane_getting_started.cc) passent
sur le GH200 à a78a47b28, contre un Arcane 4.2.4.0 compilé pour lui (aarch64, CUDA 13.3, `sm_90`,
sans MPI : le mode accélérateur autonome n'en a pas besoin), avec les chiffres de
kokkos_getting_started. Compiler cet Arcane : les modules `flavor/buildcuda/cuda/13 cuda/13.3
gcc/15.2.0` dans cet ordre (un module `mpi/openmpi` ramène CUDA 12.4 et gcc 12), un SDK .NET 8
arm64 (le générateur de code d'Arcane en a besoin), les sources clonées avec leurs sous-modules, et
`-DARCANEFRAMEWORK_BUILD_COMPONENTS=Arcane -DARCANE_ACCELERATOR_MODE=CUDA -DCMAKE_CUDA_ARCHITECTURES=90
-DARCCORE_ENABLE_MPI=OFF -DARCANE_WANT_NOMPI=TRUE -DARCANE_ENABLE_DOTNET_WRAPPER=OFF
-DARCANE_ENABLE_ALEPH=OFF -DARCCORE_ENABLE_TBB=OFF -DARCANE_ENABLE_TESTS=OFF -DARCCORE_ENABLE_TESTS=OFF`.
`examples/arcane/arcane_validation.cc` vérifie la façade contre un miroir hôte comme
kokkos_validation, et passe sur le GH200 à df70c763d et sur le MI300A (ci-dessous).

**Ce que la façade coûte à un code Arcane** (`examples/arcane/arcane_shrink_bench.cc`, GH200 à
53c9f9c55) : la boucle de kokkos_shrink_bench en commandes `RUNCOMMAND_LOOP1` sur la file par
défaut, les réductions par `ReducerSum2`, contre cinq `NumArray<double>` en mémoire device. La
mémoire tenue est celle du run Kokkos à l'octet près, les sommes de contrôle égales bit à bit à
celles du plat. Chaque phase de la façade attend la file puis le device, contre une barrière de
file en plat ; les temps absolus restent ceux de la façade Kokkos (zero_or_value, a890cb3ea
ci-dessus) :

| zero_or_value | Kokkos, intervalle 10^7 | Arcane | Kokkos, intervalle 107374 | Arcane |
|---|---|---|---|---|
| boucle totale | 708 ms (1,33x) | 748 ms (1,38x) | 1254 ms (1,58x) | 1149 ms (1,70x) |
| fenêtre réécrite | 111 ms | 122 ms | 106 ms | 123 ms |
| 20 passes de lecture | 474 ms | 491 ms | 663 ms | 573 ms |
| 2 passes lecture-modification-écriture | 72 ms | 90 ms | 120 ms | 131 ms |
| `compress()` dans la boucle | 24 ms | 16 ms | 192 ms | 131 ms |

Les ratios plus élevés viennent de la référence : en plat, la boucle d'Arcane prend 676 ms contre
794 pour Kokkos (ses réductions sont plus rapides : lectures plates 551 ms contre 670). Boucle /
plat, petites et grandes fenêtres : zero_any 1,74x / 1,45x, zero_or_value 1,70x / 1,38x, zero
1,55x / 1,27x. Une file synchrone (chaque commande attend sa fin) coûte 1,7 % à zero (1065 contre
1047 ms) : les attentes sont bon marché, les noyaux de la bibliothèque restent donc sur le stream
par défaut (les lancer sur celui de la file, `toCudaNativeStream()`, ôterait une attente que les
mesures ne voient pas).

**La façade Arcane sur le MI300A (novembre 2026, à 2b30285f0) :** Arcane 4.2.4.0 compilé avec HIP
(`-DARCANE_ACCELERATOR_MODE=ROCMHIP -DCMAKE_HIP_ARCHITECTURES=gfx942`, ROCm 10.2, gcc 15.2, sans
MPI ; sur le nœud de login x86-64, qui atteint NuGet ; le compilateur et
`CMAKE_HIP_COMPILER_ROCM_ROOT` comme les donne `scripts/device_check.sh`, et `--rocm-path` ; les
en-têtes de rocprim sont nécessaires ; quelques sources d'Arcane demandent plusieurs Go à
compiler : `-j 3 -k 0` puis `-j 1` sur le login). `arcane_getting_started` et `arcane_validation`
passent ; arcane_shrink_bench tient la même mémoire à l'octet près, sommes de contrôle égales bit à
bit. Contre la façade Kokkos sur le même MI300A (zero_or_value, a890cb3ea) :

| zero_or_value, MI300A | Kokkos, intervalle 107374 | Arcane | Kokkos, intervalle 10^7 | Arcane |
|---|---|---|---|---|
| boucle totale | 2153 ms (1,57x) | 1541 ms (1,60x) | 1540 ms (1,55x) | 3330 ms (1,00x) |
| fenêtre réécrite | 225 ms | 186 ms | 522 ms | 472 ms |
| 20 passes de lecture | 1205 ms | 805 ms | 820 ms | 2512 ms |
| 2 passes lecture-modification-écriture | 216 ms | 138 ms | 108 ms | 270 ms |
| `compress()` dans la boucle | 214 ms | 123 ms | 36 ms | 26 ms |

Petites fenêtres : chaque phase est plus rapide via Arcane. Grandes fenêtres : la `ReducerSum2`
d'Arcane en HIP est lente sur les longues plages (environ 5 x 10^6 éléments par commande), en plat
comme en compressé -- les lectures plates prennent environ 2990 ms contre 880 pour Kokkos -- donc le
1,00x est une référence lente, pas un gain ; les écritures et `compress()` restent au niveau de
Kokkos ou mieux. Boucle / plat, petites et grandes fenêtres : zero_any 1,64x / 1,03x,
zero_or_value 1,60x / 1,00x, zero 1,45x / 0,93x.

**`ReducerSum2` contre `GenericReducer` sur le MI300A** (148f1f040, huitième argument
d'`arcane_shrink_bench`, `sum2|generic` ; `GenericReducer::applySumWithIndex`, une instance par
réduction, car une instance n'applique qu'une fois). Les 20 passes de lecture sur les
`NumArray` à plat, run zero_or_value, sommes égales :

| une réduction sur | `ReducerSum2` | `GenericReducer` | Kokkos `parallel_reduce` |
|---|---|---|---|
| environ 5 x 10^6 éléments (4000 réductions) | 3640 ms (0,91 ms chacune) | 694 ms (0,17 ms) | 880 ms |
| environ 10^5 éléments (environ 40000) | 847 ms (21 µs chacune) | 2037 ms (51 µs) | -- |

La boucle entière, à plat : 4054 contre 779 ms (grandes fenêtres), 981 contre 2288 ms
(petites). En HIP, `ReducerSum2` est 5x plus lent que la réduction de rocprim sur les longues
plages, et `GenericReducer` a un coût fixe d'environ 30 µs de plus par appel (son stockage
temporaire alloué par instance). Avec `GenericReducer`, la façade sur les grandes fenêtres est à
1,76x la boucle à plat au lieu du 1,03x que donnait une référence plate lente ; les phases de
la bibliothèque ne changent pas. Signalé aux développeurs d'Arcane.

**Étape 4 : `pattern`, prototype (novembre 2026, à 5cc8dc3e6 ;
`examples/device_bench/device_pattern_bench.cu`, `scripts/device_check.sh cuda|hip --pattern`).**
La connectivité d'un maillage hexaédrique structuré, 256 x 256 x 2048 mailles (2^27), 8 entiers
par maille (4 Gio à plat), S = 1024, 20 passes, contre un tableau `int` plat ;
`device_pattern_validation` passe sur les deux machines, sommes égales à celles du plat :

| | GH200 zero_any | GH200 pattern | MI300A zero_any | MI300A pattern |
|---|---|---|---|---|
| mémoire / plat | 100,4 % | **0,59 %** (1 motif) | 100,4 % | **0,59 %** |
| connectivité écrite | 2,93x | 2,99x | 1,22x | 1,26x |
| premier `compress()` | 0,25 ms | 5,8 ms | 0,40 ms | 76 ms |
| boucle sur les mailles, dans l'ordre | 1,28x | 1,46x | 2,79x | 3,49x |
| boucle sur les mailles, ordre aléatoire | 2,23x | 2,81x | 6,00x | 7,95x |
| 16 renumérotations d'une bande : écritures | 1,71x | 9,12x | 2,00x | 31,8x |
| 16 renumérotations d'une bande : `compress()` | 3,6 ms | 4,4 ms | 4,7 ms | 11,1 ms |
| `compress()` d'entiers aléatoires (sans motif) | 0,23 ms | 5,7 ms | 0,38 ms | 15,2 ms |

Le gain sur une connectivité est celui attendu : 0,59 % de la mémoire à plat contre 100,4 %
pour `zero_any`. Les lectures coûtent 15 à 30 % de plus que les chunks matérialisés de
`zero_any` (le chargement du motif et l'addition). Les coûts sont ailleurs : écrire dans un
chunk motif le matérialise (les renumérotations, 5x à 16x `zero_any`), et chaque passe hache
chaque chunk matérialisé entier, déjà vu ou non : `compress()` sur des données sans motif coûte
25x (GH200) à 40x (MI300A) celui de `zero_any`, dont le parcours s'arrête au premier élément
différent. Le premier `compress()` ajoute le tri hôte de 64K candidats et une seconde passe
(les candidats débordent). Sur la RTX A1000 (2^24 mailles) : 0,59 %, dans l'ordre 0,83x,
aléatoire 3,9x (zero_any 4,4x), renumérotations 6,1x (1,2x), entiers aléatoires 8 ms (0,36 ms).

**Ensuite, les répétitions trouvées sur le device.** Un profil sur la RTX A1000 a réparti les
7,1 ms du `compress()` d'entiers aléatoires : 3,2 ms de passe (la bande passante du device :
chaque chunk lu une fois pour son empreinte), le reste sur l'hôte (64K candidats copiés et
triés). La passe met maintenant chaque empreinte dans un ensemble sur le device et note une
empreinte une seule fois, par le deuxième chunk qui l'a (motif.h, `MotifRepeats`) ; l'hôte copie
un compteur, et quelques répétitions s'il y en a, puis relance la passe après une admission.
RTX A1000 : entiers aléatoires 7,1 -> 3,4 ms, premier `compress()` de la connectivité 9,4 ->
8,8 ms (deux passes). Sur le cluster (ab9c71698), avant -> après :

| | GH200 | MI300A |
|---|---|---|
| `compress()` d'entiers aléatoires | 5,7 -> 2,14 ms (zero_any 0,23) | 15,2 -> 2,63 ms (zero_any 0,41) |
| premier `compress()` de la connectivité | 5,8 -> 4,86 ms | 76 -> 18,4 ms |
| 16 renumérotations d'une bande : `compress()` | 4,4 -> 3,63 ms (zero_any 3,65) | 11,1 -> 7,8 ms (zero_any 4,7) |

Lectures et écritures inchangées. Sur des données sans motif, la passe coûte maintenant une
lecture de chaque chunk (GH200 : 4 Gio en 2,1 ms). Le premier `compress()` de la connectivité
sur le MI300A prenait encore 18 ms pour deux passes d'environ 2,6 : ses 2^20 chunks d'une même
forme faisaient chacun un CAS sur le même emplacement de l'ensemble, à travers les XCD ; une
lecture de l'emplacement passe maintenant d'abord, et une forme déjà notée ne coûte aucune
atomique (173ed5081 : 18,4 -> 11,6 ms). Les 2^20 buffers rendus faisaient ensuite chacun un
`fetch_or` sur le masque des tranches de l'arène, 4 mots : une lecture du mot d'abord, le bit
étant presque toujours déjà levé (la passe ne fait que rendre). 76ca584f7 : 11,6 -> 6,6 ms,
deux passes d'environ 2,6 ms et l'admission ; le premier `compress()` est passé de 76 à 6,6 ms
en tout. La passe des autres variantes n'a pas bougé (device_bench, MI300A, 8 Gio :
`compress()` de 10 Go où chaque chunk se replie, 4,7 / 3,7 ms à S = 256 / 1024, comme au
tableau plus haut ; les lignes `assign()` dans le bruit des runs précédents).

**Les renumérotations de bande** (9,2x le plat sur le GH200, 35x sur le MI300A, contre 1,7x et 2x
pour `zero_any`) : un profil Nsight Systems sur la RTX A1000 met 2,97 ms d'une renumérotation
dans `array_band` -- `Writer::assign`, un thread par entrée, dans des chunks motif -- et 0,06 ms
dans le settle qui les remplit depuis leur motif. Le coût est celui de la première écriture
d'`assign()` dans un chunk sans buffer (le claim, le buffer frais, le bitmap `written` : la
« première écriture, grid-stride » de `device_bench`, 44x à 72x sur le MI300A), pas celui du
motif : les chunks de `zero_any` sont tous matérialisés dans ce banc, ses écritures y sont de
simples stores. Les mêmes renumérotations par `parallel_for_chunks` (un bloc par chunk, le vote
avant de matérialiser), à ff3b39e44, rapportées au plat :

| | écritures `assign()` | écritures `parallel_for_chunks` | son `compress()` |
|---|---|---|---|
| RTX A1000, zero_any / pattern | 1,52x / 8,06x | 1,46x / 1,65x | |
| GH200, zero_any / pattern | 1,71x / 9,35x | 1,55x / 2,00x | 3,6 / 3,4 ms |
| MI300A, zero_any / pattern | 2,03x / 39,6x | 1,72x / 2,34x | 4,7 / 7,1 ms |

Un code qui réécrit
des chunks entiers d'un tableau pattern les écrit par `parallel_for_chunks` ; `assign()` est
pour les écritures dispersées.

**Étape 0, faite sur le GPU du portable (RTX A1000, sm_86, novembre 2026)**, 1 Gio de
doubles, rapports au tableau plat (détails et bench dans [gpu/proto](../gpu/proto/README.md)) :

| | S = 256 | S = 1024 | critère |
|---|---|---|---|
| lecture, tous les chunks matérialisés | 1,04× | 1,23× | ≤ 1,5× : tenu |
| écriture dans des chunks matérialisés | 0,82× | 1,08× | ≤ 2× : tenu |
| `compress()` de 10 Go, transposé à 3,35 To/s | 4,1 ms | 3,0 ms | ≤ 10 ms : tenu |
| première écriture, réservation / alignée (course) | 2,2× / 1,9× (5,5×) | 3,4× / 1,2× (25×) | -- |
| réécriture de plages + `finalize()`, réservation / alignée (course) | 3,7× / 4,2× (4,4×) | 2,1× / 1,9× (4,1×) | -- |

Les critères tiennent sur le portable, sur le GH200 et sur le MI300A (ci-dessous ; sur le
MI300A, l'écriture avec le load relaxed seulement). Le prototype n'utilise ni
CUB ni hipCUB : `compress()` lance un bloc par chunk avec un vote `__syncthreads_and`, et les
tampons retournent à la pile libre sans passe de compaction.

**GH200 (H100, 132 SMs, HBM3 à 3,7 To/s mesurés), 8 Gio de doubles**, premier passage (le
prototype de 91d7af328) :

| | S = 256 | S = 1024 | critère |
|---|---|---|---|
| lecture, tous les chunks matérialisés | 1,04× | 1,04× | ≤ 1,5× : tenu |
| écriture dans des chunks matérialisés (lecture acquire) | 1,46× | 1,75× | ≤ 2× : tenu, mais de peu |
| `compress()`, tous les chunks se replient : 10 Go extrapolés depuis 8 Gio | 7,7 ms | 4,6 ms | ≤ 10 ms : tenu |
| première écriture, course / réservation / alignée | 15,6× / 17,7× / 5,1× | 21,8× / 14,4× / 1,8× | -- |
| réécriture de plages + `finalize()`, course / réservation / alignée | 7,5× / 6,9× / 6,1× | 5,4× / 3,4× / 2,7× | -- |

Ce que la grosse carte montre, et que le portable cachait derrière ses 170 Go/s :

- **Le chemin d'écriture est limité par une seule lecture de descripteur en vol par warp.**
  Un store dans un tampon peut toucher les descripteurs (aliasing) : le compilateur ne peut
  donc pas lancer la lecture du descripteur de l'écriture suivante avant le store courant, et
  chaque warp attend environ 1 µs par écriture. Un second passage a mesuré les lectures
  acquire, relaxed et simple (`WriteLoad`) à égalité (1,48× à 1,52×) : la barrière n'était pas
  en cause. Le chemin aligné, qui lit le descripteur une fois par bloc, coûte 1,12× à
  S = 1024 ; le bench mesure aussi quatre descripteurs lus d'avance par thread (ce que peut
  faire une boucle de façade).
- **Une matérialisation est une chaîne d'allers-retours, sur deux compteurs globaux** (le
  sommet de la pile libre et le bump), payée à chaque pas du grid-stride : la réservation ne
  fait pas mieux que la course à S = 256. Deux raccourcis essayés entre-temps ont aggravé les
  choses et ont été annulés. Le premier jetait un coup d'œil à la pile libre avant son
  atomique ; or, dans le bench, la première écriture suit un repli, donc la pile est pleine et
  le coup d'œil ajoute un aller-retour. Le second faisait une seule barrière device par le
  leader après la barrière de warp, au lieu d'une par lane, si bien que les barrières
  s'exécutaient l'une après l'autre. Première écriture : 5,1× → 9,0× (S = 256), 1,8× → 2,5×
  (S = 1024). Les compteurs sont maintenant **partitionnés** : chaque arène est découpée en
  128 shards, chacun avec son bump et son segment de pile libre. Un chunk alloue dans son shard
  d'origine (son indice modulo 128), puis dans les suivants, et un tampon revient au shard de
  son adresse.
- **`compress()`** : un warp par chunk est maintenant le défaut (GH200 : 83 % de la bande
  passante en flux à S = 1024, contre 66 % avec un bloc par chunk). À S = 256, les deux
  n'atteignent que 36 à 39 % quand tous les chunks se replient : le coût est l'empilement sur
  la pile libre de chaque repli, sur un seul compteur (un scan sans repli prend 0,96 ms contre
  6,4 ms), que les shards répartissent.
- **S = 1024 est la géométrie GPU** : égale ou meilleure sur toutes les lignes sauf deux (la
  première écriture en course, et `assign()` dans des chunks matérialisés).
- **Un bug du chemin de course, trouvé en route** : chaque lane quittait la boucle de
  regroupement dès que son groupe était traité, si bien que les shuffles des tours suivants
  s'exécutaient avec des masques changeants pendant que d'autres lanes étaient encore dans le
  travail de leur groupe. Avec clang-CUDA et l'allocation partitionnée, plus lente, certaines
  lanes pré-remplissaient alors le mauvais tampon, et des tampons publiés gardaient des
  éléments jamais écrits (un passage de test sur deux). Le regroupement est maintenant
  uniforme sur le warp, comme l'était déjà celui de la réservation (`group_by_chunk`), et
  16 passages sur 16 réussissent.

**Troisième passage GH200** (eb29b07df : 128 shards, shard d'origine = indice du chunk modulo
128), 8 Gio :

| | S = 256 | S = 1024 |
|---|---|---|
| écriture dans des chunks matérialisés, acquire / 4 lectures d'avance | 1,85× / 1,24× | 1,79× / 1,21× |
| écriture dans des chunks matérialisés, alignée | 1,71× | 1,43× |
| première écriture, course / réservation / alignée | 15,1× / 14,8× / 5,0× | 22,1× / 14,3× / 2,3× |
| réécriture de plages + `finalize()`, course / réservation / alignée | 5,9× / 4,5× / 4,5× | 5,1× / 2,7× / 2,4× |
| `compress()` par warp, tous les chunks se replient | 62 % | 67 % |

- Quatre lectures de descripteur d'avance ramènent l'écriture à 1,2× : l'explication par une
  seule lecture en vol tient, et la boucle de la façade lira ses descripteurs par lots.
- Les shards ont aidé là où les compteurs étaient disputés (replis à S = 256 : 36 % → 62 % ;
  réécritures de plages en réservation). En revanche, l'écriture dans des chunks matérialisés
  (1,48× → 1,85×), les chemins alignés et les replis à S = 1024 (83 % → 67 %) ont ralenti. Ce
  n'est pas la place des tampons : un shard d'origine par série de 1, 64 ou 1024 chunks a donné
  les mêmes mesures. Les séries de 64 concentraient de plus les allocations sur un shard de
  16 tampons : 9 fois plus de CAS perdus, et une arène pourtant large épuisée. Option
  abandonnée. Ce n'est pas non plus le nombre de registres. Le chemin lent, compilé en ligne,
  faisait bien passer le kernel d'écriture de 32 à 38 registres (48 warps résidents par SM au
  lieu de 64). Mais imposer 32 registres avec `__launch_bounds__(256, 8)` a donné 1,92×, et le
  kernel à quatre lectures d'avance, qui débordait alors ses pointeurs en mémoire, est passé
  de 1,24× à 2,46× ; annulé. Le 1,5× à 1,9× d'`assign()` dans un chunk matérialisé bouge avec
  des changements de code sans rapport (1,75× à S = 1024 au premier passage). Plutôt que
  d'autres suppositions, l'étape suivante est un profil Nsight Compute du kernel d'écriture
  (occupation, raisons d'attente). Ce qui est solide : quatre lectures de descripteur d'avance
  par thread donnent 1,2×, et les boucles de la façade seront écrites ainsi.
- La première écriture via `assign()` reste entre 15× et 22× : son coût est la chaîne de
  latence d'une matérialisation plus que les compteurs ; le chemin aligné reste la réponse de
  la façade.

**Profil Nsight Compute sur le GH200** (S = 256, 1 Gio, nvcc 12.4) :

| kernel | registres, occupation (théorique / atteinte) | débit HBM | attente principale |
|---|---|---|---|
| `write_ramp<Flat>` | 32, 100 % / 82 % | 90 % | file mémoire pleine (limité par la bande passante) |
| `write_ramp<View>`, chunks matérialisés | 38, 75 % / 66 % | 46 % | long scoreboard 69 % (attente de la lecture du descripteur) |
| `write_ramp<View>`, première écriture (matérialise) | 38, 75 % / 74 % | 7 % | barrière mémoire 46 %, puis long scoreboard 31 % ; 26 threads actifs par warp |

- L'écriture dans un chunk matérialisé est limitée par la latence de la lecture de son
  descripteur (une seule en vol par warp), l'occupation limitée par les registres venant en
  second. Les quatre lectures d'avance (1,2×) traitent la première cause. Les boucles de la
  façade liront leurs descripteurs par lots, et `assign()` lui-même ne sera pas réglé
  davantage.
- La première écriture attend les barrières du pré-remplissage (un `__threadfence` par lane).
  La publication passe maintenant par un seul CAS (échange) release du lane qui publie, après
  la barrière de warp ou de bloc (`PROTO_PUBLISH=1`, le défaut ; `0` garde une barrière par
  lane, pour comparer). L'essai précédent, avec une barrière par le leader, avait été mesuré
  avec le coup d'œil à la pile libre et annulé avec lui : c'est sa première mesure seule.

**Publication, même session** (8 Gio) : un seul CAS release au lieu d'une barrière par lane
fait passer la première écriture alignée de 4,95× à 4,59× (S = 256) et de 2,32× à 2,17×
(S = 1024), et ses réécritures de plages de 4,51× à 4,28× et de 2,40× à 2,35×. C'est neutre sur
`assign()` (course et réservation à 2 % près). Gardé par défaut.

**Étape 0 côté NVIDIA : terminée.** Les trois critères tiennent sur le GH200 (lecture à
1,04×, écriture dans un chunk matérialisé sous 2×, `compress()` de 10 Go en 4,4 à 4,8 ms). Les
conclusions qui passent à l'étape 1 :

- S = 1024 est la géométrie GPU.
- Les boucles de la façade prennent le chemin aligné (première écriture à 2,2×, réécritures de
  plages avec `finalize()` à 2,4× à S = 1024) et lisent leurs descripteurs par lots (1,2× pour
  l'écriture dans des chunks matérialisés).
- `assign()` dans les kernels quelconques utilise la réservation, avec un regroupement
  uniforme sur le warp. C'est un repli correct (première écriture à 14×, réécritures de plages
  à 2,7× à S = 1024), pas un chemin rapide.
- Compteurs d'arène partitionnés par arène (replis à S = 256 : 36 % → 62 %) ; `compress()`
  avec un warp par chunk.

**MI300A** (24/11/2026, gfx942, 228 CU en six XCD, HBM3, 8 Gio de doubles, 57b489d70).
`proto_test` passe tous les cas : wavefronts de 64, claim (aucune attente abandonnée), loads
relaxed et plain, chemin aligné sur les chunks, rejeux.

| | S = 256 | S = 1024 | critère |
|---|---|---|---|
| lecture, tous les chunks matérialisés | 1,47x | 1,45x | <= 1,5x : tenu, de justesse |
| écriture dans des chunks matérialisés, load acquire / relaxed | 66x / 1,40x | 64x / 1,34x | <= 2x : tenu avec le load relaxed seulement |
| écriture dans des chunks matérialisés, 4 loads relaxed d'avance / alignée | 1,11x / 16,7x | 1,09x / 4,2x | -- |
| `compress()` par warp, tous les chunks se replient : 10 Go à 3,35 To/s | 3,9 ms | 2,8 ms | <= 10 ms : tenu |
| première écriture, race / claim, load acquire | 366x / 504x | 393x / 603x | -- |
| première écriture, race / claim, load relaxed | 306x / 436x | 323x / 538x | -- |
| première écriture, alignée | 48x | 15x | -- |
| réécritures de plages + `finalize()`, race / claim, load acquire | 113x / 136x | 103x / 136x | -- |
| réécritures de plages + `finalize()`, race / claim, load relaxed | 64x / 84x | 39x / 64x | -- |
| réécritures de plages + `finalize()`, alignée | 37x | 14x | -- |

- **Un acquire ou un release à l'échelle du device est une opération de cache, pas
  l'ordonnancement d'une adresse.** Le L2 du gfx942 appartient à un XCD et n'est pas cohérent
  avec les cinq autres : un acquire l'invalide (`buffer_inv sc1`), un release réécrit ses
  lignes modifiées (`buffer_wbl2 sc1`). L'assembleur des deux programmes en contient (88 et
  196 occurrences, `-save-temps`). Leur coût est par opération, quelle que soit l'adresse : un
  acquire par bloc et par chunk, sans release, rend déjà l'écriture alignée dans des chunks
  matérialisés 16,7x (S = 256, quatre fois plus de chunks) et 4,2x (S = 1024) ; la première
  écriture ajoute le release de chaque publication (48x et 15x, contre 5,0x et 2,3x sur le
  GH200).
- **Le load relaxed est le chemin d'écriture sur AMD** (1,34x à 1,40x, 1,1x avec quatre loads
  d'avance), et `proto_test` le valide sur le MI300A. Il ne sauve pas la première écriture par
  `assign()` (-15 %) : ce coût est dans la matérialisation, ses acquires, ses attentes et son
  release.
- **Race sur AMD** : ~12 CAS perdus par chunk à S = 1024 (5 sur le GH200) ont épuisé une arène
  large ; le premier passage a perdu des écritures sur un append-buffer plein (le test, qui
  s'arrêtait à la première erreur, fait maintenant tourner chaque cas et donne n entrées aux
  cas larges).

Étape 0 sur le MI300A : les trois critères tiennent, l'écriture avec le load relaxed ; la
matérialisation non, 15x au mieux. Ouvert pour l'étape 1, à mesurer avant d'écrire l'arène
device : pas d'acquire à l'échelle du device sur le chemin d'écriture (une frontière de noyau
ordonne déjà ce que les noyaux précédents ont publié ; seuls les chunks publiés dans le noyau
en cours demandent plus), et pas de release par matérialisation -- par exemple un chemin aligné
qui publie par un CAS relaxed et qui, au lieu d'écrire dans un buffer qu'un autre bloc du même
noyau a publié, passe par l'append-buffer (rare sur des plages alignées), ou des publications
groupées par bloc.

**Publication relaxed sur le MI300A** (e1b224191, `set_relaxed_publish(true)` : voir
[gpu/proto](../gpu/proto/README.md), « Coordination per chunk »). `proto_test` passe, ses trois
cas relaxed compris. Le chemin aligné, avant -> après :

| | S = 256 | S = 1024 | GH200, acquire/release (S = 256 / 1024) |
|---|---|---|---|
| première écriture | 47x -> 13,9x | 15x -> 3,4x | 5,0x / 2,3x |
| écriture dans des chunks matérialisés | 16,6x -> 1,53x | 4,2x -> 0,79x | 1,71x / 1,43x |
| réécritures de plages + `finalize()` | 36x -> 7,6x | 13,6x -> 3,0x | 4,5x / 2,4x |

Sans acquire ni release dans le noyau, le MI300A à S = 1024 arrive à 1,5x du GH200 avec.

**Et sur le GH200** (même commit ; `proto_test` passe), avant -> après : première écriture
4,72x -> 4,20x (S = 256) et 2,17x -> 1,83x (S = 1024) ; écriture dans des chunks matérialisés
1,83x -> 1,81x et 1,12x -> 1,16x ; réécritures de plages + `finalize()` 5,23x -> 5,05x et
2,09x -> 2,21x. Elle ne coûte rien sur NVIDIA et gagne sur la première écriture : **la
publication relaxed est le chemin aligné de l'étape 1, sur les deux constructeurs (tranché par
le prototype).**

**Étape 1, commencée (novembre 2026).** Les fonctions que partagent les versions hôte et device
sont dans la bibliothèque, compilées pour les deux :

- `CHUNK_HD` (`chunk/internal/host_device.h`) vaut `__host__ __device__` dans une unité de
  traduction CUDA ou HIP, et rien sinon. Il marque la géométrie (`StaticChunkSize`,
  `ChunkElems`, `log2int`), l'identité des valeurs (`same_value`, `identity_less`,
  `ValueIdentity::same`, parties de `std::complex` et de `std::array` comprises) et le test
  d'uniformité d'un chunk, `internal::walk_constant` (`chunk/internal/constant_walk.h`), qu'appellent
  les parcours de compression du CPU et `device::View::uniform()` (la passe `compress()` du device
  a sa propre boucle par warp), et l'arithmétique des motifs de la variante pattern,
  `internal::wrapping_add` / `wrapping_sub` (`chunk/internal/wrapping.h`).
- `device_core_validation` (`-DCHUNK_DEVICE_CORE_CHECK=ON`) les exécute dans un noyau CUDA et
  les compare à l'hôte, zéros signés et charges utiles de NaN compris. Il compile avec
  `-Werror=all-warnings` sous nvcc, qui ne fait qu'avertir quand une telle fonction en appelle
  une de l'hôte. Il passe avec nvcc 13.1 (T1000, sm_75), sur le GH200 (sm_90) et avec clang 23.

Dans `chunk/public/chunk/device/`, à partir du prototype (`gpu/proto/zero_any_device.h`) :

- `chunk_desc.h`, `view.h` : le descripteur de chunk et le chemin de lecture
  (`device_core_validation`).
- `backend.h`, `atomics.h` : CUDA ou HIP, choisi par le compilateur ; les appels hôte (allouer,
  copier, synchroniser, avec une exception en cas d'échec) et les atomiques device, toutes
  relaxed (13, MI300A).
- `arena.h` : `DeviceArena`, les arènes de buffers à 128 shards chacune (un bump et un segment
  de pile libre par shard), où puisent les noyaux d'écriture, que la passe de compression
  réalimente, et qui grandissent entre les phases. `device_arena_validation` vérifie les prises
  concurrentes (chaque buffer une fois, épuisement, aucun recouvrement), les restitutions, la
  croissance et les shards d'origine ; il se compile en CUDA ou en HIP
  (`-DCHUNK_DEVICE_LANGUAGE=HIP`) et passe sur la T1000, le GH200 et le MI300A.

- `warp.h`, `block_write.h`, `array.h` : l'écriture alignée sur les chunks avec la publication
  relaxed (13). `Writer::write` (un bloc par appel, une partie d'un chunk) : descripteur lu en
  relaxed, vote, un buffer pris dans l'arène et publié par un CAS relaxed, marqué frais quand
  le bloc n'écrit qu'une partie du chunk (`is_fresh`, `chunk_desc.h`) ; chaque bloc note ses
  éléments dans le bitmap `written` du chunk, et `settle_fresh` met la constante dans les
  autres après le noyau. `device::Array` possède les descripteurs, l'arène et les listes :
  `parallel_for_chunks(lo, hi, f)`, ou `writer()` dans un noyau de l'appelant et `finish(f)`
  après. Quand l'arène est épuisée, un bloc n'écrit rien dans ce chunk et note sa plage ;
  `finish` agrandit l'arène et réécrit la plage avec le même f (pas d'append-buffer : f doit
  être une fonction de i). Un CAS perdu range son buffer dans une liste rendue à `finish`.
  `device_write_validation` le compare à un miroir hôte (plages partagées par deux blocs, deux
  noyaux avant un seul `finish`, écritures de la constante seule, petites arènes, chunks de fin,
  constante non nulle), et échoue si le remplissage ou la réécriture des plages ratées est cassé.
  Il passe sur la T1000, le GH200 et le MI300A.

- `compress.h` : la passe de compression, `Array::compress()`. Un warp par chunk, en
  grid-stride ; un chunk matérialisé dont les éléments sous n sont une seule valeur
  (`same_value`) la prend pour constante et rend son buffer à l'arène (après `normalise()`, sans
  prise en même temps) ; la fin du dernier chunk n'est pas comparée. `device_write_validation`
  la lance après chaque tour contre un modèle hôte (replis comptés, éléments, chunks
  matérialisés et buffers en usage vérifiés à nouveau), et échoue si la fin du dernier chunk
  est comparée ou si un buffer n'est pas rendu. Elle passe sur la T1000, le GH200 et le MI300A.

- La conversion hôte <-> device : `Array::assign(state)` charge un `ArrayState` (l'`export_array()`
  d'un tableau hôte, `chunk_exchange.h`), `Array::image()` en rend un pour `import_array()`.
  Seuls les chunks matérialisés voyagent (un motif est déplié), par lots de 64 Mio ; un chunk
  compressé se réduit à son descripteur. nvcc ne compile pas les en-têtes des tableaux hôte (il
  rejette leurs membres statiques inline de templates, section 14) : un programme convertit donc
  en deux unités de compilation, `export_array()` / `import_array()` dans une unité C++,
  `assign()` / `image()` dans l'unité device, l'état passant de l'une à l'autre. Les types de
  l'état sont passés dans `chunk/internal/chunk_state.h`, que les deux incluent (l'interface de
  `chunk_exchange.h` ne change pas). `device_convert_validation` est construit ainsi : un
  `zero_any::Array` hôte avec des chunks à la première valeur, à une seconde valeur et
  matérialisés part sur le device, y est écrit et compressé (dix chunks se replient sur 2,5,
  de nouveau une seconde valeur côté hôte), et revient égal à un miroir hôte. Il passe sur la
  T1000, le GH200 et le MI300A. En HIP, les deux unités doivent utiliser le même libstdc++ : le clang de
  ROCm choisit son propre GCC (gcc-toolset-12 sur le nœud du MI300A, contre GCC 14.1 pour
  l'unité C++, et l'édition de liens échouait) ; la construction passe donc
  `-DCMAKE_HIP_FLAGS=--gcc-install-dir=<celui du compilateur C++>`, sinon la configuration
  saute le test en le disant.

- `examples/device_bench` : les mesures du banc du prototype sur `device::Array` (lecture,
  écriture alignée, réécritures de plages, `compress()`, conversion), contre un tableau plat,
  pour vérifier le portage. T1000 (0,5 Gio, S = 256 / 1024) : lecture 1,02x / 0,96x,
  première écriture 1,59x / 0,86x, écriture dans des chunks matérialisés 0,92x / 0,80x,
  réécritures de plages + `compress()` 4,8x / 2,0x, `compress()` de 10 Go 2,5 / 2,4 ms quand
  tout se replie ; `assign()` et `image()` 3 Go/s (mémoire hôte paginée, une boucle de copie
  élément par élément : pas optimisé).
  Sur les gros GPU (8 Gio de doubles), bibliothèque contre prototype (publication relaxed) :

  | S = 1024 | GH200 | GH200 proto | MI300A | MI300A proto |
  |---|---|---|---|---|
  | lecture, tous les chunks matérialisés | 1,04x | 1,03x | 1,32x | 1,45x |
  | première écriture alignée (+ `finish()`) | 1,56x | 1,83x | 1,60x | 3,4x |
  | écriture dans des chunks matérialisés | 1,17x | 1,16x | 1,21x | 0,79x |
  | réécritures de plages + `compress()` | 2,41x | 2,21x | 3,31x | 2,99x |
  | `compress()` de 10 Go, tout se replie | 3,5 ms | 3,5 ms | 3,7 ms | 2,9 ms |

  À S = 256 : lecture 1,04x / 1,33x, première écriture 3,50x / 4,33x, écriture dans des chunks
  matérialisés 1,67x / 2,02x, `compress()` 4,0 / 4,7 ms (GH200 / MI300A). Le portage n'a rien
  perdu sur le GH200 ; sur le MI300A la première écriture est deux fois plus rapide que celle du
  prototype (qui comptait chaque matérialisation sur un compteur global) et l'écriture dans des
  chunks matérialisés plus lente (1,21x contre 0,79x à S = 1024, 2,02x à S = 256 : au
  critère), à examiner. La conversion : 12 à 18 Go/s sur le GH200 (pas optimisée).

- `Writer::assign` / `load`, `Array::finish()` : les écritures à indices quelconques sans acquire
  ni release à l'échelle du device, conçues et mesurées dans [gpu_assign_fr.md](gpu_assign_fr.md) ;
  `device_assign_validation` passe sur la T1000 et le MI300A. L'agrégation par warp des
  réservations a suivi (gpu_assign_fr.md, section 5 : sur le MI300A aucune attente abandonnée,
  écritures dispersées 1,05x à 1,69x l'écriture dispersée plate, première écriture en
  grid-stride 57x / 42x à S = 256 / 1024).

  Nouveau passage du banc complet sur le MI300A (491a05a87, 8 Gio) : par rapport au tableau du
  24/11/2026, la première écriture alignée 5,07x / 1,75x (contre 4,33x / 1,60x) et l'écriture
  dans des chunks matérialisés 2,15x / 1,27x (contre 2,02x / 1,21x ; au-delà du critère à
  S = 256), la lecture 1,33x / 1,31x, `compress()` de 10 Go 4,7 / 3,6 ms. La perte de 6 % à
  17 % du chemin aligné, mesurée contre 407674ad5 (avant `assign()`) sur un même créneau, est en
  partie l'écart du nœud d'un jour à l'autre (407674ad5 lui-même : 4,46x / 1,64x, et 2,08x pour
  l'écriture dans des chunks matérialisés à S = 256, déjà au-delà du critère) ; le reste était
  réel sur les écritures qui matérialisent, +13 % / +7 % sur la première écriture, une atomique
  device de plus par prise (l'emplacement de réserve essayé avant l'arène). Avec l'arène d'abord
  (fb14a408d) : 9,64 / 3,47 ms contre 9,41 / 3,44 ms avant `assign()`, les réécritures de plages
  égales ; l'écriture dans des chunks matérialisés garde +2 % à +3,5 % (le contrôle d'une
  réservation `assign()`). La conversion : 3,5 Go/s pour `assign()`, 1,5 Go/s pour `image()`
  (0,25 Gio ; à 1 Gio le job a manqué de mémoire hôte), pas optimisée.

- La variante `zero` (8.1) : `Variant` (`chunk_desc.h`), un paramètre template de `ChunkDesc`,
  `View`, `Writer` et `Array`, `zero_any` par défaut. `ChunkDesc<T, Variant::zero>` ne contient
  que le pointeur et `constant_of(d)` y lit `T{}` (`zero_value<T>()` : à partir d'octets nuls
  pour `std::complex` et `std::array` dans le code device, dont les constructeurs sont des
  fonctions hôte pour nvcc) ; la passe ne replie qu'à `T{}` ; le constructeur refuse une autre
  constante ; `assign(state)` matérialise un chunk compressé vers une autre valeur que `T{}`.
  Les validations font tourner les deux variantes : `device_core_validation` (la vue, la taille
  du descripteur), `device_write_validation` et `device_assign_validation` (repli vers +0,0
  seulement, -0,0 est une autre valeur), et `device_convert_validation` (un tableau hôte
  `zero_any` vers un tableau device `zero` : ses dix chunks de seconde valeur reçoivent un
  buffer et reviennent matérialisés). Elles passent sur la T1000 et le MI300A (là non plus,
  aucune attente de réservation abandonnée). `device_bench` mesure les deux variantes (un
  quatrième argument en choisit une). T1000, 0,5 Gio : la même chose au bruit près partout sauf
  pour `assign()` dispersé dans des chunks matérialisés, 1,67x contre 1,97x à S = 1024 (2,14x
  contre 2,22x à S = 256) : un accès aléatoire charge son descripteur, deux fois plus petit. La
  lecture d'un tableau compressé ne change pas (0,45x) : à cette taille les descripteurs restent
  dans le cache. MI300A, 8 Gio (bb4207da2), zero contre zero_any à S = 256 / 1024 : la lecture
  d'un tableau compressé 0,38x / 0,35x la lecture plate contre 0,65x / 0,62x (-42 % / -44 % : la
  lecture est un chargement de descripteur, 32 Mo de descripteurs contre 64 Mo à S = 256), le
  balayage de `compress()` -24 % / -16 %, l'écriture alignée dans des chunks matérialisés 2,09x /
  1,09x contre 2,15x / 1,27x, sa première écriture 4,70x / 1,65x contre 5,07x / 1,75x, les
  réécritures de plages avec `compress()` -8 % ; la lecture d'un tableau matérialisé, `+=` et
  les écritures dispersées dans des chunks matérialisés ne bougent pas (leurs buffers dominent).
  À S = 256 l'écriture dans des chunks matérialisés reste au-delà du critère de 2x dans les deux
  variantes.

- Le critère « même mémoire finale que la variante CPU à géométrie égale » :
  `device_memory_validation_zero_any` et `_zero` appliquent les mêmes six manches d'écritures à
  un tableau hôte et à un tableau device de la même variante (par `Writer::write` par plage et
  par `Writer::assign` par élément : 0,0 et -0,0, une constante par chunk, NaN avec payload, le
  dernier chunk partiel, des zéros partout) et comparent les dispositions chunk par chunk après
  chaque `shrink_to_fit()` / `compress()` : genres, constantes bit à bit, éléments. Elles sont
  égales, à une différence connue près : en `zero_any`, un dernier chunk partiel uniforme sur
  ses éléments valides se replie sur le device et garde son buffer sur l'hôte. L'hôte teste un
  chunk sur ses `chunk_size()` éléments, queue au-delà de `size()` comprise (elle contient la
  constante de la matérialisation du chunk) ; le device compare les éléments sous n. Un buffer
  de plus sur l'hôte, au plus un par tableau. **Défaut CPU, à corriger sur develop si on le
  veut** : faire passer le nombre d'éléments valides du dernier chunk par `ChunkElems` (les
  trois mises en file du proxy d'écriture, les balayages des tableaux, le repli au rechunk),
  avec un compte qu'un `resize()` entre la mise en file et la passe ne peut pas rendre périmé,
  et le rejeu des écritures différées. Pas en `zero` (sa queue vaut 0, sa seule valeur de
  repli). Les deux passent sur la T1000 et le MI300A, avec les mêmes dispositions.

- CI (`.github/workflows/device.yml`, sur la branche `gpu`) : compilation seule, les runners
  hébergés n'ont pas de GPU. nvcc 13.1 pour sm_75 et sm_90, et ROCm 7.2.4 pour gfx942,
  construisent toutes les validations device et `device_bench` (premier run vert, 25/11/2026).

**Étape 3, commencée (novembre 2026) : la façade Kokkos.** Les bancs visent les codes Kokkos et
Arcane, Kokkos d'abord. `chunk/device/kokkos_adaptor.h` : `device::kokkos::Array<T, S, V>`
possède un `device::Array` ; `write()` donne un accès en écriture (`w(i) = v`, `w(i) += v`, `-=`,
`*=`, `/=`, `T x = w(i)` : `Writer::assign` / `load` depuis une `KOKKOS_LAMBDA`), `end_write()`
termine la phase (fence, `finish()`), `read()` donne la `View` d'une phase de lecture,
`parallel_for_chunks(lo, hi, f)` est la boucle alignée de la bibliothèque (ses propres noyaux :
les équipes CUDA de Kokkos sont sur `threadIdx.y`), `compress()`, `bytes()` / `arena_bytes()`.
`-DCHUNK_DEVICE_KOKKOS=ON -DCHUNK_KOKKOS_ARCH=TURING75 | HOPPER90 | AMD_GFX942_APU` récupère
Kokkos 5.3.0 (SHA-256 épinglé ; `CHUNK_KOKKOS_URL` accepte une archive locale là où le curl de
CMake n'atteint pas GitHub), compilé pour CUDA ou HIP comme langage CMake, sans rocThrust. Sur le
MI300A, le compilateur HIP ne doit pas viser GCC 14.1, dont il refuse le `<format>` (`++this` dans
`bits/unicode.h` ; Kokkos inclut `<chrono>`) : GCC 15 ou 16. `kokkos_validation` passe sur la
T1000 et le MI300A. Il passe aussi sur le GH200 (nvcc 13.3, `HOPPER90`) et sur le MI300A
avec ROCm 10.2 (`e926f8f4b`), avec les noms par variante (`zero::KokkosArray`, ...). Le clang de
ROCm 10.2 compile Kokkos 5.3.0 ; dans un step qui n'a pas tout le nœud, ses compilations ont été
tuées faute de mémoire à 48 en parallèle et sont passées à 4 (`scripts/device_check.sh --kokkos
<archive> --jobs N` : 8 par défaut ; l'archive parce que les nœuds de calcul n'atteignent pas
GitHub).

Brancher Kokkos a trouvé quatre défauts de la bibliothèque, corrigés : `Writer::assign` / `load`
n'étaient que `__device__` (désormais `CHUNK_HD`, un appel hôte avorte ; une branche
`KOKKOS_IF_ON_DEVICE` dans la lambda de l'appelant ne se lançait pas) ; `lane_id()` valait
`threadIdx.x % warp_size`, 0 pour toutes les lanes d'un bloc de `RangePolicy` Kokkos (ses threads
sur y), et l'agrégation par warp ne finissait jamais (désormais la lane matérielle) ; l'arène
grandissait par petits pas jusqu'à `max_arenas` (désormais d'un huitième au moins) ; et l'écriture de
la constante du chunk après un ajout du même élément par le même thread était perdue, le rejeu
appliquait la valeur antérieure (MI300A, sommes de contrôle fausses et variables d'un run à
l'autre ; l'étape 0 de `device_assign_validation` le reproduit sur la T1000).

`examples/kokkos/kokkos_shrink_bench` : le motif d'accès de shrink_bench sur cinq
`Kokkos::View<double*>` et sur cinq tableaux de la façade, les mêmes noyaux : les bandes
d'initialisation (`bench_phase_fill.cpp`, par `parallel_for_chunks`), puis à chaque itération une
fenêtre aléatoire (`bench_phase_compute.cpp` : les écritures avant et après, la fenêtre réécrite,
20 passes de lecture, 2 passes de lecture-modification-écriture), une remise à zéro toutes les
iters/10, `compress()` toutes les N. MI300A, 5 x 2^30 doubles, 2000 itérations, fenêtres de 10^5
(871d5a370 -> a777dfc35, le settle par liste plus bas) :

| | zero_any | zero |
|---|---|---|
| mémoire tenue à la fin / les 42,95 Go des vues | 1,51 Go (3,5 %) | 19,2 Go (44,6 %) |
| avec les buffers libres des arènes | 1,98 Go (4,6 %) | 22,3 Go (52 %) |
| initialisation (alignée) | 0,55x -> 0,54x | 47,5x -> 46,6x |
| allocation + initialisation (c4dad808f) | -- | 0,64x |
| boucle | 2,84x -> 2,09x | 2,26x -> 1,86x |
| 20 passes de lecture / 2 passes RMW | 1,00x / 4,44x -> 1,01x / 4,15x | 1,01x / 4,14x -> 1,01x / 4,04x |
| écritures autour de la fenêtre / fenêtre réécrite | 36x / 39x -> 15,2x / 21,7x | 24x / 19x -> 11,6x / 10,6x |
| attentes de réservation (a777dfc35) | 3,6 millions | 2,0 millions |

Sommes de contrôle égales à celles des vues dans les deux runs, aucune attente abandonnée. L'initialisation coûtait 23x et les arènes 20 Go
avant qu'un chunk compressé écrit en entier avec une seule valeur ne la prenne comme constante
(`Writer::fold_whole`, 7.3). Les petites phases (une fenêtre fait environ 100 chunks par tableau,
15 us à plat) paient `end_write()` : une lecture des compteurs, le settle, des fences. Depuis ce
run, `finish()` décide de chaque étape d'après une seule lecture des compteurs, le settle ne visite
que les chunks publiés frais par la phase (une liste) sans synchronisation, et `write()` ne fait
plus de fence : T1000, 5 x 2^24, la boucle d'environ 2,0x à 1,24x-1,46x (zero_any) et 1,07x-1,26x
(zero), sommes égales ; le MI300A de 2,84x à 2,09x et de 2,26x à 1,86x (le tableau). Ce que paie
la boucle maintenant, zero_any : les lectures (1,21 s sur 2,88, à la vitesse des vues), les
écritures autour et dans la fenêtre (environ 1 s contre 55 ms à plat, 3,6 millions d'attentes de
réservation : des threads qui attendent qu'un autre matérialise leur chunk), les passes RMW
(0,5 s), compress() (0,17 s). L'initialisation de `zero` (47x), c'est son allocation : celle des
vues (mises à zéro, 1,84 s) n'était pas chronométrée, la croissance des arènes tombe dans le
remplissage (c4dad808f chronomètre les deux). Allocation et initialisation ensemble : 1,29 s,
0,64x celles des vues. Une arène dimensionnée dès le départ (1/2 des chunks) déplace le coût :
0,92 s d'allocation, un remplissage de 0,24 s (le premier accès à 18 Go de buffers), 1,16 s en
tout ; le premier passage raté et le second coûtent environ 50 ms. Rien à changer dans la
bibliothèque.

Depuis décembre 2026 il porte aussi les autres tableaux de shrink_bench, avec les types, tailles
et valeurs du bench CPU (`bench_phase_struct.cpp`, `bench_phase_mask.cpp`,
`bench_phase_conn.cpp`) : `array_point` (`Point3`, trois doubles) et `array_cell` (`Cell` : int32,
float) de sz éléments, leur fenêtre écrite à chaque itération et remise à zéro avec les cinq ;
`array_mask`, sz/32 booléens en segments de 4096 tout faux, tout vrai, aléatoires ou épars (un
`KokkosBitArray` en `zero_or_value`, l'`Array<bool>` de la variante sinon, 32 booléens par mot
pour le run à plat, comme `std::vector<bool>`) ; `array_conn`, les 8 numéros de nœuds d'environ
sz/32 / 8 hexaèdres, une bande sur 16 renumérotée à chaque itération (un tableau `pattern` en
`zero_or_value` et `zero_any`, `zero` sinon). Un thread par élément ; chronométrés, mesurés et
vérifiés à part des tableaux principaux (plus bas), puis un total de tous les
tableaux. `--no_struct`, `--no_mask`, `--no_conn`, `--mask_scale x` et `--conn_scale x` comme sur
le CPU. Les indices sont sur 64 bits, comme dans la déclinaison int64 de shrink_bench. Et les dix autres tableaux de
`bench_phase_fill.cpp` / `bench_phase_compute.cpp` (`array_int`, `_complex` en `Kokkos::complex`,
`_float`, `_short`, `_char`, `_long`, `_ulong`, `_quant`, `_bool`, `_bool_bits`, un `BitArray` en
`zero_or_value`) : les phases exécutent alors les corps de boucle du CPU sur les quinze tableaux, un
noyau fusionné par boucle du CPU -- y compris les parties des cinq que le bench avait laissées (les
mises à jour d'arr2 à arr5 de la lecture-modification-écriture, la bande [4/10, 5/10) de la
fenêtre, le drapeau des passes de lecture tiré d'`array_bool`) -- avec les chaînes d'opérateurs sur
un élément en registres. `--no_others` redonne le bench à cinq tableaux, celui que mesurent les
tableaux de cette section. Non portés : les équipes, les phases de stress, les opérations de plage
du balayage de remise à zéro, les écritures différées, le rechunk des quinze tableaux principaux
(struct, mask et conn rechunkent, 9.3).

Les dix-neuf tableaux à 2^27 (2000 itérations, fenêtres jusqu'à 13421, `compress()` toutes les
10, `all`), GH200 (nvcc 13.3) et MI300A (ROCm 10.2), décembre 2026 (93e128bf0) ; sommes de
contrôle égales à celles du run à plat partout :

| | `zero_any` | `zero_or_value` | `zero` |
|---|---|---|---|
| mémoire à la fin, tous les tableaux (à plat : 16,80 Go) | **1,02 Go (6,1 %)** | 2,32 Go (13,8 %) | 5,58 Go (33,2 %) |
| boucle / à plat, tous les tableaux, GH200 / MI300A | 2,34x / 1,96x | 2,29x / 1,87x | **1,60x / 1,46x** |
| les quinze tableaux principaux (à plat 12,48 Go) : mémoire | 0,86 Go (6,9 %) | 1,77 Go (14,2 %) | 4,32 Go (34,6 %) |
| boucle / à plat, GH200 / MI300A | 1,96x / 1,66x | 1,83x / 1,57x | 1,59x / 1,44x |
| la même avec `--no_others` (cinq tableaux), GH200 | 1,49x | 1,43x | 1,28x |
| fenêtre réécrite, GH200 / MI300A | 13,4x / 19,3x | 10,4x / 15,5x | 6,8x / 10,7x |
| écritures autour de la fenêtre | 8,5x / 13,7x | 7,9x / 12,7x | 6,2x / 10,9x |
| 20 passes de lecture | 0,92x / 0,83x | 0,93x / 0,83x | 0,92x / 0,86x |
| attentes de réservation | 99,5 M / 1,5 M | 91,6 M / 1,4 M | 72,5 M / 1,1 M |
| renumérotation d'`array_conn` (pattern ; `zero` : zero) | 7,3x / 6,4x | 8,1x / 5,4x | 1,31x / 1,35x |

Les lectures restent au coût des vues ou en dessous ; ce qu'ajoutent les dix autres tableaux, ce
sont les écritures de la fenêtre, un noyau qui touche quinze tableaux et donc quinze chunks à
matérialiser à la fois. Les ratios du MI300A sont plus bas parce que ses lectures, plus rapides
que les vues, font la moitié de sa boucle ; ses écritures coûtent plus cher rapportées au plat que
celles du GH200, avec soixante-dix fois moins d'attentes de réservation. Dans le bloc struct /
mask / conn, le coût est `array_conn` en tableau `pattern` : sa renumérotation et sa passe (2 à 3
fois le `compress()` de `zero`).

Les attentes de réservation n'étaient pas le coût de ces écritures : ce qu'elles attendaient
l'était. Un take passé un shard d'origine vide regardait les shards un par un, deux lectures
dépendantes chacun, 29 en moyenne (T1000, petites arènes) ; chaque arène a maintenant un masque
de ses shards à essayer (`ArenaDesc::avail`, effacé par un take qui trouve un shard vide, remis
par un give back), le suivant trouvé par ffs. Et les cinq tableaux d'une phase attendaient
chacun dans `end_write()`, une synchronisation et une copie bloquante des compteurs :
`kokkos::end_write(a1, ..., a5)` (`device::finish_all`) met les cinq copies en file et attend une
fois. T1000, 5 x 2^24, 400 itérations, runs alternés : zero_any écritures autour de la fenêtre
76 -> 52 -> 43 ms, fenêtre réécrite 58 -> 49 -> 39 ms, boucle 1,50x -> 1,39x -> 1,20x ; zero
38 -> 27 ms et 27 -> 17 ms, boucle 1,21x -> 1,13x (le masque laisse zero tel quel). MI300A,
5 x 2^30, 2000 itérations (7ee357b5e contre a707bbcf3), sommes égales, aucune attente
abandonnée, la mémoire inchangée :

| | zero_any | zero |
|---|---|---|
| boucle | 2,08x -> 1,77x | 1,87x -> 1,54x |
| écritures autour de la fenêtre | 440 -> 354 ms (12,6x) | 338 -> 255 ms (9,1x) |
| fenêtre réécrite | 529 -> 450 ms (18,2x) | 271 -> 171 ms (6,9x) |
| 2 passes RMW | 499 -> 256 ms (2,1x) | 486 -> 240 ms (2,0x) |

Le profil (rocprofv3, 5 x 2^26) : une phase d'écriture de fenêtre prenait environ 260 us, dont
cinq `hipMemset` du compte des buffers frais après chaque settle (13 us de temps hôte chacun),
cinq copies asynchrones des compteurs (5,5 us et un noyau de copie chacune), et les deux noyaux
du banc à 27 us chacun contre 3,4 us à plat. `settle_listed` vide maintenant la liste lui-même
et `finish_all` rassemble les compteurs de 16 tableaux au plus par un seul noyau (7381cc5ba) :
boucle 1,77x -> 1,64x (zero_any) et 1,54x -> 1,45x (zero) ; écritures autour de la fenêtre
354 -> 258 ms et 255 -> 193 ms, fenêtre réécrite 450 -> 380 ms et 171 -> 135 ms, RMW 256 -> 220 ms
et 240 -> 204 ms ; sommes égales.

Avec quinze tableaux (les dix autres du banc, décembre 2026), une phase lançait encore un
`settle_listed` par tableau, chacun environ 2,5 us de temps hôte et 3 us de temps GPU, l'un après
l'autre (nsys, GH200 : une fenêtre réécrite en environ 130 us, dont 45 pour son noyau).
`finish_all` règle maintenant en un seul lancement de `settle_listed_all` tous les tableaux dont
la phase n'a fait que publier des buffers frais (les autres passent par `finish_end()` comme
avant), et le banc termine une phase sur les quinze tableaux par un seul `end_write()` et les
compresse par un seul `compress()`. GH200, 2^27, deux runs chacun : écritures autour de la
fenêtre 260 -> 193 ms (zero_any), 186 -> 140 (zero), 242 -> 179 (zero_or_value) ; fenêtre
réécrite 349 -> 281, 167 -> 117, 268 -> 205 ; RMW 246 -> 209, 200 -> 160, 231 -> 186 ; la boucle
des quinze tableaux 1,95x -> 1,73x, 1,61x -> 1,41x, 1,81x -> 1,57x ; sommes égales. Sur le MI300A,
un run chacun à 6c5fc9b37 et à f092f8292 -- donc avec le take et les buffers à zéro (d278503fb,
f3cacd996, mesurés à part plus haut : environ -10 à -18 % sur ces écritures là-bas) en plus du
settle groupé : écritures autour de la fenêtre 493 -> 332, 391 -> 250, 457 -> 306 ms ; fenêtre
réécrite 539 -> 394, 299 -> 179, 434 -> 295 ; RMW 409 -> 346, 350 -> 292, 401 -> 351 ; la boucle
des quinze tableaux 1,66x -> 1,41x, 1,44x -> 1,24x, 1,57x -> 1,35x, tous les tableaux
1,96x -> 1,74x, 1,46x -> 1,30x, 1,87x -> 1,68x ; `compress()` inchangé. Pas
mesuré à part là-bas.

`array_conn` en tableau `pattern` (zero_any et zero_or_value) coûtait 7,8x à 8,6x le run à plat
contre 1,3x en zero : chaque itération renumérote une bande, 256 chunks matérialisés depuis leurs
motifs, que la passe d'une itération sur dix replie en motifs. `compress()` gardait libres 1,25
fois la plus grosse phase et rendait les arènes vidées, si bien que les neuf phases suivant chaque
passe faisaient regrandir l'arène l'une après l'autre : un comptage de l'arène (un noyau, une
attente, une copie par arène), une allocation, son memset, la liste des perdus réajustée --
environ 90 us de temps hôte par phase sur le GH200 contre un noyau de 34 us. La passe garde
maintenant ce qu'ont pris les phases entre deux passes (`peak_cycle_`), qu'elles tenaient juste
avant elle : le pic ne change pas. GH200, 2^27, deux runs chacun contre d5218acd1 : `array_conn`
renuméroté 439 -> 246 ms (zero_any) et 480 -> 246 ms (zero_or_value), le `compress()` du bloc
struct / mask / conn 118 -> 54 et 135 -> 56 ms, sa mise à jour de mask 211 -> 192 et 214 -> 194 ms ;
la boucle de tous les tableaux 2,19x -> 1,93x et 2,14x -> 1,82x ; zero et les quinze tableaux
principaux inchangés ; 10 Mo de buffers d'arène libres en plus à la fin dans le bloc struct /
mask / conn (0,013 -> 0,023 Go, 0,014 -> 0,024 Go) ; sommes égales.

Ce qui reste de ces 27 us, démonté sur la T1000 (nsys par noyau, 5 x 2^24, intervalle 10737,
chaque partie coupée tour à tour ; les plus gros noyaux, écritures autour de la fenêtre et
constantes réécrites dans la fenêtre, 26,2 et 26,3 us contre 4,4 et 1,9 us à plat) : le bitmap
`written` 6,5 et 10 us ; les takes d'une arène serrée 2 à 4 us (une arène pleine) ; le compteur
d'attentes, la pause des attentes et les lectures atomiques du descripteur, 1 ou 2 us ensemble ;
une fois les chunks matérialisés (une fenêtre fixe) 9,1 et 7,9 us. Le reste est la chaîne de la
première écriture dans un chunk compressé : réservation, take, publication, chaque atomique
device attendant la précédente, et cinq tableaux l'un après l'autre dans un thread. La fenêtre
du banc se déplace au hasard, chaque phase matérialise des chunks : son pire cas.

Un take charge maintenant les deux masques de l'arène d'un coup, `avail` et `stacked()` (les
shards dont le segment de pile libre peut tenir un buffer, mis par un give back, effacé par un
pop raté ; vide pour une arène qui vient de croître), sur une même ligne, et choisit ses shards
dans ces copies : plus de pop raté avant un bump, plus de lecture du masque après chaque shard
vide. T1000, les mêmes runs deux fois chacun : fenêtre réécrite 19,2 -> 16,5 us et
26,4 -> 24,0 us par noyau (-10 à -14 %), écritures autour de la fenêtre -2 à -3 % ;
kokkos_steps_bench, K noyaux à la main, écritures 57,9 -> 51,4 ms (K = 64) et 70,1 -> 61,7 ms
(K = 256).

Après lui, le bitmap pèse moins : supprimé tout à fait, 1 à 3 us par noyau. Les écritures de
`Writer::assign` dans un chunk dont la constante est faite d'octets nuls ne posent plus de bit :
les buffers libres de l'arène sont gardés à zéro (`zero_filled_v` : entiers, float, double ; ni
pattern, ni Bit), par un memset quand une arène est ajoutée et par chaque restitution
(`compress()` efface un buffer qui se replie sur une constante non nulle, et la queue du dernier
chunk ; `release_all`, `reclaim_lost` et les buffers perdus de la phase hôte effacent les leurs).
Un buffer publié sur un tel chunk (`zeroed_tag`) lit donc la constante partout où rien n'a été
écrit, et son settle ne remplit rien. Un chunk qui a fait un ajout dans la phase garde le bit (le
replay doit voir une écriture postérieure à un ajout) ; son mot `appended` est lu avec le
descripteur, un seul aller-retour pour les deux : lu après, le test coûtait ce que coûte le bit.
Dans kokkos_shrink_bench, la moitié de ces écritures prend le nouveau chemin en zero_any, toutes en
zero. T1000, contre le take ci-dessus, deux runs chacun : fenêtre réécrite -6 à -13 % par noyau
(zero_any 3,45 -> 3,23 ms en tout, zero 2,10 -> 1,90 ms), écritures autour de la fenêtre -2 à -5 %
par noyau, `compress()` +1 % (zero_any) et +6 % (zero). Le cas d'une attente abandonnée (un ajout,
puis la publication à zéro de la réservation, puis une écriture directe du même élément par le même
thread) n'a pas de test : il demande claim_spin_max sondages.

GH200 et MI300A, les dix-neuf tableaux à 2^27 (2000 itérations, fenêtres jusqu'à 13421, `all`),
6c5fc9b37, le take (d278503fb) et les buffers à zéro (f3cacd996) compilés avec les mêmes options,
lancés tour à tour deux fois chacun ; sommes égales partout, mémoire inchangée :

| zero_any / zero_or_value / zero | GH200 | MI300A |
|---|---|---|
| écritures autour de la fenêtre, take | +2,0 / +2,9 / +2,4 % | -2,5 / -2,0 / -2,1 % |
| les mêmes, buffers à zéro en plus | -8,6 / -9,3 / -11,2 % | -11,0 / -12,9 / -18,5 % |
| fenêtre réécrite, take | +0,8 / +1,0 / +2,1 % | -2,2 / -3,0 / -2,4 % |
| la même, buffers à zéro en plus | -7,2 / -8,3 / -14,3 % | -9,2 / -10,9 / -17,9 % |
| `compress()` des tableaux principaux, buffers à zéro | -0,8 / -0,8 / **+25 %** | +1,2 / +0,7 / +1,3 % |
| boucle, tous les tableaux : les deux contre 6c5fc9b37 | -1,7 / -1,4 / -0,9 % | -3,9 / -3,5 / -3,9 % |

Le take seul perd 1 à 3 % sur le GH200, dont les atomiques sont bon marché : ses deux masques,
huit lectures, y coûtent plus que le pop raté qu'ils évitent. Les buffers à zéro paient sur les
deux, surtout sur le MI300A, dont les atomiques device traversent les XCD. Le `compress()` du
GH200 en zero (134 -> 168 ms sur la boucle) est du travail déplacé, pas ajouté (nsys, zero, 2^27,
400 itérations, noyaux de la boucle) : `settle_listed` 22,6 -> 11,4 ms, `compress_chunks`
23,7 -> 30,2 ms, tous les noyaux 185,0 -> 181,2 ms. Le settle n'écrit plus la constante dans les
éléments que personne n'a écrits, et la passe qui les lit après lui les trouve en mémoire, plus
dans le L2 que le settle venait de remplir (la raison probable, non mesurée par compteurs). Les
memsets des arènes n'y sont pour rien : trois dans la boucle, 7 us.

Les buffers libres des arènes à la fin ne sont pas des arènes entières : les anciennes sont
pleines, les buffers libres sont la queue jamais utilisée de la plus récente, le pas de
croissance (T1000, par arène, utilisés sur ses buffers : `320/320 4734/4734 101/1263` pour un
tableau de la variante zero). `release_free` rend les arènes sans buffer utilisé après une
compression (aucune dans ce banc) ; le pas de croissance passe d'un quart à un huitième de
l'arène (`max_arenas` 32 -> 64), et la marge des spans ratés et des besoins du replay de même.
T1000, 5 x 2^24 : buffers libres à la fin 0,009 -> 0,006 Go (zero_any) et 0,055 -> 0,021 Go
(zero), les temps inchangés. Mapper les pages physiques à la demande (mémoire virtuelle)
ramènerait le coût de la queue à rien : pas fait.

MI300A, 5 x 2^30, 2000 itérations (d48588038) : buffers libres à la fin 0,465 -> 0,318 Go
(zero_any) et 3,087 -> 1,233 Go (zero), les chunks tenus inchangés (1,514 et 19,166 Go, 3,5 % et
44,6 % du plat), donc l'empreinte device à la fin 1,98 -> 1,83 Go et 22,25 -> 20,40 Go. Sommes
égales, 7 tests sur 7. La boucle passe de 1,64x à 1,73x (zero_any) et de 1,45x à 1,47x (zero) :
écritures autour de la fenêtre 258 -> 257 ms et 193 -> 195 ms, RMW 220 -> 213 ms et
204 -> 203 ms, mais fenêtre réécrite 380 -> 494 ms (19,8x) et 135 -> 147 ms (5,9x). La part de
la croissance plus fréquente et celle du nœud d'un jour à l'autre ne sont pas séparées :
7381cc5ba et d48588038 sont à passer dans le même créneau. Passés ainsi (section 13) : c'était
la croissance, et la réserve de l'arène (a890cb3ea) la rattrape et au-delà.

GH200, le même run (d48588038, nvcc 13.3, 8 tests sur 8, sommes égales), face au MI300A :

| | GH200 zero_any | MI300A zero_any | GH200 zero | MI300A zero |
|---|---|---|---|---|
| boucle | 1,68x | 1,73x | 1,47x | 1,47x |
| écritures autour de la fenêtre | 148 ms (6,1x) | 257 ms (9,1x) | 106 ms (4,4x) | 195 ms (6,9x) |
| fenêtre réécrite | 223 ms (11,2x) | 494 ms (19,8x) | 79 ms (4,0x) | 147 ms (5,9x) |
| 20 passes de lecture | 0,98x | 1,01x | 0,98x | 1,01x |
| 2 passes RMW | 1,56x | 1,79x | 1,54x | 1,71x |
| `compress()`, 200 passes | 176 ms | 197 ms | 204 ms | 249 ms |
| allocation + remplissage | 0,66x | 0,05x | 1,07x | 0,52x |

La mémoire est la même à l'octet près (1,514 + 0,318 Go et 19,166 + 1,233 Go) : elle dépend des
écritures du banc, pas du device. Le GH200 compte deux fois plus d'attentes de claim (8,0 M et
4,2 M contre 3,7 M et 2,0 M) et écrit pourtant plus vite. Le rapport de la boucle est le même
sur les deux devices ; `compress()` fait 13 % (zero_any) et 18 % (zero) de la boucle du GH200,
environ 0,9 ms par passe, le coût suivant après les écritures.

Le CPU contre le GPU sur le même travail : `examples/host_twin_bench` est `kokkos_shrink_bench`
écrit en boucles OpenMP sur les tableaux hôte (`host_twin_bench_<variante>_1024` : mêmes
bandes, fenêtres et graine, noyaux, phases et lignes de rapport, face à cinq tableaux plats de
doubles), avec des réductions déterministes, si bien que les sommes plates et shrink d'un run
sont les mêmes bits. Son `loop: total` divisé par celui du GPU donne le gain du portage sur ce
travail ; les sommes ne s'accordent avec celles du GPU qu'à l'arrondi près (une autre libm).
Construit avec `-DCHUNK_OPENMP=ON`.

Grace (72 cœurs, `OMP_PROC_BIND=close OMP_PLACES=cores`) contre le H100 du GH200, zero_or_value,
5 x 2^30, 2000 itérations, interval 107374, `compress()` toutes les 10 (4e7bdf811 et 7acfea509) ;
les sommes sont les mêmes des deux côtés aux chiffres affichés, celles du CPU égales à son run
plat :

| phase | Grace | GH200 | gain GPU |
|---|---|---|---|
| **boucle totale** | **3894 ms** | **1248 ms** | **3,1x** |
| écritures autour de la fenêtre | 129 ms | 142 ms | 0,9x |
| fenêtre réécrite | 369 ms | 143 ms | 2,6x |
| 20 passes de lecture | 2226 ms | 653 ms | 3,4x |
| 2 passes RMW | 267 ms | 118 ms | 2,3x |
| `compress()`, 200 passes | 902 ms | 191 ms | 4,7x |
| init : allocation + remplissage | 2042 ms | 301 ms | 6,8x |
| boucle / plat | 2,08x | 1,58x | |
| mémoire à la fin | 4,888 Go | 4,972 Go (+ 0,460 libres) | |

Les runs plats (d'après leurs rapports) : boucle d'environ 1872 ms sur Grace contre 790 ms sur
le GPU (2,4x) : écritures autour de la fenêtre 2,1x, fenêtre réécrite 4,9x, lectures 2,3x, RMW
2,3x. Le portage gagne plus que le matériel (3,1x contre 2,4x) parce qu'il coûte moins par
rapport au plat : les lectures sont celles du plat sur le GPU (0,98x) et 1,44x sur le CPU, et le
`compress()` du CPU fait 23 % de sa boucle. Les fenêtres sont petites (107374 éléments au plus,
0,01 % d'un tableau) : le GPU est limité par les lancements de noyaux, pas par la bande
passante, d'où les écritures autour de la fenêtre (768 éléments) plus rapides sur Grace ; un
interval plus grand devrait rapprocher le gain du rapport des bandes passantes. Le remplissage
plat de Grace (environ 298 ms) est plus rapide que celui du GPU (environ 336 ms, 128 Go/s) : la
table `band[6][5]` de `fill_value`, indexée à l'exécution, y est sans doute en mémoire locale
(non vérifié).

Grandes fenêtres, interval 10^7, 200 itérations (les append-buffers tiennent deux fenêtres
depuis 4fed30231 : avec 2^20 entrées le run GPU perdait 911360 écritures qui leur étaient
confiées). Le GH200 avant (4fed30231) et après (a890cb3ea) la réserve de l'arène :

| phase | Grace | GH200 avant | GH200 après | gain GPU (après) |
|---|---|---|---|---|
| **boucle totale** | **17685 ms** | **8063 ms** | **708 ms** | **25x** |
| écritures autour de la fenêtre | 13 ms | 16 ms | 20 ms | 0,65x |
| **fenêtre réécrite** | **1762 ms** | **7468 ms** | **111 ms** | **16x** |
| 20 passes de lecture | 13945 ms | 477 ms | 474 ms | 29x |
| 2 passes RMW | 1732 ms | 74 ms | 72 ms | 24x |
| resets | 63 ms | 4,3 ms | 6,5 ms | 9,7x |
| `compress()`, 20 passes | 171 ms | 24 ms | 24 ms | 7,3x |
| init : allocation + remplissage | 2055 ms | 306 ms | 308 ms | 6,7x |
| boucle / plat | 1,59x | 15,1x | 1,33x | |
| mémoire à la fin | 11,262 Go | 11,346 Go (+ 1,106 libres) | 11,346 Go (+ 2,080 libres) | |

Plat contre plat, la boucle fait 21x (environ 11120 contre 534 ms ; lectures 20x, RMW 20x,
réécriture 56x) : le GPU est maintenant limité par la bande passante, et shrink-array y suit le
plat (lectures 1,02x, RMW 1,51x). Avant, la réécriture faisait 591x le plat, 93 % de la boucle
du GPU. Rendre l'ajout et la recherche dans l'append-buffer par chunk (7377e494d,
gpu_assign_fr.md 3.4) n'a rien changé (545x) : les 1,2 x 10^8 ajouts ne venaient pas des 6453
attentes abandonnées mais de l'arène trouvée vide. Elle ne grandissait qu'après une telle phase,
de ce dont cette phase avait eu besoin, et les fenêtres s'accumulent entre deux `compress()` :
la fenêtre suivante la retrouvait vide. Chaque écriture restante sur un chunk sans buffer
réservait alors, parcourait tous les shards, relâchait et ajoutait, et finish() triait les
ajouts sur l'hôte (nsys, 20 itérations : 141 ms dans les noyaux de réécriture, quelques
lancements jusqu'à 56 ms contre une médiane de 0,33 ms, le reste sur l'hôte). finish() garde
maintenant des buffers libres pour la plus grosse phase vue et un quart de plus, plafonnés aux
chunks sans buffer (d238a4ae1, a890cb3ea), et compress() les garde par `release_free(keep)` :
plus aucun ajout, la réécriture à 8,8x le plat, la boucle à 1,33x le plat et 25x celle de
Grace, pour 1 Go de buffers libres en plus (la mémoire tenue ne change pas). Les petites
fenêtres ne bougent pas (boucle 1254 ms, aucun ajout non plus).

MI300A, l'A/B dans un seul job (5 x 2^30, 2000 itérations, interval 107374) :

| | 7381cc5ba | d48588038 | a890cb3ea |
|---|---|---|---|
| zero_any, fenêtre réécrite | 409 ms (16,4x) | 506 ms (20,1x) | **237 ms (9,5x)** |
| zero_any, boucle | 2272 ms (1,60x) | 2399 ms (1,68x) | 2173 ms (1,59x) |
| zero_any, buffers libres à la fin | 0,465 Go | 0,318 Go | 0,318 Go |
| zero, fenêtre réécrite | 136 ms | 148 ms | 148 ms |
| zero, boucle | 2002 ms (1,41x) | 2029 ms (1,42x) | 2009 ms (1,47x) |

La croissance d'1/8 au lieu d'1/4 (d48588038) coûtait 24 % à la réécriture de zero_any : l'arène
trouvée vide plus souvent, comme sur les grandes fenêtres du GH200. La réserve la ramène à 42 %
sous celle de 7381cc5ba, avec l'arène plus petite de d48588038 ; zero bouge dans le bruit. Aucun
ajout, aucune attente abandonnée, sommes égales.

MI300A, zero_or_value à a890cb3ea (7 tests sur 7, sommes égales, aucun ajout), face au GH200 :

| | MI300A, interval 10^7 | GH200 | MI300A, interval 107374 | GH200 |
|---|---|---|---|---|
| boucle totale | 1540 ms (1,55x) | 708 ms (1,33x) | 2153 ms (1,57x) | 1254 ms (1,58x) |
| fenêtre réécrite | 522 ms (43,9x) | 111 ms (8,8x) | 225 ms (9,0x) | 106 ms (4,9x) |
| 20 passes de lecture | 820 ms (0,93x) | 474 ms (1,02x) | 1205 ms (1,01x) | 663 ms (0,99x) |
| 2 passes RMW | 108 ms (1,14x) | 72 ms (1,48x) | 216 ms (1,81x) | 120 ms (1,57x) |
| `compress()` dans la boucle | 36 ms | 24 ms | 214 ms | 192 ms |
| mémoire à la fin | 11,346 Go (+ 2,080 libres) | la même | 4,972 Go (+ 0,460 libres) | la même |

La réécriture des grandes fenêtres est l'écart du MI300A : 43,9x le plat contre 8,8x, avec
2,3 x 10^7 attentes de claim (GH200 : 4,9 x 10^7). Ce ne sont pas surtout les claims (rocprofv3,
le même run : réécriture 540 ms) : 42 croissances des arènes, un `hipMalloc` d'environ 5 à 8 ms
chacune, 325 ms -- les 9,4 Go dont les arènes grandissent dans la boucle, mappés à environ
29 Go/s, comme les 43 Go des vues plates le sont à leur allocation (1,9 s, 0,08x côté
shrink-array). Les noyaux de réécriture font 181 ms (14x la réécriture plate : les claims et
les atomiques à l'échelle du device), le reste environ 35 ms. Les pages sont payées dans la
boucle au lieu de l'être d'avance : une première arène dimensionnée pour le run (sixième
argument du bench) devrait les ramener à l'allocation (à passer).

Passé (3cebffdf9, le même nœud, zero_or_value, intervalle 10^7, 200 itérations), la première
arène à 1/N des chunks :

| | MI300A 1/64 | 1/8 | 1/4 | 1/2 | GH200 1/64 | 1/2 |
|---|---|---|---|---|---|---|
| init : allocation | 153 ms | 360 ms | 601 ms | 1072 ms | 8 ms | 40 ms |
| fenêtre réécrite | 524 ms (43,5x) | 481 ms | 332 ms | 197 ms (16,3x) | 120 ms (9,2x) | 75 ms (5,8x) |
| boucle totale | 1529 ms | 1470 ms | 1320 ms | 1201 ms | 734 ms | 675 ms |
| allocation + remplissage + boucle | 1880 ms | 1845 ms | 1935 ms | 2287 ms | 1057 ms | 999 ms |

L'écart de réécriture du MI300A tient à deux choses. Son `hipMalloc` mappe les pages (environ
29 Go/s ; le GH200 alloue la moitié des chunks en 40 ms) : une première arène plus grande
déplace ce coût de la boucle vers l'allocation, init et boucle ensemble restent à peu près les
mêmes jusqu'à 1/4 (et les vues plates paient le leur à leur allocation, hors de la boucle).
`HSA_XNACK=1` n'y change rien (les arènes sont des `hipMalloc`). Et, sans croissance (1/2), les
noyaux de réécriture : 197 ms (16,3x) contre 75 ms (5,8x) sur le GH200, la réécriture plate la
même sur les deux. rocprofv3 (20 itérations, 1/2) : `rewrite<ShrinkStore>` 634 us par appel
contre 50 us en plat (12,7x), `reset` 538 contre 58 us, les lectures et les lectures-écritures
à la vitesse du plat : chaque écriture dans un chunk frais mettait son bit dans le bitmap
`written` du chunk par une atomique à l'échelle du device, 10^7 par fenêtre, à travers les XCD.
En HIP, les lanes d'une wavefront qui mettent des bits d'un même mot les mettent maintenant en
une atomique (`Writer::mark_written`, 4410eeeeb ; CUDA inchangé, voir gpu_assign_fr.md 3.3) : la
réécriture passe de 524 à 469 ms à 1/64 et de 197 à 133 ms (11,0x) à 1/2, la boucle de 1529 à
1465 ms et de 1201 à 1114 ms (1,13x), validations vertes, aucune attente abandonnée. Reste : le
mappage des pages de la croissance, et les noyaux au double du rapport du GH200.

Noyau par noyau (20 itérations, 1/2 ; rocprofv3 sur le MI300A, Nsight Systems sur le GH200), un
appel en us, shrink / plat : `rewrite` 454 / 49 (9,2x) sur le MI300A contre 259 / 51 (5,1x) sur
le GH200, `reset` 438 / 58 contre 256 / 79, `rmw` 212 / 212 contre 148 / 103, `reads` 184 / 189
contre 102 / 98 : le noyau de réécriture du MI300A à 1,75x celui du GH200 (2,5x avant le fetch_or
par wavefront). Un load simple du descripteur sur le chemin rapide de HIP au lieu de celui à
l'échelle de l'agent (07622485e, annulé) : 469 -> 465 ms et 133 -> 129 ms, le noyau 454 -> 490 us,
dans le bruit. Le coût de la croissance est le mappage des pages des arènes, déplacé plutôt que
perdu ; `DeviceArray(n)` part maintenant d'un tampon par chunk (e926f8f4b), seul un tableau à qui
l'on donne une première arène plus petite le paie dans ses phases. Ce qui reste dans le noyau de
réécriture demande les compteurs matériels.

`compress()` dans la boucle (petites fenêtres : 5 x 2^30, 2000 itérations, intervalle 107374, une
passe toutes les 10, zero_or_value ; sommes de contrôle égales à celles du plat, mémoire
inchangée). Chaque passe commençait par `settle()`, un parcours de tous les descripteurs à la
recherche d'un tampon frais qu'un noyau sans `finish()` aurait laissé (aucun après un `finish()` :
70 us par tableau sur le GH200, autant que la passe) ; elle règle maintenant les entrées de la
liste des tampons frais que les compteurs annoncent (0f1012603). Et les cinq tableaux étaient
compressés l'un après l'autre, deux synchronisations et des copies bloquantes chacun :
`compress_all(a...)` (`kokkos::compress(a...)`) recueille leurs compteurs, lance toutes les passes
et recueille leurs replis avec deux attentes en tout (5fde6ac7f). 200 passes :

| | fbeae2a98 | 0f1012603 | 5fde6ac7f |
|---|---|---|---|
| GH200 `compress()` | 213 ms | 153 ms | 130 ms |
| GH200 boucle | 1462 ms (1,55x) | 1340 ms (1,49x) | 1310 ms (1,46x) |
| MI300A `compress()` | 215 ms | 151 ms | 123 ms |
| MI300A boucle | 2117 ms (1,55x) | 2053 ms (1,50x) | 2018 ms (1,47x) |

Ce qui reste dans une passe (environ 0,6 ms pour les cinq tableaux) : `compress_chunks`, qui
regarde toujours chaque chunk, matérialisé ou non, écrit depuis la dernière passe ou non (le bit
« touché » de 7.1 le restreindrait), et `release_free` quand des chunks se replient.

Le bit « touché » de 7.1, mesuré (5b7026175, annulé) : un octet par chunk écrit par chaque
écrivain, la passe qui saute les chunks non touchés, les octets remis à zéro par un memset après
elle. 200 passes, compress() 130 -> 118 ms sur le GH200 mais 122 -> 147 ms sur le MI300A (grandes
fenêtres : 16,3 -> 15,6 et 25,6 -> 28,7 ms), la boucle inchangée. La passe lisait toujours chaque
descripteur (un chunk touché attend alors un load, pas deux à la suite), elle n'économisait donc
que les débuts de tampon des chunks matérialisés non touchés (environ un dixième des chunks), et
le memset du MI300A coûtait environ 25 us par tableau ; l'écriture de l'octet à chaque écriture
coûtait 5 à 8 % aux écritures dispersées à S = 256 (RTX A1000). Tranché : pas de bit « touché ».

**Le MI250 (décembre 2026, à 768a391dd).** gfx90a, un GPU séparé du CPU : un MI250 apparaît
comme deux GCD de 64 Go de HBM2e, le bench en utilise un. Build : celui du MI300A, avec
`-DCMAKE_HIP_ARCHITECTURES=gfx90a -DCHUNK_KOKKOS_ARCH=AMD_GFX90A` et, configuré depuis le nœud de
login en RHEL 8, `-DCMAKE_PREFIX_PATH=/ccc/products2/rocm-10.2.0/Rhel_9__x86_64/system/default` (ce
nœud ne voit pas `/ccc/products/rocm-10.2.0`, où le build du MI300A avait trouvé `hip`) ;
compilé et lancé sur la partition `mi250`, `HSA_XNACK=1`. Les 17 tests `device_|kokkos_`
passent, les sommes de contrôle sont égales à celles du plat dans tous les runs ci-dessous.
2^30 éléments ne tiennent pas dans un GCD (les vues plates seules demandent plus de 64 Go) :
2^29 au plus.

zero_or_value, 2^26, 200 itérations, intervalle 6710, la première arène à 1/64 et à 1/2 des
chunks (runs sous rocprofv3) :

| | 1/64 | 1/2 |
|---|---|---|
| init : allocation | 8,5 ms | 11,0 ms |
| écritures autour de la fenêtre | 84,8 ms (6,7x) | 83,7 ms (6,2x) |
| fenêtre réécrite | 54,8 ms (7,1x) | 49,4 ms (6,2x) |
| 20 passes de lecture | 240 ms (0,76x) | 242 ms (0,79x) |
| 2 passes de lecture-modification-écriture | 77,3 ms (2,42x) | 76,2 ms (2,39x) |
| `compress()` dans la boucle | 24,8 ms | 13,9 ms |
| boucle, les quinze tableaux | 485 ms (1,31x) | 467 ms (1,29x) |
| renumérotation de conn | 76 ms (5,2x), 32768 ajouts | 44 ms (3,0x), aucun ajout |
| boucle, tous les tableaux | 662 ms (1,56x) | 606 ms (1,46x) |
| mémoire à la fin, tous les tableaux | 8,8 % du plat | la même |

Le coût de croissance des arènes du MI300A n'est pas là : `hipMalloc` n'est pas dans les neuf
appels HIP les plus coûteux de rocprofv3, une première arène 32 fois plus grande coûte 2,5 ms de
plus, et la réécriture est au rapport du GH200 (7,1x à 1/64). Ce coût est le mappage des pages
de la mémoire que le MI300A partage avec le CPU, pas celui de ROCm. La petite arène coûte les
ajouts de conn et environ 840 `hipMemcpy` synchrones de plus (85,6 contre 26,8 ms). Les lectures
sont limitées par le lancement : 63 us par réduction dans le bench pour un noyau de 26,6 us (plat
18,2 us), le reste est le lancement et la copie du résultat (`hipMemcpyAsync`, 49 us par appel) ;
environ 16500 petites copies (`__amd_rocclr_copyBuffer`, 5,4 us chacune, plat et compressé de
même) prennent 90 ms de GPU.

Noyau par noyau (rocprofv3, un appel en us, compressé / plat) : `rmw` 80,9 / 20,9 (3,9x) à
l'intervalle 6710 et 187 / 65,2 (2,9x) à l'intervalle 10^6, `rewrite` 310 / 55,3 (5,6x) à 10^6,
`around` 169 et 111 quel que soit l'intervalle, `reads` 26,6 / 18,2. Le `rmw` compressé ajoute
environ 2,3 fois le coût du plat par élément plus environ 35 us par lancement. Kokkos HIP
compile un noyau sans `LaunchBounds` pour des blocs jusqu'à 1024 threads
(`HIPTraits::MaxThreadsPerBlock`), ce qui le plafonne à 128 VGPR sur gfx90a ;
`-Rpass-analysis=kernel-resource-usage`, S = 1024 : `rmw` déborde de 38 VGPR en zero_or_value
(160 octets de scratch par lane ; zero_any 34, zero 26 ; plat 4, 20 octets), `around` de 26
(108 octets), occupation 4 vagues par SIMD. `Kokkos::LaunchBounds<256, 1>` sur toutes les
politiques du bench (essayé, pas gardé) : `rmw` 187 -> 205 us, `rewrite` 310 -> 457 us, `around`
167 -> 158 us, `rmw` plat 65 -> 62 us. Ce ne sont pas les débordements que `rmw` paie, c'est le
chemin d'écriture par élément.

Le même run sur le MI300A (2^26, 200 itérations, intervalle 10^6, 1/2, le même commit ; sommes
de contrôle égales), un appel en us :

| | MI300A, compressé / plat | MI250, compressé / plat | MI250 / MI300A, compressé |
|---|---|---|---|
| `rmw` | 95,3 / 47,6 (2,0x) | 187 / 65,2 (2,9x) | 2,0x |
| `rewrite` | 166 | 310 | 1,9x |
| `around` | 61 et 45 | 167 et 113 | 2,5 à 2,7x |
| `reads` | 52,1 / 49,4 (1,05x) | | |

En plat, le MI250 est à 1,37x le MI300A (`rmw` 65 contre 48 us : bande passante et FP64) ; le
chemin d'écriture compressé, à 1,9 à 2,7x, dans toutes les phases qui écrivent : une partie de
l'écart est propre au MI250 (`rmw` 2,9x le plat contre 2,0x). Le `rmw` du MI300A n'est pas non
plus à la vitesse du plat à cet intervalle (le 1x plus haut était à l'intervalle 10^7, 20
itérations). Le MI300A déborde presque autant (`-Rpass-analysis`, gfx942, S = 1024, VGPR
débordés / octets de scratch par lane, MI300A contre MI250) : `rmw` 34 / 144 contre 38 / 160 en
zero_or_value, 22 / 96 contre 34 / 128 en zero_any, 20 / 96 contre 26 / 112 en zero, plat
4 / 20 sur les deux ; `around` 22 / 92 contre 26 / 108 ; 128 VGPR et 4 vagues par SIMD sur les
deux. Même code, donc : l'écart vient très probablement de la hiérarchie mémoire (les accès
dispersés, les atomiques et le scratch du chemin d'écriture, que l'Infinity Cache de 256 Mo du
MI300A absorbe et que le MI250 envoie en HBM ; pas mesuré avec les compteurs matériels).

Suite : les noyaux de réécriture du MI300A sur les grandes fenêtres ; les noyaux d'écriture eux-mêmes (27 us
contre 3,4) ; `compress()` dans la boucle ; puis Arcane.

## 14. Risques et questions ouvertes

- **La lecture à plus de 1,5×** : si la latence de l'indirection n'est pas masquée sur un
  kernel déjà limité par la bande passante, le format n'a pas d'avenir GPU en l'état ; c'est
  pour cela que l'étape 0 mesure la lecture en premier.
- **Kernels à indices arbitraires** (gather/scatter irréguliers) : un warp touche alors
  plusieurs chunks, l'agrégation par warp se dégrade en plusieurs allocations, et les
  accès ne sont plus coalescés -- mais ils ne le seraient pas non plus sur un tableau plat.
  À mesurer séparément.
- **Les CAS perdus** : pas rares, finalement : S/32 warps par chunk sur une boucle régulière
  (6.2). La réservation les supprime. Il reste son attente (aucune abandonnée sur le MI300A).
- **Acquire et release à l'échelle du device sur AMD** (13, MI300A) : chacun invalide ou
  réécrit le L2, ce qui y rend chaque matérialisation 15x à 600x une écriture plate. L'étape 1
  doit les retirer du chemin d'écriture, pas les régler.
- **nvcc** sur le code template de la bibliothèque : temps de compilation et bugs de
  front-end sur les concepts ; clang-CUDA est la sortie de secours.
- **Le registre de motifs** de `pattern` entretenu par l'hôte : détection coûteuse si le
  nombre de motifs candidats est grand ; à borner comme en CPU (un motif par forme).
- **Quels utilisateurs** : codes Kokkos, Arcane, CUDA/HIP natifs ? La réponse
  décide si la façade Kokkos est l'étape 3 ou l'étape 1, et si la couche accélérateur
  d'Arcane doit être une seconde façade.
- **Les machines de mesure** : un GH200 et un MI300A sont disponibles sur le calculateur pour
  les chiffres absolus ; la RTX A1000 du portable a donné les rapports de l'étape 0.
