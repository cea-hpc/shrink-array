# Portage GPU : premier document de conception

> English version: [gpu_design.md](gpu_design.md).

> État : écrit en octobre 2026 avant tout prototype ; révisé en novembre 2026 après le
> prototype de l'étape 0 ([gpu/proto](../gpu/proto/README.md) : RTX A1000 du portable, puis
> GH200). Ce document fixe ce qu'un backend GPU de shrink-array devrait être, ce qu'il reprend
> de la version CPU et ce qu'il abandonne, et le plan pour trancher par la mesure. La section 13
> donne les étapes et où elles en sont ; les mesures, étape par étape avec leurs commits, sont
> dans [gpu_journal.md](gpu_journal.md) (en anglais). Les décisions marquées **(tranché par le
> prototype)** étaient ouvertes dans la première version.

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
  la bibliothèque. Un protocole d'atomiques relaxed, tous à la portée device, peut l'être :
  `formal/device_claim.c` modélise ainsi la phase d'écriture (section 10).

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
mesuré côté CPU (`examples/access_cost`). **À mesurer en premier** ([gpu_journal.md](gpu_journal.md)) : c'est le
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

> **Tel que construit :** 6.1 et 6.2 décrivent le premier protocole du prototype. L'écriture de
> la bibliothèque n'a plus ni acquire ni release (section 10) : un tampon est publié vide et
> marqué frais, chaque écrivain marque ce qu'il écrit, et la constante va là où rien n'a été
> écrit, après le kernel (gpu_assign_fr.md ; gpu_journal.md, « Relaxed publication on the
> MI300A »).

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
L'erreur arrive une fois la phase terminée : les entrées que le tampon a gardées sont rejouées
et les tampons réglés, le tableau reste utilisable et seules manquent les écritures au-delà du
tampon.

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
`const_slots` et `array_second_value`, `CHUNK_SECOND_VALUE_INDEXED`. Le coût par chunk
redevient uniforme : le descripteur.

`Array(n, CompressOnly{v1, v2, ...})`, comme le `zero_any::Array` de l'hôte : un chunk ne se
replie que sur `T{}` et les valeurs de la liste, que `folds_to()` (`chunk_desc.h`) lit par un
`FoldOnly` -- une copie device de la liste, parcourue une fois par chunk uniforme, jamais par
élément -- sur les quatre chemins qui replient : la passe (`compress_chunks`), l'écriture d'un
chunk entier (`Writer::fold_whole`), l'analyse du re-chunk (`advise_chunks`) et
`assign(state)` (sur l'hôte, une constante hors liste reçoit un buffer). `set_compress_only()`
entre deux phases, gardé par `resize()`, `assign()` et un re-chunk ; `image()` ne le porte pas,
pas plus qu'`export_array()`. Validé par `device_compress_only_validation`.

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
variantes compilent au même SASS qu'avant. Mesures dans [gpu_journal.md](gpu_journal.md).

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
appliqué (0f16fc94a). L'état est celui de l'objet tableau, pas de son adresse : un tableau construit
là où un autre a été détruit repart de zéro (`instance_serial()`), et `forget()` efface l'état d'un
tableau. Non repris de l'hôte : son modèle de coût (il compte des threads CPU), le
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
profils précédents, [gpu_journal.md](gpu_journal.md)) ; advisor et rechunks 19,6 ms contre 9,0 en dry run, la boucle de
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

- **Des atomiques relaxed seulement, à la portée device.** Tous les atomiques du code device
  passent par `chunk/device/atomics.h` : `fetch_add` (bump, append-buffer, compteurs ; 32 et
  64 bits), `fetch_max` (la fin de la partie utilisée d'une arène), `fetch_and` / `fetch_or`
  (les bitmaps de l'arène, la bitmap `written` d'un tampon), `cas_ptr` / `cas` (la réservation
  et la publication sur `d.buf`), `exchange_ptr`, et les lectures `load_ptr` / `load`. En CUDA
  ce sont `atomicAdd` et les autres, relaxed, et `ld.relaxed.gpu` ; en HIP `__hip_atomic_*`
  avec `__ATOMIC_RELAXED` et `__HIP_MEMORY_SCOPE_AGENT`.
- **Ni acquire, ni release, ni fence dans un kernel.** Sur le MI300A, un acquire à la portée
  de l'agent invalide le L2 d'un XCD et un release le réécrit : avec eux, une matérialisation
  coûtait 15× à 600× une écriture plate ; sans eux, autant qu'avant sur le GH200
  (gpu_journal.md, « Relaxed publication on the MI300A »). Le relaxed suffit parce qu'aucun
  thread ne lit ce qu'un autre écrit dans le même kernel : un tampon est publié vide, marqué
  frais ; chaque écrivain écrit ses propres éléments et pose leurs bits dans la bitmap
  `written` du tampon ; après le kernel, la constante va là où aucun bit n'est posé
  (`settle_fresh`, gpu_assign_fr.md). Les phases sont ordonnées par l'hôte : frontières de
  kernel et attentes (`cudaDeviceSynchronize`, `hipDeviceSynchronize`).
- **Une seule attente, bornée.** `Writer::assign` réserve un chunk compressé par un CAS d'une
  marque « occupé » dans `d.buf` ; une lane qui trouve la marque la relit avec une pause
  (`__nanosleep`, `__builtin_amdgcn_s_sleep`), jusqu'à `claim_spin_max` (2^16) relectures, puis
  abandonne et envoie son écriture dans l'append-buffer, que `finish()` rejoue (compteur
  `claim_spin`). Ce que couvre la borne : deux `assign()` sur des chemins divergents d'un même
  wavefront AMD, qui n'a pas d'ordonnancement indépendant des threads (6.2). Cela coûte un
  rejeu, jamais un interblocage. Rien d'autre dans un kernel n'attend un autre thread.
- **Les façades n'ajoutent qu'un ordre côté hôte.** `kokkos::Array` et `arcane::Array` lancent
  les mêmes kernels que le `device::Array` natif : `Kokkos::fence()` avant les kernels de la
  bibliothèque d'un côté, la barrière de la file avant et une synchronisation device après de
  l'autre (12.3). Les atomiques de Kokkos ne servent pas.
- **Le côté hôte.** En mode hybride (`Memory::shared`, section 11), l'écrivain hôte et
  `DeviceArena::take_host` s'ordonnent par `std::atomic_ref` (acquire, acq_rel) : des threads
  hôtes, entre les kernels.
- Pas de `std::atomic`, pas de `thread_local`, pas d'exception, pas d'allocation dans le code
  device. Le code device est en-tête seulement (`CHUNK_HD`, c'est-à-dire
  `__host__ __device__`), C++20, sans module.
- La phase d'écriture est modélisée pour GenMC (`formal/device_claim.c`, section 11 de
  formal_models_fr.md) : la réservation de `Writer::assign`, sa publication relaxed, un
  `Writer::write` d'une partie du même chunk, les attentes abandonnées, l'arène épuisée,
  l'append-buffer plein, puis `finish()`. Le protocole n'est plus « un rôle par kernel plus
  un CAS de publication » : les replis ont poussé autour de ce CAS, et le modèle les vérifie
  sous le modèle C11, tous les atomiques à la portée device. Ce qu'il ne voit pas -- le
  lockstep SIMT, l'agrégation HIP par wavefront, les portées, le L1 non cohérent -- y est
  listé.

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
- **GPU discrets :** `Memory::shared` y fonctionne, ses pages migrant. Sans accès managé concurrent
  (`concurrent_managed_access()` faux : WSL, Windows), un memset ou une copie device d'un seul bloc
  managé rend toute la mémoire managée inaccessible à l'hôte : une arène qui grandit pendant une
  phase hôte y est mise à zéro et copiée par l'hôte, et aucun kernel d'aucun tableau ne tourne
  pendant une phase hôte. Sur un GPU NVIDIA discret
  cela coûte peu (RTX A1000 : une passe hybride à 0,41x celle des copies). Sur un GPU AMD discret
  (MI250) cela ne passe pas à l'échelle : le driver sert les fautes des threads hôte une par une,
  et 1 Gio sous 64 threads hôte n'a pas fini en 10 minutes. Le mode y est `Memory::device`, et
  `device_hybrid_bench` saute le mode partagé sur un tel GPU. Garder les pages en mémoire hôte a
  fait échouer `device_hybrid_validation` (journal, « The MI250's device check »).
- Le cluster Grace actuel (sans GPU) sert aux mesures CPU et au convertisseur ; les mesures
  device demandent un H100 ou GH200 côté NVIDIA, un MI250X ou MI300A côté AMD.

## 12. Couche de portabilité et API

### 12.1 Langages

- **CUDA** : NVIDIA. **HIP** : AMD. **Kokkos** : bibliothèque C++ de portabilité (pas un
  langage), backends CUDA, HIP, SYCL, OpenMP et Serial ; n'expose pas les intrinsèques de warp
  de façon portable.
- **Tel que construit :** le cœur (sections 5 à 7) est écrit une fois en C++ device commun,
  CUDA et HIP derrière quelques en-têtes, comme `fast_allocators` couvre les plateformes CPU :
  `backend.h` (le runtime : allocation, copie, remplissage, attente ; `CHUNK_DEVICE_HIP` sous
  HIP), `atomics.h` (section 10), `warp.h` (lane, lanes actives, ballot, shuffle, regroupement
  par clé ; 32 lanes en CUDA, 64 en HIP). Le prototype (`gpu/proto`) a été écrit en CUDA, puis
  en HIP. Deux **façades** viennent par-dessus, pour les codes qui les utilisent :
  `kokkos_adaptor.h` (`KokkosArray`) et `arcane_adaptor.h` (`ArcaneArray`), qui partagent
  `facade.h` (12.3) ; les codes CUDA/HIP natifs utilisent directement `device::Array`
  (`DeviceArray`).
- Compilateurs : nvcc ≥ 12 (C++20 ; pas C++23, pas de modules) est le compilateur CUDA ;
  clang `-x cuda` est aussi pris en charge (`backend.h`) et compilé par la CI avec clang 18
  (`device.yml`), la sortie de secours si nvcc bloque. HIP : le clang de ROCm (hipcc). La
  branche `cpp26` n'est pas une base GPU ; la cible est le C++20 des applications.
- CMake : la cible `chunk_device` (alias `shrink_array::device`), une cible d'interface qui
  porte le chemin des en-têtes. Les validations device : `CHUNK_DEVICE_CORE_CHECK=ON`, dans le
  langage `CHUNK_DEVICE_LANGUAGE=CUDA|HIP` ; les exemples des façades : `CHUNK_DEVICE_KOKKOS=ON`
  (Kokkos téléchargé, `CHUNK_KOKKOS_ARCH`), `CHUNK_DEVICE_ARCANE=ON` (un Arcane installé).
  Spack : pas encore de variante device.

### 12.2 L'API

Le tableau natif, dans une unité de traduction CUDA ou HIP
(`examples/validation/device_api_validation.cu`) :

```cpp
namespace sa = shrink_array;

sa::zero_any::DeviceArray<double> a(n);   // n éléments à 0.0 ; S = 1024 (DeviceArray<T, S>)

// Une phase d'écriture : la boucle alignée sur les chunks, a(i) = f(i), un bloc par chunk (7.3),
// finish compris.
a.parallel_for_chunks(0, n, f);

// Ou les kernels de l'appelant à travers un Writer, puis finish().
write_kernel<<<blocks, threads>>>(a.writer(), ...);   // w.assign(i, v) : n'importe quel indice
a.finish();                       // l'append-buffer rejoué, les tampons frais réglés

a.compress();                     // entre les phases : les chunks uniformes rendent leur tampon

read_kernel<<<blocks, threads>>>(a.view(), out);       // v(i) : tout kernel, jusqu'au writer() suivant

a.materialised();  a.stats();     // chunks avec tampon ; leur pourcentage
std::vector<double> h = a.to_host();                   // les éléments, décompressés

// Hôte <-> device sans décompresser (même S) : les tampons matérialisés et les constantes.
sa::zero_any::DeviceArray<double> b(sa::export_array(host_array));   // ArrayState
sa::import_array(host_array, b.image().state);
```

`a.view()` est trivialement copiable (descripteurs, décalage, masque) et passé par valeur aux
kernels ; `a.writer()` aussi, repris à chaque phase. Entre `writer()` et `finish()`, aucun
kernel ne lit le tableau : un kernel de lecture lancé avant `finish()` viole l'invariant de la
section 3, le seul piège d'usage, documenté comme la règle des threads l'est côté CPU
(`docs/getting_started_fr.md` §5). La façade Kokkos nomme les phases `write()` /
`end_write()` et `read()` (`examples/kokkos/kokkos_getting_started.cu`) ; `DynArray`
(`DeviceDynArray`) choisit S à l'exécution (`rechunk_to()`).

### 12.3 Ce que les deux façades partagent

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

## 13. Étapes et état actuel

| étape | contenu | critère de passage |
|---|---|---|
| **0. Prototype** (1 à 2 semaines) | hors arbre, HIP ou CUDA, `zero_any` seul, S = 256 et 1024 fixes, trois kernels (lecture ; écriture avec bump + agrégation par warp + CAS ; `compress()` par vote + compaction CUB/hipCUB) ; banc : lecture streaming, réécriture par plages aléatoires comme `shrink_bench`, contre un tableau plat | lecture ≤ 1,5× le tableau plat ; écriture dans un chunk matérialisé ≤ 2× ; `compress()` de 10 Go matérialisés ≤ 10 ms. **Si la lecture dépasse 2×, la conception est à revoir avant d'aller plus loin** |
| 1. Cœur dans l'arbre | `chunk/public/chunk/device/` : descripteur, view, proxy, arène, append-buffer, `compress()`, `intrinsics.h` CUDA + HIP ; `zero_any` et `zero` ; convertisseur hôte ↔ device ; tests de validation contre la version CPU sur les mêmes séquences d'écritures ; CI sur un runner GPU si disponible, sinon compilation seule | les validations passent à l'identique CPU/GPU ; même mémoire finale que la variante CPU à géométrie égale |
| 2. Phases et banc | `parallel_for` aligné et vote avant matérialisation ; `shrink_bench` device (phases du banc contre `DeviceArray`) ; mesures H100 / MI250X ou MI300A ; documentation (ce document et sa version anglaise mis à jour avec les chiffres) | chiffres publiés dans `variantes_fr.md` |
| 3. Façade Kokkos | `kokkos_adaptor.h`, `parallel_for` Kokkos marquant les phases, `memory_fence` à la place de release/acquire | un exemple Kokkos ; mêmes validations |
| 4. `zero_or_value`, `pattern` | 8.2, 8.4 | validations ; gain mesuré de `pattern` sur une connectivité |
| 5. Géométrie dynamique | 9.3 | `rechunk_validation` device |
| 6. Hybride | mémoire cohérente (GH200, MI300A), mode phase de la version CPU | un tableau lu et écrit alternativement par CPU et GPU sans copie |

**Où on en est (décembre 2026) : le critère de chaque étape est atteint.** Les mesures derrière
chaque ligne, avec leurs commits, sont dans [gpu_journal.md](gpu_journal.md) (en anglais).

- **0. Prototype** ([gpu/proto](../gpu/proto/README.md)) : sur le GH200, la lecture à 1,04x le
  tableau plat, l'écriture dans un chunk matérialisé sous 2x, `compress()` de 10 Go en 4,4 à
  4,8 ms ; sur le MI300A aussi, la lecture à 1,45x (de justesse), l'écriture seulement avec
  une lecture relaxée, d'où un chemin d'écriture sans acquire ni release de portée device
  ([gpu_assign_fr.md](gpu_assign_fr.md)). S = 1024 est la géométrie GPU.
- **1. Cœur dans l'arbre** (`chunk/public/chunk/device/`) : les validations device passent sur
  la T1000, le GH200 et le MI300A ; `device_memory_validation_zero_any` / `_zero` retrouvent
  l'agencement de l'hôte chunk pour chunk après chaque compression. La CI compile pour sm_75,
  sm_90 et gfx942 (`.github/workflows/device.yml`) ; les runners hébergés n'ont pas de GPU.
- **2. Phases et banc** : les chiffres de `kokkos_shrink_bench` pour les trois variantes sur le
  GH200 et le MI300A sont dans [variantes_fr.md](variantes_fr.md) section 5, la référence pour
  le coût et la mémoire actuels sur GPU.
- **3. Façades** : Kokkos (`chunk/device/kokkos_adaptor.h`) et Arcane
  (`chunk/device/arcane_adaptor.h`), sur une base commune (12.3) ;
  [kokkos_getting_started](../examples/kokkos/kokkos_getting_started.cu) et
  [arcane_getting_started](../examples/arcane/arcane_getting_started.cc) tournent sur le GH200
  et le MI300A.
- **4. `zero_or_value`, `pattern`** : les deux validés ; la connectivité d'un maillage hexaédrique
  en `pattern` tient 0,59 % de sa mémoire à plat (`zero_any` : 100,4 %). Les booléens compactés
  (`BitArray`, 8.5) sont venus ensuite.
- **5. Géométrie dynamique** : `device::DynArray` et le `DynArray` des deux façades, le
  conseiller et le décideur de re-chunk (9.3), qui partage son hystérésis avec celui de l'hôte
  (`chunk/internal/rechunk_hysteresis.h`).
- **6. Hybride** : un tableau en mémoire partagée lu et écrit par le GPU et l'hôte sans copie
  (`device_hybrid_validation`, `device_hybrid_bench`), sur le GH200 et le MI300A.

Les machines : le GH200 et le MI300A jugent les performances ; le MI250 (gfx90a, GPU séparé) a été
mesuré une fois (journal) ; une T1000 / RTX A1000 de portable sert à compiler et tester seulement.

**Ouvert** : les noyaux d'écriture eux-mêmes (le noyau d'écriture d'une fenêtre coûte plusieurs
fois celui du plat, surtout le chemin d'écriture par élément) ; les réécritures du MI300A sur
grandes fenêtres ; les lectures, limitées par les lancements aux petites tailles ; un runner CI
avec GPU. La section 14 garde les risques.

Les nouvelles mesures vont dans [gpu_journal.md](gpu_journal.md) ; cette section ne garde que ce
qui tient.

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
- **Acquire et release à l'échelle du device sur AMD** ([gpu_journal.md](gpu_journal.md), MI300A) : chacun invalide ou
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
