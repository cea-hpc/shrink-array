# shrink-array : votre `std::vector`, sans les valeurs répétées

> English version: [README.md](README.md).

[![CI](https://github.com/cea-hpc/shrink-array/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C.svg)](docs/getting_started_fr.md)
[![Spack](https://img.shields.io/badge/Spack-package-0f6cbd.svg)](docs/getting_started_fr.md)
[![Checked with GenMC](https://img.shields.io/badge/checked%20with-GenMC-8a2be2.svg)](docs/formal_models_fr.md)

**shrink-array** donne aux codes de calcul C++ des tableaux qui se lisent et s'écrivent comme un
`std::vector` -- mêmes `[]`, mêmes boucles, mêmes threads OpenMP (ou `std::thread`, TBB) -- mais ne paient plus la mémoire
des parties qui contiennent une même valeur. Sur le banc de référence, un cas test d'un milliard
d'éléments qui demande **125,9 Go** en `std::vector` finit à **6 à 7,3 Go** avec `zero_any`, la
variante qui compresse le plus : jusqu'à 20 fois moins de mémoire ([en chiffres](#en-chiffres)),
sans toucher aux boucles.

- **Remplacement direct** : `a[i] = v`, `a[i] += x`, `resize`, `push_back`, range-for. Pas de
  nouvelle indexation, pas d'étape de reconstruction, aucune perte : un élément se relit avec
  les bits écrits, `-0.0` et charges utiles des NaN compris (une structure à vous garde le signe
  d'un membre nul avec une ligne, [`CHUNK_VALUE_IDENTITY`](docs/getting_started_fr.md)).
- **Compresse pendant que le programme tourne** : un chunk qui devient uniforme rend son
  tampon ; un chunk réécrit en reprend un.
- **N'importe quelle valeur répétée**, pas seulement zéro (`zero_any`), pour tout type trivialement
  copiable : `double`, `std::complex`, vos structures.
- **Fait pour beaucoup de threads** : aucun verrou à l'écriture, des tableaux de 10⁹ éléments,
  quelques centaines de threads -- ceux d'OpenMP, ou, avec le backend std, les `std::thread` et
  les tâches TBB du programme lui-même (`CHUNK_THREADS=std`, sans OpenMP). C++26 (GCC 16), Linux, CMake, Spack.

*Le projet s'appelle `shrink-array` (dépôt, paquet Spack) ; le namespace C++ et le paquet
CMake sont `shrink_array` (`find_package(shrink_array)`, cibles `shrink_array::…`).*

## Aperçu

Les boucles d'un code écrit pour `std::vector` restent telles quelles ; seul le type du tableau
change :

```diff
-#include <vector>
+#include "chunk/zero_any_array.h"

-std::vector<double> a(n);
+shrink_array::zero_any::Array<double> a(n);

 #pragma omp parallel for
 for (int i = 0; i < n; ++i)
     a[i] = field(i);
```

(Le `#pragma omp parallel for` seul demande un build OMPT ou, avec le `libgomp` de GCC, une bibliothèque
construite avec `CHUNK_PHASES=auto` ou `between` ; sinon, ouvrez la région avec `parallel_phase()`, voir [Un premier programme, parallèle et multi-thread](#un-premier-programme-parallèle-et-multi-thread).)

![Mémoire du process au banc de référence : std::vector 125,9 Go, zero 40,2 Go, zero_or_value 17,3 Go, zero_any 7,26 Go](docs/images/memory_bench_fr.png)

*Banc de référence ([`shrink_bench`](examples/shrink_bench)) : environ 10⁹ éléments d'une
douzaine de types, chunks statiques de 256, mémoire du process entier à la fin. Le prix est le
temps d'accès, voir [En chiffres](#en-chiffres).*

## Un premier programme, parallèle et multi-thread

```cpp
#include <cstdio>
#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array
#include "chunk/phases.h"     // parallel_phase
#include "chunk/runtime.h"     // Runtime::init, release_chunk_pools, Runtime::shutdown

namespace sa = shrink_array;

int main()
{
    sa::Runtime::init(true);       // facultatif : le premier tableau le fait sinon
    {
        const int                n = 1 << 24;
        sa::zero_any::Array<double> a(n);        // tous les éléments à 0.0, aucun tampon encore

        // parallel_phase ouvre la région `omp parallel` et y exécute la lambda, sur chaque
        // thread ; le `omp for` partage la boucle entre cette équipe (voir plus bas)
        sa::parallel_phase([&] {
#pragma omp for
            for (int i = 0; i < n / 2; ++i)
                a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;   // la plage de 3.5 se compresse
        });

        a.shrink_to_fit();                    // replier les chunks devenus constants
        std::printf("chunks holding a buffer: %.1f %%\n", a.stats());
    }                                         // le tableau rend ses chunks ici
    sa::release_chunk_pools();                // facultatif : rendre les pools avant la fin
    sa::Runtime::shutdown();
}
```

`parallel_phase()` reçoit le corps de la région parallèle sous forme de lambda. Le `#pragma omp
parallel` est à l'intérieur : le `#pragma omp for` de la lambda est donc une directive de
partage orpheline, qui se rattache à l'équipe ouverte par `parallel_phase()`. Autour de la
région, elle marque aussi les frontières de phase où la bibliothèque fait son travail différé
(les écritures mises en file sur des chunks compressés, la compression des chunks devenus
uniformes). L'exemple n'a pas besoin d'OMPT : par défaut `parallel_phase()` fait ces appels
elle-même, et dans un build OMPT (`CHUNK_OPT_OMPT`) c'est le runtime OpenMP qui les fait et
`parallel_phase()` n'est plus qu'une région parallèle. Écrit à la main, sans OMPT, cela donne :

```cpp
#pragma omp parallel
{
    sa::begin_parallel_phase();      // chaque thread, avant sa première écriture
#pragma omp for
    for (int i = 0; i < n / 2; ++i)
        a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}
sa::finalize_parallel_phase();       // hors de la région : vider les écritures en file, compresser
```

Le `#pragma omp for` ne partage la boucle que dans un build OpenMP ; dans un build séquentiel, la
lambda s'exécute une fois. Avec le backend std (`CHUNK_THREADS=std`, sans OpenMP), la lambda
s'exécute sur chaque rang de l'équipe de la bibliothèque et le pragma disparaît : chaque rang
exécuterait toute la boucle et écrirait chaque élément en même temps que les autres. Partagez
la boucle avec l'équipe elle-même, que chaque backend répartit (un `omp for` sous OpenMP) :

```cpp
sa::parallel_phase([&] {
    sa::pmp::current_team().for_static(0, n / 2, [&](int i) {
        a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
    });
});
```

**Boucles parallèles multi-thread avec OMPT : aucun appel de la bibliothèque autour.** Dans un build OMPT (Clang, oneAPI : la
bibliothèque embarque un outil OMPT, `CHUNK_OPT_OMPT`), le runtime OpenMP indique à la
bibliothèque où chaque région commence et finit ; la boucle s'écrit donc comme pour un
`std::vector` -- la même fonction remplit les deux :

```cpp
template <typename Array>
void fill(Array& t, int n)
{
#pragma omp parallel for
    for (int i = 0; i < n / 2; ++i)
        t[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}

std::vector<double>      v(n);
sa::zero_any::Array<double> a(n);
fill(v, n);                          // la référence
fill(a, n);                          // la même boucle : ni parallel_phase(), ni appels de phase
```

[examples/getting_started/getting_started_ompt.cpp](examples/getting_started/getting_started_ompt.cpp)
est ce programme, qui compare ensuite les deux tableaux élément par élément. Il tourne avec
**Clang ou oneAPI** (OMPT), et avec **GCC** si la bibliothèque est construite avec
`CHUNK_PHASES=auto` : la libgomp n'a pas OMPT, la bibliothèque se place donc devant ses
points d'entrée, ce qui comporte [quelques risques](docs/getting_started_fr.md#gcc-comme-avec-ompt). Contre tout autre
build OpenMP il ne compile pas : les phases ne seraient jamais marquées.

**Avec TBB : `shrink_array::tbb::parallel_for`.** Construite avec le backend std
(`-DCHUNK_THREADS=std`, Spack `threads=std`), la bibliothèque accepte les écritures des threads
de TBB. `chunk/tbb_adaptor.h` fournit un `oneapi::tbb::parallel_for` aux mêmes arguments, qui marque
la phase à votre place : `begin_parallel_phase()` avant chaque morceau qu'un thread exécute,
`finalize_parallel_phase()` une fois toutes les tâches terminées (aussi quand le corps lève une
exception) :

```cpp
#include <oneapi/tbb/blocked_range.h>
#include "chunk/tbb_adaptor.h"       // shrink_array::tbb::parallel_for

const long                  n = 1L << 24;
sa::zero_any::Array<double> a(n);

sa::tbb::parallel_for(oneapi::tbb::blocked_range<long>(0, n / 2),
                      [&](const oneapi::tbb::blocked_range<long>& r) {
                          for (long i = r.begin(); i != r.end(); ++i)
                              a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
                      });
sa::tbb::parallel_for(n / 2, n, [&](long i) { a[i] = 2.0; });   // la forme par indice

a.shrink_to_fit();                   // la phase est close : un point séquentiel
```

Les partitionneurs et les `task_arena` s'utilisent comme avec TBB lui-même ; une arène de plus
de 256 threads et de plus de threads que de cœurs demande `CHUNK_THREAD_CAPACITY`. Un
`oneapi::tbb::parallel_for` imbriqué dans le corps prend `sa::tbb::phase_body(inner)`. L'en-tête
est fourni avec la bibliothèque, qui ne dépend pas de TBB : c'est au programme de se lier à TBB.

```cmake
find_package(shrink_array 0.5 REQUIRED)
find_package(TBB REQUIRED)
target_link_libraries(my_app PRIVATE shrink_array::zero_any TBB::tbb)
```

Un build OpenMP refuse l'adaptateur à la compilation : OpenMP ne numérote que ses propres
threads. Les `std::thread` et vos propres pools de threads :
[docs/getting_started_fr.md](docs/getting_started_fr.md#5-threads--les-règles).

Le lier à `shrink_array::zero_any` (voir [Installer](#installer)). La version complète, qui vérifie
ce qu'elle relit, est [examples/getting_started](examples/getting_started/getting_started.cpp) ;
[docs/getting_started_fr.md](docs/getting_started_fr.md) la commente pas à pas, puis détaille les
règles ci-dessous.

## Comment ça marche

```mermaid
flowchart LR
    subgraph arr["un zero_any::Array, découpé en chunks"]
        c0["chunk 0<br/>valeurs variées<br/>tampon propre"]
        c1["chunk 1<br/>tout à 3.5"]
        c2["chunk 2<br/>tout à 3.5"]
        c3["chunk 3<br/>tout à 0.0"]
        c4["chunk 4<br/>valeurs variées<br/>tampon propre"]
    end
    k35[("tampon partagé<br/>de 3.5")]
    k0[("tampon partagé<br/>de 0.0")]
    c1 --> k35
    c2 --> k35
    c3 --> k0
```

Un tableau est découpé en **chunks** de `S` éléments consécutifs (`S` une puissance de deux ou
un multiple de 64). Un chunk dont tous les éléments valent la même constante ne garde aucun
tampon : il pointe sur un tampon partagé de cette constante et coûte quelques octets de
métadonnées. Les trois variantes diffèrent par les constantes retenues :

| variante | classe | un chunk est compressé quand il est uniforme à… |
|---|---|---|
| `zero` | `zero::Array<T>` | `T{}` (zéro) seulement |
| `zero_or_value` | `zero_or_value::Array<T>` | `T{}`, ou **une** seconde valeur par tableau, déclarée par `set_second_value()` |
| `zero_any` | `zero_any::Array<T>` | `T{}`, ou **n'importe quelle** valeur, chunk par chunk, sans rien déclarer -- **commencer par elle** |

La variante et la taille de chunk (256, 1024, ou dynamique et adaptative : `_dyn`) sont choisies
par la bibliothèque liée : `shrink_array::zero_any_256`, `shrink_array::zero_any_dyn`, ...
[docs/variantes_fr.md](docs/variantes_fr.md) dit ce que coûte chacune ;
[docs/algo_zero_or_value_fr.md](docs/algo_zero_or_value_fr.md) comment lectures, écritures et compression
cohabitent.

**Des entiers qui se répètent avec un décalage : `pattern::Array`.** Une connectivité de
maillage n'est jamais uniforme, et pourtant la maille `c + 1` porte les numéros de nœuds de la
maille `c` plus un. `pattern::Array<T>`, pour les types entiers, est fourni avec les
bibliothèques `zero_any` : il fait tout ce que fait `zero_any::Array`, et compresse en plus un
tel chunk en un **motif plus un décalage**. L'élément `j` se lit `motif[j] + décalage` ; le motif
est partagé par tous les chunks de même forme, et le décalage est rangé dans les métadonnées du
chunk :

```cpp
#include "chunk/pattern_array.h"   // shrink_array::pattern::Array

const int nx = 4096, ny = 1024;           // nx x ny mailles quadrangles, (nx + 1) x (ny + 1) nœuds
sa::pattern::Array<int> conn(4 * nx * ny);   // les 4 nœuds de chaque maille, maille après maille

for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
        const int c = j * nx + i;             // la maille
        const int n = j * (nx + 1) + i;       // son premier nœud
        conn[4 * c + 0] = n;
        conn[4 * c + 1] = n + 1;
        conn[4 * c + 2] = n + nx + 2;
        conn[4 * c + 3] = n + nx + 1;
    }
conn.shrink_to_fit();

std::printf("chunks holding a buffer: %.1f %%\n", conn.stats());   // 0.0 % : un seul motif pour 16,8 M d'int
```

Avec des chunks de 256 éléments (64 mailles, `nx` multiple de 64), chaque chunk est le même
motif avec son propre décalage : un seul motif est enregistré pour tout le tableau, et tous les
chunks sauf un n'ont plus de tampon (un motif est admis la deuxième fois qu'il est vu, par un
autre chunk). Un chunk est examiné quand son premier ou son dernier élément est écrit : une
connectivité remplie dans l'ordre se compresse au fil de l'écriture ; une écriture dans un chunk
motif lui redonne un tampon.
[docs/algo_pattern_fr.md](docs/algo_pattern_fr.md) décrit le registre des motifs, la compression
et les lectures.

**Sans verrou, et vérifié plutôt que seulement testé.** Lire ou écrire un élément ne prend pas
de verrou ; seules de rares étapes en prennent un, comme l'enregistrement d'une constante vue
pour la première fois. Les écrivains, la passe de compression qui reprend le tampon d'un
chunk, le flush des écritures différées et les lecteurs se coordonnent uniquement par des
atomiques et des barrières : des protocoles d'échange à la Dekker
([docs/synchronisation_dekker_fr.md](docs/synchronisation_dekker_fr.md)). C'est de là que
vient la montée en threads, et c'est aussi là qu'est l'essentiel de la complexité de la
bibliothèque. Chaque protocole n'est correct qu'avec l'ordre mémoire exact d'une poignée de
lectures et d'écritures. Sur un processeur à ordre faible comme Grace, une erreur se manifeste
par une écriture perdue ou un accès à un tampon rendu une fois sur des milliers d'exécutions,
et l'historique de la bibliothèque en compte plusieurs. Les tests seuls ne peuvent pas trancher.

Les trois protocoles -- écrivains d'éléments
contre passe de compression, passe contre flush des écritures différées, lecteurs purs contre
réemploi des tampons -- sont vérifiés par model checking : des modèles réduits ([formal/](formal/))
en sont explorés exhaustivement par [GenMC](https://github.com/MPI-SWS/genmc) sous le modèle
mémoire C11 (RC11 et IMM), sans écriture perdue, sans accès à un tampon rendu, sans course de
données et sans attente non bornée, et les modèles refusent toutes les variantes fautives qu'on
leur soumet, dont d'anciens défauts de la bibliothèque. Les lectures optimistes, le défaut,
reposent sur un ordre que le C++ ne garantit pas et que les processeurs garantissent : leur modèle
est vérifié sous ARMv8 et TSO (x86), et n'est pas correct sous C11 seul. La forme à `membarrier()`
repose sur l'argument de la section 4.2 de
[docs/synchronisation_dekker_fr.md](docs/synchronisation_dekker_fr.md) ; tout le reste relève du
vérificateur ([docs/formal_models_fr.md](docs/formal_models_fr.md)). Ce que cela couvre,
précisément : toutes les exécutions que le modèle mémoire autorise, pour de petites configurations
(jusqu'à 5 écrivains ou 3 lecteurs, un chunk, une ou deux passes). Ce n'est pas une preuve pour un
nombre quelconque de threads, et un modèle est une réduction du source écrite à la main, dont les
mutations qu'il doit refuser contrôlent la fidélité.

## En chiffres

`shrink_bench` ([examples/shrink_bench](examples/shrink_bench), `--mode perf`) : des tableaux
d'environ 10⁹ éléments d'une douzaine de types, surtout zéro ou quelques valeurs répétées,
réécrits par morceaux pendant 2 000 itérations. Mémoire du processus entier à la fin, sur
Grace, 64 threads, septembre 2026 ([comment c'est mesuré](docs/mesures_performance_fr.md)) :

| | chunks statiques de 256 (`_256`) | chunks dynamiques (`_dyn`) |
|---|---|---|
| `zero_any` | **7,26 Go** | **6,0 Go** |
| `zero_or_value` | 17,3 Go | 16,3 Go |
| `zero` | 40,2 Go | 40,3 Go |
| `std::vector` | 125,9 Go | — |

Pour refaire la mesure (ici `zero_any`, chunks statiques) :

```shell
OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores shrink_bench_omp_zero_any_256 --mode perf --no_io
```

Pour dimensionner un nœud, regardez le pic, pas la fin : un run `_dyn` part avec de petits chunks et
redescend quand ils grossissent (`zero_any` : 11,6 Go après son initialisation, 6,0 Go à la fin). Les
pics des builds statiques, mesurés sur Turin, sont dans
[mesures_performance_fr.md](docs/mesures_performance_fr.md), section 2.6.

Le prix est le temps d'accès. Dans des boucles qui ne font qu'accéder (le pire cas,
[examples/access_cost](examples/access_cost)), une lecture coûte environ 1,9 fois celle d'un
vector, une réécriture 7 à 16 fois selon la variante ; dans un vrai code, le calcul autour des
accès en absorbe une partie. Ces rapports sont un ordre de grandeur : ils datent d'avant la 0.4.1,
qui a accéléré les lectures, et leur machine n'a pas été notée. `python3 python/access_cost.py
--build <dossier de build>` donne ceux de la vôtre.

Montée en threads, à trois fois la taille (`--multiply 3`, 3·10⁹ éléments : les builds à index
64 bits `shrink_bench_*_int64_*`), clang/libomp, Grace (288 cœurs), temps de calcul par rapport
à 1 thread ([python/thread_speedup.py](python/thread_speedup.py)) : toutes les variantes suivent la
droite idéale jusqu'à 16 threads (un speedup de 14, puis 26 à 28 à 32), atteignent 48 à 70 à
128 threads et restent entre 43 et 66 jusqu'à 288, là où `std::vector` retombe vers 26.

![Speedup OpenMP des builds int64 sur Grace, omp-llvm, --multiply 3](docs/images/speedup_grace_omp-llvm_int64_x3.png)

Les mêmes builds int64 à `--multiply 3` sur x86, AMD EPYC 9845 (Turin, 2 sockets × 160 cœurs),
Intel oneAPI avec OpenMP : toutes les variantes restent proches de la droite idéale jusqu'à 16
threads (13 à 16 à ce point), atteignent 60 à 89 à 128 threads et continuent de monter jusqu'à
320, vers 80 à 109 (154 pour `zero` en taille 1024), là où `std::vector` plafonne vers 50 à 128
threads et retombe vers 36 à 320.

![Speedup OpenMP des builds int64 sur AMD EPYC 9845 (Turin, 2 × 160 cœurs), omp-oneapi, --multiply 3](docs/images/speedup_turin_omp-oneapi_int64_x3.png)

Sur x86, AMD EPYC 7763 (Milan, 2 sockets × 64 cœurs), Intel oneAPI avec le backend
std::thread (`CHUNK_THREADS=std`), à la taille de référence (`--multiply 1`) : toutes les
variantes restent proches de la droite idéale jusqu'à 16 threads (12 à 15 à ce point) et
atteignent 29 à 46 à 128, là où `std::vector`, en dessous dès 4 threads, plafonne vers 23 à 64
threads et retombe vers 17 à 128.

![Speedup du backend std::thread sur AMD EPYC 7763 (Milan, 2 × 64 cœurs), std-oneapi, --multiply 1](docs/images/speedup_milan_std-oneapi_x1.png)

Le même build, avec les boucles du bench exécutées en tâches TBB (`shrink_bench_tbb_*`, échelle
linéaire) : les tableaux sont écrits par les threads de TBB, comme le ferait un programme TBB
avec `shrink_array::tbb::parallel_for`. Les variantes suivent la droite idéale
jusqu'à 16 threads, atteignent 19 à 26 à 32 et 28 à 52 à 128 (les tailles statiques 256 et
1024 entre 40 et 52, les `_dyn` entre 28 et 37), là où `std::vector` plafonne vers 22 à 64
threads et retombe vers 12 à 128.

![Speedup du bench TBB sur AMD EPYC 7763 (Milan, 2 × 64 cœurs), std-oneapi](docs/images/speedup_milan_std-oneapi_tbb.png)

**Une référence équitable.** Le `std::vector` de ces mesures (`shrink_bench_<backend>_vector_*`) est un
vrai `std::vector`, dont la mise à zéro est parallèle
([examples/common/baseline_vector.h](examples/common/baseline_vector.h)). Un
`std::vector<T> v(n)` ordinaire initialise ses `n` éléments sur le seul thread qui le
construit : la création est séquentielle, et sur un nœud à plusieurs sockets toutes les pages
sont placées sur le nœud NUMA de ce thread (*first touch*), si bien que chaque boucle
parallèle qui suit lit de la mémoire distante. Les tableaux par chunks n'allouent rien à la
création et ne paient aucun de ces deux coûts. Face à un `std::vector` non modifié, les runs
OpenMP de `shrink_bench` seraient plus rapides que le vector sur quelques milliers
d'itérations, pour une raison qui n'a rien à voir avec la compression. La référence alloue donc
sans écrire, puis met ses éléments à zéro dans une boucle parallèle à l'ordonnancement statique
des boucles du banc, chaque page touchée en premier par le thread qui y travaille ; ses
éléments valent `T{}` exactement comme ceux d'un `std::vector`. Seul change qui écrit les zéros.

**À utiliser** sur des données surtout nulles ou faites de plages de quelques valeurs : champs
creux, masques de matériaux, grandeurs multi-matériaux, drapeaux. **À éviter** sur des données
où chaque chunk contient des valeurs variées : elles y coûtent un peu plus de mémoire qu'un
`std::vector`, et sont plus lentes. Formats creux, tables de hachage, zfp / Blosc2 ou OpenVDB
peuvent mieux convenir : [docs/alternatives_fr.md](docs/alternatives_fr.md) les compare.

## Installer

Prérequis : **Linux** (x86-64 ou aarch64), un compilateur **C++26** -- sur cette branche
`cpp26`, **GCC 16 seulement** (aucun autre compilateur n'a encore la réflexion statique et les
contrats du C++26) --, **CMake 3.20**, et en option **OpenMP**.
Le banc, construit par défaut avec les exemples, demande les en-têtes de **bzip2** (`libbz2-dev`,
`bzip2-devel`) ; `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF` ne construit que les bibliothèques, sans eux.

Avec `-DCHUNK_MODULES=ON` (expérimental, désactivé par défaut), le module `shrink_array`
(`import shrink_array;`) est construit aussi, via `import std` : **GCC 16**, **CMake 4.2 ou 4.3** et le
générateur **Ninja** (`-G Ninja`).

```shell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCHUNK_OPENMP=ON -DCMAKE_INSTALL_PREFIX=$HOME/opt/shrink-array
cmake --build build
ctest --test-dir build          # exemples, banc, modèles des protocoles, contrôles des sources
cmake --install build
```

Les [tests de validation](examples/validation) ne sont pas dans ce build : ils tournent dans un build
avec les contrôles internes de la bibliothèque, plus lent, dans un répertoire à part :

```shell
cmake -S . -B build-check -DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP=ON -DCHUNK_STATIC_SIZES=256
cmake --build build-check --target check      # les compile, puis les lance
```

Un build du dépôt lui-même est optimisé pour la machine qui compile (`-march=native`) : sur un
processeur plus ancien, il s'arrête sur une instruction illégale. Pour installer à destination
d'autres machines, les nœuds de calcul d'un cluster par exemple, ajoutez
`-DCHUNK_NATIVE_TUNING=OFF`, avec votre propre `-march=` dans `CMAKE_CXX_FLAGS` si besoin.
Les builds optimisés sont en `-O3 -g1 -DNDEBUG`, sauf si vous donnez `CMAKE_CXX_FLAGS_RELEASE` (ou celui
d'un autre type de build) : les vôtres sont alors utilisés tels quels.

Puis, dans votre projet :

```cmake
find_package(shrink_array 0.5 REQUIRED)            # -DCMAKE_PREFIX_PATH=<préfixe d'installation>
target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

`add_subdirectory(shrink-array)` marche aussi, et `FetchContent` aussi, sans rien installer
(bibliothèques seulement, votre type de build et vos options de compilation intacts) :

```cmake
include(FetchContent)
FetchContent_Declare(shrink_array
  GIT_REPOSITORY https://github.com/cea-hpc/shrink-array.git
  GIT_TAG        main)                 # ou un commit, pour figer la version
set(CHUNK_OPENMP ON)                            # compiler les bibliothèques OpenMP
FetchContent_MakeAvailable(shrink_array)

target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

Avec CMake 3.28 ou plus récent, ajoutez `EXCLUDE_FROM_ALL` à `FetchContent_Declare` : seules les
bibliothèques que vous liez sont compilées, et votre propre `cmake --install` n'installe rien de
shrink-array. [`examples/fetch_content`](examples/fetch_content/CMakeLists.txt) est un tel projet,
compilé par la CI.

Avec Spack, la recette est dans le dépôt :

```shell
spack repo add <clone>/spack/spack_repo/shrink_array
spack install shrink-array threads=openmp sizes=256,1024 %gcc@15   # threads=std : écrits depuis des std::thread ou TBB
```

Les options CMake (`CHUNK_OPENMP`, `CHUNK_THREADS`, `CHUNK_STATIC_SIZES`, `CHUNK_VARIANTS`, `CHUNK_BUILD_DYN`,
`CHUNK_PHASES`, `CHUNK_STD_ALLOC`...) et les variables d'environnement :
[docs/variables_environnement_fr.md](docs/variables_environnement_fr.md).

## Bon à savoir

- **`T v = a[i];`, pas `auto`** : le `[]` non const renvoie un proxy d'écriture, pas un `T&` ;
  passer `double(a[i])` à `printf`, `std::format` ou `std::max`.
- **Threads** : des éléments différents n'ont besoin d'aucune synchronisation, même dans le même
  chunk ; tout ce qui reconstruit le stockage (`resize`, `shrink_to_fit`, `assign`, un rechunk)
  est un point séquentiel. Écrire les tableaux depuis des threads OpenMP ou, avec le backend std
  (`CHUNK_THREADS=std`), depuis ses propres `std::thread` ou des tâches TBB ; plus de 256 threads
  et plus que les cœurs demandent `CHUNK_THREAD_CAPACITY` fixé avant le premier
  tableau. Avec OpenMP mais sans OMPT (le `libgomp` de GCC), ouvrir les
  régions par `parallel_phase()` ou, si on ne peut pas les modifier, construire la bibliothèque avec
  `CHUNK_PHASES=auto` ou `between` ([getting_started_fr.md](docs/getting_started_fr.md), section 5,
  compare les options).
- **Un seul état par processus** : l'état de la bibliothèque -- registres de types, allocateurs,
  structures par thread, la phase -- est celui du processus, partagé par toutes les parties du
  programme qui l'utilisent : une seule équipe de premier niveau qui écrit des tableaux à la fois
  (les régions imbriquées ne posent pas de problème), les appels d'arrêt une fois à la fin
  ([docs/getting_started_fr.md](docs/getting_started_fr.md), section 5).
- **Volontairement absents** : `data()` (un chunk compressé n'a pas de tampon), `T&` et les
  itérateurs mutables, `insert` / `erase` au milieu.
- **Écritures en masse plus rapides** : `fill_range`, `copy_range` et leurs versions `_mt`
  décident une fois par chunk au lieu d'une fois par élément.
- **Messages** : les avertissements et les erreurs, plus une ligne par re-chunk que l'advisor
  applique, sur stderr, une ligne chacun (le défaut, `CHUNK_LOG=warn,rechunk=info`) ;
  `CHUNK_LOG=info` en montre plus, `CHUNK_LOG_FILE` les écrit dans un fichier,
  `shrink_array::logging::set_sink()` les confie à votre logger
  ([docs/api_fr.md](docs/api_fr.md), section 9).

Tous les appels, classés par tâche : [docs/api_fr.md](docs/api_fr.md).

## En cours

Deux branches de développement, pas encore dans une version, et la suite :

- **`cpp23` -- C++23 et `mdspan`.** Une vue multidimensionnelle sur n'importe quel tableau :
  `f[i, j]` passe par le même proxy d'écriture, et une disposition en tuiles (tuiles de 16 x 16
  pour des chunks de 256 éléments) fait qu'une région 2D ou 3D uniforme se compresse quelle que
  soit sa largeur. Demande GCC 14 ou Clang 18, et pour les vues un `mdspan` : celui de la
  bibliothèque standard (libstdc++ 16, libc++ 17) ou kokkos/mdspan dans le chemin d'inclusion.
  Sans l'un des deux, les vues ne sont pas compilées et leurs tests sont sautés.
  [docs/mdspan_fr.md](https://github.com/cea-hpc/shrink-array/blob/cpp23/docs/mdspan_fr.md).

- **`cpp26` -- l'essai du C++26.** Partie de `cpp23`, pour mesurer ce que la nouvelle norme
  apporte à la bibliothèque : la réflexion statique, les contrats (`pre` / `post` /
  `contract_assert` sur les opérations des conteneurs, leur sémantique fixée par
  `CHUNK_CONTRACTS`), peut-être les modules. Elle ne compile **qu'avec GCC 16** : aucun autre
  compilateur n'a encore la réflexion ni les contrats du C++26 (Clang 23 n'a ni l'une ni
  les autres, et oneAPI, AOCC et NVHPC suivent Clang ou sont en retard sur lui) ; CMake refuse
  un compilateur sans contrats. `compile_all.sh` n'y construit que les configurations gnu
  (`CHUNK_CXX_STANDARD=26`, la valeur par défaut de la branche). C'est un essai : les codes
  visés par la bibliothèque restent en C++20.

- **GPU -- bientôt.** Un backend pour les GPU NVIDIA et AMD est en cours de conception : des
  phases plutôt que des protocoles d'échange, un format de chunk côté device, un plan par étapes
  ([docs/conception_gpu_fr.md](docs/conception_gpu_fr.md)).

`develop` est fusionnée dans `cpp23` au fil de l'eau, et `cpp23` dans `cpp26` ; `cpp23` est
aussi une version Spack (`spack install shrink-array@cpp23`).

## Pour aller plus loin

| je veux… | lire |
|---|---|
| installer, lier, écrire un premier programme, suivre les règles des threads | [docs/getting_started_fr.md](docs/getting_started_fr.md) |
| trouver un appel | [docs/api_fr.md](docs/api_fr.md) |
| comprendre comment elle est construite : parties, décisions, modèle de concurrence | [docs/conception_fr.md](docs/conception_fr.md) |
| choisir une variante | [docs/variantes_fr.md](docs/variantes_fr.md) |
| comparer aux formats creux, aux compresseurs, aux grilles creuses | [docs/alternatives_fr.md](docs/alternatives_fr.md) |
| comprendre lecture, écriture, compression en vol, écritures différées | [docs/algo_zero_or_value_fr.md](docs/algo_zero_or_value_fr.md) |
| savoir pourquoi l'écriture n'a besoin d'aucun verrou | [docs/synchronisation_dekker_fr.md](docs/synchronisation_dekker_fr.md) |
| vérifier un protocole avec un vérificateur de modèles | [docs/formal_models_fr.md](docs/formal_models_fr.md) |
| utiliser les tailles de chunk dynamiques | [docs/rechunk_adaptatif_fr.md](docs/rechunk_adaptatif_fr.md) |
| indexer un tableau en 2D ou 3D (`mdspan`), en tuiles qui se compressent | [docs/mdspan_fr.md](docs/mdspan_fr.md) |
| compresser une connectivité de maillage (`pattern::Array`) | [docs/algo_pattern_fr.md](docs/algo_pattern_fr.md) |
| mesurer mémoire et temps sans se tromper | [docs/mesures_performance_fr.md](docs/mesures_performance_fr.md) |
| soumettre et suivre des runs sur le calculateur depuis une fenêtre | [docs/shrink_gui_fr.md](docs/shrink_gui_fr.md) |
| contribuer | [docs/contributing_fr.md](docs/contributing_fr.md) |

Exemples : [simple_array](examples/simple_array) (le même calcul sur un `std::vector` et sur un
tableau), [multi_mat](examples/multi_mat) (champs multi-matériaux, boucles écrites une fois pour
les deux ; `multi_mat_md`, la même chose en 2D par `mdspan`), [validation](examples/validation) (un test par propriété, [lancés à part](#installer)).
Chaque document existe en anglais et en français ([docs/README.md](docs/README.md)) ; ce qui a
changé d'une version à l'autre : [CHANGELOG.md](CHANGELOG.md) (en anglais).

## État du projet et contributions

shrink-array en est à la version 0.5.0 : avant la 1.0, une version mineure peut changer
l'interface ([politique de versions](CHANGELOG.md)). Chaque push lance les vérifications des
sources, les builds GCC 14 (OpenMP, série et threads std avec oneTBB), les tests de validation, le backend std
sous ThreadSanitizer, le build OpenMP sur x86-64 et sur AArch64, les modèles des protocoles compilés
en programmes natifs, un projet qui consomme la bibliothèque par `FetchContent`
([CI](.github/workflows/ci.yml)) ; chaque nuit, les
builds AArch64 trop longs pour un push -- le backend std sous ThreadSanitizer, le build `_dyn` --
et, sur x86-64, AddressSanitizer, UndefinedBehaviorSanitizer, Clang 23, les plus anciens
compilateurs pris en charge (GCC 13, Clang 18) et la recette Spack installée depuis
le dépôt ([nightly](.github/workflows/nightly.yml)). C'est la CI de `develop`, et le nightly tourne
sur `develop`. Sur cette branche, `cpp26`, un push lance les vérifications des sources et des
builds GCC 16 seulement : OpenMP, série à la géométrie d'exécution ([CI](.github/workflows/ci.yml))
et le module ([modules](.github/workflows/modules.yml)). La CI vérifie aussi
les modèles sous GenMC lui-même (`formal/run_genmc.sh`).

Le retour le plus utile est un essai sur vos données : si la bibliothèque économise de
la mémoire dans votre code -- ou n'en économise pas --
[ouvrez une issue](https://github.com/cea-hpc/shrink-array/issues) en indiquant le type, la
taille et ce que contient le tableau. Les rapports de bugs et les pull requests suivent
[docs/contributing_fr.md](docs/contributing_fr.md). Si la bibliothèque vous sert, une étoile sur
le dépôt aide d'autres personnes à la trouver.

## Citer

Si shrink-array entre dans un travail que vous publiez, citez le dépôt et la version utilisée :
[CITATION.cff](CITATION.cff) donne la référence, que GitHub affiche sous « Cite this
repository ».

## Licence

Apache License 2.0, voir [LICENSE](LICENSE). Copyright CEA.
