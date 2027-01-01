# Premiers pas avec shrink-array

> English version: [getting_started.md](getting_started.md).

> Novembre 2026. Ce guide explique comment **utiliser** la bibliothèque. Son fonctionnement
> interne est décrit dans les documents de conception, indexés dans [README.md](README.md). La
> version anglaise de ce guide est [getting_started.md](getting_started.md).

***

## 1. Ce que c'est

shrink-array fournit des tableaux qui se comportent comme un `std::vector` et prennent moins
de mémoire quand de grandes parties contiennent la même valeur. Un tableau est découpé en
**chunks** de `S` éléments consécutifs (`S` une puissance de deux ou un multiple de 64, 256 par défaut). Un chunk
dont tous les éléments valent une même constante ne garde aucun tampon à lui. Il pointe vers
un tampon partagé de cette constante et ne coûte que quelques octets de métadonnées. Y écrire
une autre valeur lui redonne un tampon. Pendant l'exécution, les chunks redevenus uniformes
sont compressés à nouveau, et leurs tampons retournent à l'allocateur.

C'est rentable sur des données surtout nulles, ou faites de plages de quelques valeurs :
champs creux, masques de matériaux, grandeurs multi-matériaux, indicateurs. Ça ne l'est pas sur
des données où chaque chunk contient des valeurs variées. La mémoire est alors un peu plus
grande qu'avec un `std::vector`, et chaque accès plus lent.

Trois variantes, choisies au moment de l'édition de liens :

| variante | classe | un chunk est compressé quand il est uniforme à… |
|---|---|---|
| `zero` | `zero::Array<T>` | `T{}` (zéro) seulement |
| `zero_or_value` | `zero_or_value::Array<T>` | `T{}`, ou **une** seconde valeur par tableau, déclarée par `set_second_value()` |
| `zero_any` | `zero_any::Array<T>` | `T{}`, ou **n'importe quelle** valeur, chunk par chunk, sans rien déclarer |

`zero_any` compresse le plus et c'est celle à essayer d'abord. `zero_or_value` a des métadonnées plus
légères quand les données ont une seule valeur non nulle dominante, et `zero` est la plus
simple quand seuls les zéros comptent. [variantes_fr.md](variantes_fr.md) les compare sur un
cas réel.

## 2. Installer

Avec Spack, la recette est dans le dépôt : voir [le README](../README_fr.md#installer)
(`spack install shrink-array`). Depuis les sources, avec un compilateur C++26 (cette branche
`cpp26` : **GCC 16 seulement** : aucun autre compilateur n'a encore la réflexion statique et
les contrats du C++26. `develop` reste en C++20, dès GCC 13 ; la branche `cpp23` demande GCC 14
ou Clang 18) et CMake ≥ 3.20 (et les en-têtes de
bzip2, `libbz2-dev` ou `bzip2-devel`, pour le banc, sauf avec `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF`) :

```sh
cmake -S shrink-array -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCHUNK_OPENMP=ON \
      -DCMAKE_INSTALL_PREFIX=$HOME/opt/shrink-array
cmake --build build
cmake --install build
```

Les options utiles à l'utilisateur :

| option | défaut | effet |
|---|---|---|
| `CHUNK_OPENMP` | `OFF` | construire avec OpenMP. Un programme qui utilise les tableaux dans des régions OpenMP a besoin d'une bibliothèque construite avec |
| `CHUNK_THREADS` | vide | backend de threads de la bibliothèque : `openmp`, `std` (des workers `std::jthread` à elle, sans OpenMP) ou `serial` ; vide : `openmp` avec `CHUNK_OPENMP=ON`, `serial` sinon. Renseigné, il fixe `CHUNK_OPENMP` en conséquence |
| `CHUNK_STATIC_SIZES` | `auto` | les tailles de chunk fixées à la compilation, une bibliothèque par taille et par variante ; `auto` : `256;1024`, mais `256` seule dans un build Debug ou sanitizer de ce projet (pas d'un projet qui l'inclut) |
| `CHUNK_BUILD_DYN` | `ON` | construire aussi les bibliothèques dont la taille de chunk est choisie à l'exécution, et peut changer (`_dyn`) |
| `CHUNK_VARIANTS` | `zero;zero_or_value;zero_any` | les variantes construites |
| `CHUNK_PHASES` | `manual` | qui marque les phases des régions OpenMP, et quand la bibliothèque compresse : `manual`, `auto` ou `between` (§5) |
| `CHUNK_NATIVE_TUNING` | `ON` | optimiser pour la machine qui compile (`-march=native`). `OFF` pour installer à destination d'autres processeurs : vos propres options s'appliquent. `OFF` par défaut dans un projet qui inclut celui-ci |
| `CHUNK_STD_ALLOC` | `OFF` | allouer les tampons des chunks avec l'allocateur standard plutôt qu'avec `fast_allocators`, fourni avec la bibliothèque (utile sous AddressSanitizer) |

La première compilation construit aussi les exemples et le banc, ce qui prend un moment. Pour
ne construire que les bibliothèques, configurer avec `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF`, ou
donner leurs cibles à `cmake --build` (`--target chunk_zero_any_256 ...`) avant `cmake --install`.
Quand le projet est intégré à un autre par `add_subdirectory` ou `FetchContent`, seules les
bibliothèques sont construites.

Avec Clang ou oneAPI, un build OpenMP utilise aussi l'interface **OMPT** du runtime, ce qui
dispense le programme des appels de phase du §5. La configuration vérifie que le runtime OpenMP
charge l'outil de la bibliothèque, que porte l'exécutable ; avec un runtime qui ne le fait pas
(le `libomp5-18` d'Ubuntu 24.04), la bibliothèque est construite sans lui, comme avec GCC, et un
avertissement CMake le dit.

## 3. L'utiliser depuis CMake

```cmake
cmake_minimum_required(VERSION 3.20)
project(mon_appli LANGUAGES CXX)

find_package(shrink_array 0.5 REQUIRED)        # -DCMAKE_PREFIX_PATH=<préfixe d'installation>

add_executable(mon_appli main.cpp)
target_link_libraries(mon_appli PRIVATE shrink_array::zero_any)
```

Une bibliothèque construite avec `-DCHUNK_MODULES=ON` (expérimental : CMake 4.2 ou 4.3, le générateur
Ninja, GCC 16) installe aussi le module `shrink_array` : un programme peut alors faire
`import shrink_array;` au lieu d'inclure les en-têtes. Il lie le module de la variante,
`shrink_array::zero_any_module` (un par bibliothèque de variante à la taille par défaut, installé
avec elle), et se construit avec CMake 4.2 ou 4.3 et `-G Ninja` :

```cmake
cmake_minimum_required(VERSION 3.20)
# import std : la porte expérimentale, avant project() (cette valeur est celle de CMake 4.3 ; celle de
# CMake 4.2 est d0edc3af-4c50-42ea-a356-e2862fe7a444).
set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
project(mon_appli LANGUAGES CXX)

find_package(shrink_array 0.3 REQUIRED)

add_executable(mon_appli main.cpp)
set_target_properties(mon_appli PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_MODULE_STD ON)
target_compile_features(mon_appli PRIVATE cxx_std_23)
target_link_libraries(mon_appli PRIVATE shrink_array::zero_any_module)
```

Les macros ne traversent pas un import : un programme qui a besoin de `CHUNK_LOG` inclut toujours
`chunk/log.h`.

La bibliothèque liée **choisit la variante et la taille de chunk**. Les en-têtes sont les mêmes
pour toutes, et la bibliothèque apporte les définitions de compilation qui sélectionnent la
sienne (`CHUNK_VARIANT_ZERO_ANY=1`, `CHUNK_SIZE=256` ou `CHUNK_DYNAMIC`), ainsi que le C++26,
`-fopenmp` si elle a été construite avec OpenMP, et ses dépendances. Les autres options de sa
construction sont dans `chunk/build_options.h`, installé, que lisent les en-têtes : un
programme les compile comme la bibliothèque.

| cible | variante | taille de chunk |
|---|---|---|
| `shrink_array::zero`, `shrink_array::zero_or_value`, `shrink_array::zero_any` | `zero`, `zero_or_value`, `zero_any` | la première de `CHUNK_STATIC_SIZES` (256) |
| `shrink_array::zero_any_1024`, … | | cette taille, fixée à la compilation |
| `shrink_array::zero_any_dyn`, … | | choisie à l'exécution, par tableau (modifiable par `rechunk_to()` ou par le décideur adaptatif) |
| `shrink_array::vector` | aucune : les tableaux sont des `std::vector` | — |

Lier **une seule** bibliothèque de variante par programme, et écrire **la classe de cette
variante** : `zero_any::Array<T>` avec `shrink_array::zero_any`. La classe écrite est celle que l'on
obtient -- un programme qui nomme `zero_any::Array` la garde quelle que soit la bibliothèque --,
et un tableau d'une autre variante que celle de la bibliothèque n'est pas pris en charge :
selon les appels, il ne compile pas ou il plante. Pour laisser l'édition de liens choisir,
passer par un alias sur la variante que la bibliothèque définit (`examples/shrink_bench` et
`examples/simple_array` le font) :

```cpp
#include <type_traits>
#include <vector>
#include "chunk/zero_array.h"
#include "chunk/zero_or_value_array.h"
#include "chunk/zero_any_array.h"
#include "chunk/config.h"

namespace sa = shrink_array;
template <typename T>
using Array = std::conditional_t<sa::chunk_config::use_zero_any, sa::zero_any::Array<T>,
              std::conditional_t<sa::chunk_config::use_zero_or_value, sa::zero_or_value::Array<T>,
              std::conditional_t<sa::chunk_config::use_zero, sa::zero::Array<T>, std::vector<T>>>>;
```

Avec lui, `shrink_array::vector` construit le même programme sur de simples `std::vector`, ce
qui est la façon la plus simple de comparer mémoire et temps.

`find_package(shrink_array)` définit aussi `shrink_array_STATIC_SIZES`, `shrink_array_DEFAULT_SIZE`,
`shrink_array_HAS_DYN`, `shrink_array_OPENMP`, `shrink_array_THREADS`, `shrink_array_OMPT`,
`shrink_array_AUTOMATIC_PHASES` et `shrink_array_STD_ALLOC`, pour un projet qui veut vérifier ce
que contient l'installation.

## 4. Un premier programme, parallèle et multi-thread

C'est [`examples/getting_started/getting_started.cpp`](../examples/getting_started/getting_started.cpp),
raccourci. Le répertoire contient aussi le `CMakeLists.txt` du §3 : il se construit aussi bien avec une
installation que dans l'arbre des sources (avec `-DCHUNK_MODULES=ON`, par `import shrink_array;`).

```cpp
#include <cstdio>
#include <utility>                 // std::as_const

#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array
#include "chunk/phases.h"     // parallel_phase
#include "chunk/runtime.h"     // Runtime::init, release_chunk_pools, Runtime::shutdown

namespace sa = shrink_array;

int main()
{
    sa::Runtime::init(true);          // (1) une fois, avant le premier tableau

    {
        const int n = 1 << 24;                   // 16 M doubles : 128 Mio en std::vector
        sa::zero_any::Array<double> a(n);           // (2) tout à 0.0, rien d'alloué

        sa::parallel_phase([&] {                 // (3) une région parallèle, phases marquées
#pragma omp for
            for (int i = 0; i < n / 2; ++i)
                a[i] = i < n / 8 ? 1.0 + i % 7   //     valeurs variées : ces chunks gardent un tampon
                                 : 3.5;          //     une constante : ces chunks se compressent
        });

        const auto& ca = std::as_const(a);       // (4) lire par une référence constante
        double sum = 0.0;
#pragma omp parallel for reduction(+ : sum)
        for (int i = 0; i < n; ++i)
            sum += ca[i];

        a.shrink_to_fit();                       // (5) replier tous les chunks devenus constants
        std::printf("sum = %.1f, chunks with a buffer: %.1f %%\n", sum, a.stats());
    }                                            // (6) le tableau rend ses chunks

    sa::release_chunk_pools();                   // (7) arrêter la bibliothèque
    sa::Runtime::shutdown();
}
```

1. **`init(true)`**, une fois, avant le premier tableau : prépare les blocs
   d'allocation (`true` : gros blocs, le choix habituel). Facultatif : sans lui, le premier
   tableau du programme lance lui-même `init(true)`. Les types d'éléments ne se
   déclarent pas : chacun est enregistré à la construction du premier tableau de ce type.
2. **Un tableau neuf** lit `T{}` partout et n'alloue aucun tampon.
3. **`parallel_phase()`** ouvre une région parallèle et exécute la lambda sur chaque thread.
   Sans OMPT (§5), il marque aussi la phase pour la bibliothèque : `begin_parallel_phase()` sur
   chaque thread avant la lambda, `finalize_parallel_phase()` après la région. Avec OMPT, ces
   deux appels ne génèrent aucun code. Le `#pragma omp for` ne partage la boucle que dans un
   build OpenMP : un build séquentiel exécute la lambda une fois, et le backend std
   (`CHUNK_THREADS=std`) l'exécute sur chaque rang de son équipe, pragma disparu, si bien que
   chaque rang écrirait chaque élément. Pour une boucle que tous les backends répartissent (un
   `omp for` sous OpenMP), écrivez-la avec l'équipe :
   `sa::pmp::current_team().for_static(0, n / 2, [&](int i) { a[i] = ...; });`, comme le fait
   [examples/getting_started/getting_started.cpp](../examples/getting_started/getting_started.cpp).
4. **La lecture** : sur un tableau `const`, `operator[]` rend un `T`. Sur un tableau non
   constant, il rend un *proxy* (§6).
5. **`shrink_to_fit()`** lance une passe de compression complète, en un point séquentiel (§5). Il
   n'est pas nécessaire de l'appeler : les chunks sont compressés pendant l'exécution. Il sert
   à récupérer la mémoire à un moment précis.
6. **La destruction du tableau** rend ses tampons. Avec `CHUNK_LOG=compress=info`, la
   bibliothèque journalise alors une ligne par tableau, avec son taux de compression ; par
   défaut elle n'écrit rien.
7. **La paire d'arrêt**, en fin de programme, après le dernier tableau. Facultative elle aussi :
   le processus peut simplement se terminer. Si un tableau vit encore (global ou `static`,
   détruit après le retour de `main`), la paire garde ce dont il aura besoin et ne fait que
   vider les listes libres.

Résultat attendu : environ 12 % des chunks ont un tampon. Un `std::vector` les aurait tous.

## 5. Threads : les règles

**Ce qui se fait sans synchronisation.** Comme avec un `std::vector`, des threads différents
peuvent lire et écrire des **éléments différents** en même temps, même dans un même chunk :
compression et matérialisation sont l'affaire de la bibliothèque. Deux accès au **même
élément** depuis des threads différents doivent être ordonnés par le programme (une barrière,
une section `critical`, un verrou, des atomiques release/acquire), exactement comme sur un
`std::vector`.

**Avec OMPT, la boucle du `std::vector` telle quelle.** Avec une bibliothèque construite avec
OMPT (Clang, oneAPI), la même boucle OpenMP remplit un `std::vector` et un tableau compressé :
ni `parallel_phase()`, ni appel de phase. Lié comme au §3, avec `OpenMP::OpenMP_CXX` en plus :

```cpp
#include <cstdio>
#include <utility>                 // std::as_const
#include <vector>

#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array

namespace sa = shrink_array;

template <typename Array>
void fill(Array& t, int n)
{
#pragma omp parallel for
    for (int i = 0; i < n / 2; ++i)
        t[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}

int main()
{
    const int n = 1 << 24;

    std::vector<double>      v(n);
    sa::zero_any::Array<double> a(n);
    fill(v, n);                          // la référence
    fill(a, n);                          // la même boucle : ni parallel_phase(), ni appels de phase

    // Lire par une vue const : sur un tableau non const, a[i] est un proxy d'écriture.
    const auto& ca  = std::as_const(a);
    long        bad = 0;
    for (int i = 0; i < n; ++i)
        bad += (ca[i] != v[i]);

    std::printf("%s: %ld element(s) differ out of %d\n", bad == 0 ? "OK" : "FAIL", bad, n);
    return bad == 0 ? 0 : 1;
}
```

**Trois façons de faire avec GCC.** Clang et oneAPI ont OMPT : rien à choisir. La libgomp de GCC ne
l'a pas ; la construction de la bibliothèque décide qui marque les phases et quand la mémoire est
rendue :

| option CMake de la bibliothèque | les régions du programme | compression | mémoire pendant une région |
|---|---|---|---|
| `-DCHUNK_PHASES=manual` (par défaut) | appels de phase, ou `parallel_phase()` | dans les régions, et entre elles | rendue dès que des chunks deviennent uniformes |
| `-DCHUNK_PHASES=auto` | inchangées | la même, comme avec OMPT | la même |
| `-DCHUNK_PHASES=between` | inchangées | à la fin des régions seulement | augmente jusqu'à la fin de la région |

Pour un grand code dont on ne peut pas modifier les régions, prendre la deuxième : elle garde la
mémoire du mode par défaut. La troisième rend chaque accès moins cher, au prix de cette mémoire : une
région qui remplit des tableaux entiers les garde non compressés jusqu'à sa fin. `rechunk_to()`
marche dans les trois, hors de toute région comme toujours. Chacune est décrite ci-dessous. Mesures : [mesures_performance_fr.md](mesures_performance_fr.md), section 2.6.

**Les phases, sans OMPT.** Quand un écrivain rencontre une compression en cours sur son chunk,
la bibliothèque **diffère** son écriture et l'applique plus tard. Elle compresse aussi entre les
régions parallèles. Avec OMPT (builds Clang, oneAPI), le runtime OpenMP lui signale le début et
la fin des régions. Sans OMPT (libgomp de GCC), c'est le programme qui le fait :

```cpp
#pragma omp parallel
{
    if constexpr (sa::build_config::needs_explicit_phases)
        sa::begin_parallel_phase();           // chaque thread, avant son premier accès
    // ... boucles omp for sur les tableaux ...
}
if constexpr (sa::build_config::needs_explicit_phases)
    sa::finalize_parallel_phase();            // une fois, après la région
```

Si on les oublie, les valeurs ne sont jamais fausses sans message. Tant qu'aucune écriture
n'est différée, elles restent justes, mais les passes de compression entre régions n'ont pas
lieu : la mémoire reste plus élevée qu'elle ne devrait. Le programme s'arrête, dans tous les
builds, release compris, à la première écriture différée par un thread qui n'a pas appelé
`begin_parallel_phase()` -- un `#pragma omp parallel` nu s'arrête là -- et sur un
`begin_parallel_phase()` sans `finalize_parallel_phase()` depuis la région précédente. Avant
ces contrôles, une taille d'équipe qui change d'une région à l'autre appliquait une écriture
différée déjà libérée (finalize oublié) ou laissait des valeurs fausses (les deux oubliés). Les
écritures différées sont rares : un run peut passer sans en faire et s'arrêter sur une entrée
ou un nombre de threads plus grands. Lancer le programme une fois dans un build de contrôle
(Debug, `CHUNK_CHECK_OPTIM`), ou utiliser `parallel_phase()` ci-dessous. Le
`if constexpr (sa::build_config::needs_explicit_phases)` garde un seul source pour les deux
runtimes : sous OMPT les appels disparaissent, les callbacks du runtime les font.

`shrink_array::parallel_phase()` écrit la région et les deux appels à votre place, et les omet
sous OMPT :

```cpp
shrink_array::parallel_phase([&] {            // ou parallel_phase(n_threads, [&] { ... })
#pragma omp for
    for (int i = 0; i < n; ++i)
        a[i] = f(i);
});
```

Avec OMPT, si le runtime n'a pas chargé l'outil de la bibliothèque (`OMP_TOOL=disabled`, un
autre outil trouvé d'abord), les phases n'ont jamais lieu. La bibliothèque le signale sur stderr, et
le programme s'arrête à la première écriture qu'elle aurait dû rejouer à une fin de phase, plutôt
que de lire des valeurs fausses ; `CHUNK_REQUIRE_OMPT=1` l'arrête à son premier tableau. Un
programme qui fait lui-même les deux appels autour de chaque région tourne sans l'outil.

Avec OMPT, on peut aussi n'écrire aucune phase : de simples boucles `#pragma omp parallel for`,
le même code que sur un `std::vector`.
[`examples/getting_started/getting_started_ompt.cpp`](../examples/getting_started/getting_started_ompt.cpp)
est le programme du §4 écrit ainsi : une même fonction remplit un `std::vector<double>` et un
`zero_any::Array<double>`, et le programme vérifie qu'ils se relisent à l'identique. CMake ne le
construit que contre une bibliothèque qui voit les régions : avec l'outil OMPT ou, avec GCC,
construite avec `-DCHUNK_PHASES=auto` (plus bas). Son source refuse de compiler contre une
autre bibliothèque OpenMP (un build série le compile : les pragmas sont alors ignorés) ; son test
tourne avec `CHUNK_REQUIRE_OMPT=1`.

**Sans OMPT, en ne compressant qu'entre les régions.** Un grand code compilé avec GCC peut avoir des
centaines de régions `#pragma omp parallel` qu'on ne peut pas modifier. Construire alors la
bibliothèque avec `-DCHUNK_PHASES=between` : plus aucune compression n'a lieu dans une
région, et les régions restent telles quelles, sans appel de phase. Avec la libgomp de GCC, la
bibliothèque compresse d'elle-même à la fin des régions : GCC traduit chaque région en un appel à
`GOMP_parallel()`, que la bibliothèque définit devant celui de libgomp. Le programme n'appelle rien.

- La passe a lieu après une région de premier niveau ouverte par le thread principal du programme,
  dès qu'assez de chunks l'attendent. `CHUNK_COMPRESS_AT_REGION_END=0` dans l'environnement la
  coupe pour un lancement.
- Là où la bibliothèque ne voit pas la fin des régions -- régions ouvertes par un autre thread,
  `GOMP_parallel` d'une autre bibliothèque trouvé en premier (un avertissement au premier tableau)
  -- le programme compresse lui-même, hors de toute région, par exemple une fois par pas de temps :
  `shrink_array::compress_all();` (`chunk/phases.h`, tous les tableaux). Une libgomp liée
  statiquement est refusée : le programme s'arrête, avec un message.
- Pendant une région, la mémoire ne fait qu'augmenter : un chunk devenu uniforme garde son tampon
  jusqu'à la passe suivante.
- Hors région, `a.compress()` compresse aussi les chunks en attente de tous les tableaux. Dans une
  région, `compress_all()` et `a.compress()` ne font rien : les chunks attendent la passe suivante.
- Les accès sont plus rapides, surtout les écritures : il n'y a plus rien à vérifier contre une
  compression en cours ([mesures_performance_fr.md](mesures_performance_fr.md)).
- C'est une option de construction de la bibliothèque, pas une macro du programme : les deux
  doivent avoir le même réglage. Le programme le lit dans `chunk_config::embedded_compression`.
- Les autres règles restent : une seule équipe de premier niveau à la fois, et les points
  séquentiels ci-dessous.

<a id="gcc-comme-avec-ompt"></a>
**Sans OMPT, avec la compression dans les régions : GCC comme avec OMPT.**
`-DCHUNK_PHASES=auto`, en gardant la compression en vol, fait avec la libgomp de GCC ce que
fait OMPT avec Clang : les régions restent telles quelles, et la mémoire est rendue pendant qu'elles
tournent. `getting_started_ompt.cpp` compile et tourne alors avec GCC, sans modification. La
bibliothèque définit devant celles de la libgomp les entrées des régions et des barrières, et y fait
les appels de phase. Le programme n'a aucun appel de phase à faire
(`build_config::needs_explicit_phases` est faux), et peut garder ceux qu'il a.

OMPT est une interface standard, ceci n'en est pas une. Ce sur quoi cela repose, et ce qui arrive
quand cela manque :

- **Les noms des points d'entrée de la libgomp**, que GCC peut changer ou compléter. Une nouvelle
  forme de région ne serait pas vue : une écriture différée y arrête le programme, dans tous les
  builds, avec un message. Une nouvelle forme de barrière ne serait pas vue non plus, et cela **sans
  message** : un thread pourrait lire, après cette barrière, la valeur d'avant l'écriture d'un autre.
  Après un changement de GCC, lancer `automatic_phases_validation`, qui passe par les formes courantes
  de région et de barrière.
- **Le `GOMP_parallel` de la bibliothèque trouvé en premier.** Si une autre bibliothèque le définit
  aussi (un profileur, une surcouche d'OpenMP), le programme est arrêté à son premier tableau. Une
  libgomp liée statiquement est refusée aussi.
- **GCC pour toute région qui utilise les tableaux.** Du code compilé par Clang ou Intel entre dans
  ses régions par un autre runtime, que la bibliothèque ne voit pas.
- **Une seule équipe de premier niveau à la fois**, comme avec OMPT, que la seconde utilise les
  tableaux ou non.

Là où Clang ou oneAPI est possible, préférer OMPT.

**Les points séquentiels.** Tout ce qui reconstruit le stockage d'un tableau est un point
séquentiel : `resize()`, `reserve()`, `push_back()` au-delà de la capacité, `clear()`,
`assign()`, `swap()`, la construction par copie et l'affectation, `shrink_to_fit()`,
`compress()`, `rechunk_to()`, et, pour `zero_or_value`, `set_second_value()`. La destruction d'un
tableau que plusieurs threads ont écrit en est un aussi (pas celle d'un tableau de travail propre à
un thread, voir plus bas). Un point
séquentiel vide les écritures différées et lance une passe de compression sur des listes que
partagent tous les tableaux du type d'élément. Il s'appelle hors de toute région parallèle, ou
dans une région depuis un seul thread pendant que le reste de l'équipe laisse les tableaux en
paix : sous `omp single` ou `omp masked`, ou derrière un verrou du programme que chaque autre
thread attend. Deux threads d'une région n'exécutent jamais de points séquentiels en même temps,
et aucun thread n'écrit ni ne lit un tableau pendant ce temps, pas même un autre tableau : un
`omp single nowait` autour de la destruction d'un tableau partagé corrompt la mémoire si l'équipe
continue d'écrire des tableaux de ce type d'élément. Les builds de contrôle s'arrêtent quand ils le
voient se produire. Un appel explicite à
`make_block_compression()`, `shrink_to_fit()` et `rechunk_to()` font exception : dans une région,
ils sont refusés, sous `omp single` aussi. Pour les deux premiers, arrêt dans un build de contrôle,
message d'erreur et pas de passe ailleurs -- les passes des écrivains y compressent, et
`shrink_to_fit()` vient après la région. `rechunk_to()`, et le décideur adaptatif qui l'appelle,
laissent le tableau tel quel, avec un avertissement.

**Les tableaux de travail dans une région.** Un thread d'une région peut construire ses propres
tableaux (`zero_any::Array<double> work(n);`), les écrire, les lire et les laisser détruire,
pendant que les autres threads font de même et que l'équipe écrit des tableaux partagés. La
construction et la destruction prennent un verrou de la bibliothèque, un tableau à la fois pour
tout le processus ; les accès aux éléments n'en prennent aucun. Un tel tableau appartient à son
thread : lui seul l'écrit, et les points séquentiels ci-dessus restent des points séquentiels
pour lui -- sauf `resize()`, que son thread peut y appeler : la passe qu'il lance d'abord ne
couvre que les chunks de ce tableau, pas ceux des tableaux partagés que le thread a aussi
écrits. Sa destruction coûte un `membarrier()`, et ne lance pas la passe de compression
finale que fait une destruction hors région.

**Les threads.** Les structures par thread sont dimensionnées une fois pour
`max(omp_get_max_threads(), nombre de cœurs, 256)` threads (dans un build std, la taille
d'équipe -- `CHUNK_NUM_THREADS`, sinon `OMP_NUM_THREADS` -- tient lieu de
`omp_get_max_threads()` ; environ 1 Kio par type d'élément et par thread). Un programme qui lance plus de threads que cela fixe `CHUNK_THREAD_CAPACITY=<n>` ;
un thread au-delà de la capacité arrête le programme avec un message.

**À côté d'autres composants.** La bibliothèque garde son état par processus, pas par tableau :
les registres de types d'éléments, les allocateurs, le registre des secondes valeurs de `zero_any`,
les structures par thread et leur capacité, les réglages du log, et la phase. Deux parties d'un
programme qui l'utilisent sans se connaître -- votre code et une bibliothèque construite sur
shrink-array, par exemple -- partagent tout cela, ce qui impose quelques règles :

- **Une phase à la fois.** Les files par thread sont indexées par le rang dans l'équipe, et la
  fin d'une phase vide la file de chaque rang. Deux équipes OpenMP de premier niveau qui écrivent
  des tableaux en même temps -- ouvertes par deux threads hôtes, deux composants chacun sur son
  `std::thread` -- partagent les rangs 0 à n-1, et la fin de phase de l'une rejoue les écritures
  de l'autre au milieu de sa région. Dès qu'un tableau existe, la seconde équipe arrête le
  programme avec un message (OMPT : à son début ; sans OMPT : à son `begin_parallel_phase()`).
  Faire tourner ces parties l'une après l'autre, ou dans une même équipe.
- **Les régions imbriquées ne posent pas de problème.** Un solveur ou un appel BLAS qui ouvre sa
  propre région dans une phase, un composant qui appelle `parallel_phase()` dans la vôtre : seule
  la fin de la région la plus externe est une frontière de phase, et `finalize_parallel_phase()`
  ne fait rien dans une région active. Les tableaux peuvent être écrits dans une région imbriquée
  tant qu'elle est sérialisée (`OMP_MAX_ACTIVE_LEVELS=1`, le défaut) ; avec deux niveaux actifs,
  une écriture arrête le programme.
- **Une région qui n'a rien à voir avec les tableaux**, ouverte par un autre thread du programme
  pendant qu'un thread utilise les tableaux hors de toute région -- un BLAS multi-thread sur un
  `std::thread` à vous -- est laissée tranquille là où la bibliothèque voit les régions (OMPT,
  `CHUNK_PHASES=auto`) : elle ne devient une phase que lorsqu'un de ses threads utilise un
  tableau. Cela vaut pour un thread qui a utilisé les tableaux hors région depuis la dernière
  frontière de phase ; ne pas compter dessus ailleurs, et ne jamais laisser une telle région
  tourner pendant qu'une équipe écrit les tableaux (le cas ci-dessus).
- **Le premier tableau fixe la capacité en threads** (ci-dessus) : au moins 256 threads, ou les
  cœurs, ou `OMP_NUM_THREADS` ; un composant qui ouvre des équipes plus grandes demande
  `CHUNK_THREAD_CAPACITY` fixé avant le premier tableau.
- **Des appels à l'échelle du processus.** `Runtime::init()` fixe la taille des blocs
  d'allocation de tout le processus : un appel, au début, par le programme (un appel ultérieur
  qui demande une autre taille est ignoré, avec un avertissement). `release_chunk_pools()` et
  `Runtime::shutdown()` vident les listes libres de tout le monde (un tableau encore vivant garde
  ce qu'il lui faut) : une fois, à la fin du programme, ou pas du tout. `reclaim_second_values()`
  couvre tous les tableaux d'un type ; `CHUNK_LOG` et `logging::set_sink()` sont des réglages
  communs à tous.

**Sans OpenMP : vos propres threads, TBB.** Une bibliothèque construite avec
`CHUNK_THREADS=std` exécute son travail interne sur un pool de `std::jthread` et accepte les
écritures de n'importe quel thread du programme : `std::thread`, TBB, un pool de threads à vous.
Les phases sont alors toujours explicites : chaque thread qui écrit appelle
`begin_parallel_phase()` avant sa première écriture, et **un seul** thread appelle
`finalize_parallel_phase()` une fois que tous les écrivains se sont arrêtés (après le `join()`) :

```cpp
std::vector<std::thread> workers;
for (int t = 0; t < nt; ++t)
    workers.emplace_back([&, t] {
        sa::begin_parallel_phase();               // chaque thread qui écrit
        for (long i = t; i < n; i += nt)
            a[i] = f(i);
    });
for (auto& w : workers)
    w.join();
sa::finalize_parallel_phase();                    // une fois, après le join
```

Un programme TBB utilise `shrink_array::tbb::parallel_for` (`chunk/tbb_adaptor.h`) : les
arguments de `oneapi::tbb::parallel_for`, les deux appels faits à votre place. L'en-tête est
fourni avec la bibliothèque ; le programme lie TBB lui-même (`TBB::tbb`), la bibliothèque non :

```cpp
#include "chunk/tbb_adaptor.h"
sa::tbb::parallel_for(oneapi::tbb::blocked_range<long>(0, n), [&](const auto& r) {
    for (long i = r.begin(); i != r.end(); ++i)
        a[i] = f(i);
});
```

Entre `begin` et `finalize`, la bibliothèque compte les threads du programme comme une région
parallèle (les points séquentiels ci-dessus y suivent la même règle que dans une région OpenMP), et
chacun d'eux occupe une des places par thread tant qu'il vit. Un build OpenMP ne numérote que
les threads d'OpenMP : pour les autres, utilisez le backend std.

## 6. Pièges

- **`auto` garde un proxy.** Sur un tableau non constant, `arr[i]` rend un proxy d'écriture.
  `T v = arr[i];` prend la valeur ; `auto v = arr[i];` garde le proxy, qui suit l'élément s'il
  change ensuite. Dans du code venu d'un `std::vector`, remplacer `auto` par le type de
  l'élément. Tous les builds refusent de compiler l'utilisation d'un tel `v`, avec un message explicite.
- **Convertir un élément avant de le transmettre.** `std::printf("%f", arr[i])` passerait le
  proxy, pas la valeur : clang le refuse, GCC l'accepte et affiche n'importe quoi (ajouter
  `-Werror=conditionally-supported` aux options de GCC pour qu'il le refuse). `std::format("{}", arr[i])`, `std::max(arr[i], 2.0)` et une
  fonction générique qui prend `arr[i]` par valeur sont refusés aussi. Écrire `double(arr[i])`,
  ou `T(arr[i])`.
- **Pas de `T&` sur un élément.** `arr[i].x = 1` ne compile pas : lire l'élément, le modifier,
  le réécrire. `data()`, les itérateurs modifiables et un `std::sort` en place n'existent pas
  non plus : trier une copie en `std::vector`, puis la remettre par `assign()`.
- **Un proxy ne doit pas survivre au stockage.** Chacune des opérations séquentielles du §5
  invalide les proxys de ce tableau. Garder les proxys le temps d'une expression.
- **Les tableaux globaux et `static` fonctionnent** : construits avant `main`, détruits après
  son retour. L'état de la bibliothèque est construit à sa première utilisation et jamais
  détruit, l'ordre des initialisations statiques n'importe donc pas.
- **Les indices sont des `int` par défaut.** Au-delà de 2³¹ éléments, utiliser le second
  paramètre du modèle : `zero_any::Array<double, long>`.
- **Les types d'éléments** : tout type trivialement copiable, comparable par `==` et
  constructible par défaut (types arithmétiques, `bool`, `std::complex`, énumérations,
  `std::array` et agrégats de ceux-ci). Un type qui possède une ressource (`std::string`) est
  refusé à la compilation. `zero_or_value` demande en plus un ordre sur la seconde valeur : une
  structure de doubles déclare `auto operator<=>(const T&) const = default;`, ou utilise
  `CHUNK_VALUE_IDENTITY` (ci-dessous). Un élément se
  relit avec les bits écrits : la bibliothèque distingue `-0.0` de `+0.0` (comparaison des
  bits pour `float`, `double`, `std::complex`, `std::array`), y compris dans les membres d'un
  agrégat dont le `==` est celui par défaut. Un type au `==` écrit à la main est comparé avec
  lui : si ce `==` confond les deux zéros, spécialiser `shrink_array::ValueIdentity<T>`
  (`chunk/value_identity.h`), ou écrire `CHUNK_VALUE_IDENTITY(Point3, x, y, z);` après le
  type, avec tous les membres dans l'ordre. Avec `zero_or_value`, une spécialisation écrite à
  la main doit aussi définir `less()`, sinon le tableau ne compile pas ; la macro l'écrit. Sur un élément
  `bool`, `a[i] += 1` et les autres affectations arithmétiques (`-= *= /= %= <<= >>=`) ne
  compilent pas : écrire `=`, `&=`, `|=` ou `^=`.
- **`zero_or_value` ne compresse qu'à sa seconde valeur déclarée.** Sans `set_second_value()`, un
  tableau `zero_or_value` ne compresse qu'à zéro.
- **Pas de `fork()` sans `exec`.** Un fils créé par `fork()` après que le père a créé son premier
  tableau ne doit pas utiliser la bibliothèque : il n'a qu'un thread, et un verrou qu'un autre
  thread du père tenait à cet instant (allocateur, log) reste pris, si bien que sa première
  allocation ou ligne de log peut bloquer pour de bon ; avec le backend std, sa première équipe
  attend des workers qui n'existent plus. `fork()` suivi d'un `exec` (`system()`, `popen()`,
  `posix_spawn()`) ne pose pas de problème. Avec le `multiprocessing` de Python, prendre la méthode
  de démarrage `spawn` ou `forkserver`.
- **Mesurer la mémoire avec le bon outil.** `VmRSS` est en retard à plusieurs threads : voir
  [mesures_performance_fr.md](mesures_performance_fr.md).

## 7. Pour aller plus loin

| pour… | lire |
|---|---|
| toute l'interface du conteneur | le [README.md](../README.md) principal, et la documentation Doxygen (`cmake --build build --target doc`) |
| choisir une variante pour ses données | [variantes_fr.md](variantes_fr.md), et `examples/variant_compare` |
| laisser la taille des chunks s'adapter à l'exécution | [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md) (bibliothèques `_dyn`) |
| toutes les variables de réglage et options de compilation | [variables_environnement_fr.md](variables_environnement_fr.md) |
| le fonctionnement interne | [algo_zero_or_value_fr.md](algo_zero_or_value_fr.md), [synchronisation_dekker_fr.md](synchronisation_dekker_fr.md) |
| un exemple plus complet : champs multi-matériaux, boucles écrites une fois pour les deux conteneurs | `examples/multi_mat` |
