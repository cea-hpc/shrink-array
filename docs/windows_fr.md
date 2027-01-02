# shrink-array sous Windows

> Janvier 2027. Comment compiler la bibliothèque avec Visual Studio, l'utiliser dans un programme,
> et ce qui diffère de Linux. Tout le reste est dans
> [getting_started_fr.md](getting_started_fr.md). La version anglaise de cette page est
> [windows.md](windows.md).

***

## 1. Ce qui marche

Le portage est récent. Il a été développé avec Visual Studio 2026 (MSVC 19.52, x64). La CI le
compile avec le Visual Studio le plus récent des machines `windows-2025` de GitHub : à chaque push
le backend std, les exemples et une bibliothèque installée puis utilisée par un programme, chaque
nuit les tests de validation.

| | sous Windows |
|---|---|
| les variantes `zero`, `zero_or_value`, `zero_any`, `pattern::Array`, tailles statiques et `_dyn` | oui |
| `CHUNK_THREADS=serial` (par défaut), `CHUNK_THREADS=std` | oui |
| OpenMP (`CHUNK_OPENMP=ON`), et les phases automatiques qui en dépendent | non : la configuration s'arrête |
| `cmake --install`, puis `find_package(shrink_array)` | oui, un préfixe par configuration (§3) |
| les exemples, `shrink_bench`, les tests de validation | oui, sauf `log_validation` |
| `scripts/compile_all.sh`, les sanitizers, les modèles formels | non : utiliser Linux, ou WSL |

Seules des bibliothèques statiques ont été compilées. MinGW, `clang-cl` et ARM64 n'ont pas été
essayés.

## 2. Compiler et installer

Il faut la charge de travail « Développement Desktop en C++ » de Visual Studio, qui apporte CMake.
Depuis un « Developer PowerShell for VS » :

```bat
cmake -S shrink-array -B build -G "Visual Studio 18 2026" -A x64 -DCHUNK_THREADS=std -DSHRINK_ARRAY_BUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=C:/opt/shrink-array
cmake --build build --config Release
cmake --install build --config Release
```

- **Un autre Visual Studio** : sans `-G`, CMake prend le plus récent qu'il trouve.
- **La configuration se choisit à la compilation**, par `--config`, et non par
  `CMAKE_BUILD_TYPE`. Sans elle, `cmake --build` prend Debug.
- **Les builds optimisés demandent AVX2** (`/arch:AVX2`). Pour un processeur plus ancien, ajouter
  `-DCHUNK_NATIVE_TUNING=OFF`.
- **Ne pas ajouter `/openmp`** : pour les threads, prendre `CHUNK_THREADS=std` (§4).
- BZip2 est facultatif. Sans lui, `shrink_bench` écrit ses fichiers de référence sans les
  compresser.

## 3. L'utiliser dans un programme

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES CXX)
find_package(shrink_array 0.5 REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

```bat
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DCMAKE_PREFIX_PATH=C:/opt/shrink-array
cmake --build build --config Release
```

- **Installer Debug et Release dans deux préfixes.** Les bibliothèques y portent les mêmes noms,
  et MSVC ne lie pas un programme Debug avec une bibliothèque Release.
- **En Debug, les itérateurs vérifiés sont désactivés.** La bibliothèque est compilée avec
  `_ITERATOR_DEBUG_LEVEL=0`, et un programme qui lie sa cible l'est aussi. Une autre bibliothèque
  C++ du programme, compilée au niveau par défaut, est refusée par l'éditeur de liens (LNK2038) :
  la compiler avec la même définition.

## 4. À surveiller dans le code

- **Les threads sont les vôtres.** Avec `CHUNK_THREADS=std`, écrire les tableaux depuis des
  `std::thread`, ou depuis tout autre thread : chacun appelle `begin_parallel_phase()` avant sa
  première écriture, et un seul thread appelle `finalize_parallel_phase()` après le join
  ([getting_started_fr.md](getting_started_fr.md), section 5).
- **`long` a 32 bits.** Au-delà de 2³¹ éléments, écrire `zero_any::Array<double, std::int64_t>` :
  `Array<double, long>`, qui marche sous Linux, déborde ici. Une constante comme `1UL << 40` a le
  même problème : écrire `std::size_t{1} << 40`.
- **Un type d'élément aligné sur plus de 64 octets ne compile pas** (C2719) : MSVC refuse un tel
  paramètre passé par valeur.
- **Pas de région parallèle dans le destructeur d'un objet `thread_local`** : Windows ne démarre
  aucun thread pendant qu'un autre se termine, et la région attendrait sans fin.

## 5. Mémoire et vitesse

- **La mémoire réservée compte tout de suite.** Windows la compte au processus (sa « taille de
  validation ») dès qu'elle est réservée en écriture, Linux à la première écriture. La
  bibliothèque ouvre ses grandes tables à mesure qu'elles se remplissent, mais cette taille reste
  au-dessus de ce que les tableaux utilisent. Pour comparer à un `std::vector`, lire la plage de
  travail (*working set*).
- **Les lectures coûtent plus cher.** Les lectures optimistes du build Linux
  ([synchronisation_dekker_fr.md](synchronisation_dekker_fr.md)) sont désactivées : il leur faut
  des pages rendues qui restent lisibles, ce que Windows ne permet pas. Chaque lecture s'annonce
  donc.
- **Aucune mesure soignée n'existe encore.** Une première, sur une machine chargée, place les
  tableaux compressés 29 à 44 % derrière GCC 14 sous WSL à un thread, et 7 à 27 % à huit. C'est un
  ordre de grandeur.

## 6. Lancer les tests

Les tests de validation sont dans un build avec les contrôles internes de la bibliothèque, dans un
dossier à part :

```bat
cmake -S . -B build-check -G "Visual Studio 18 2026" -A x64 -DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCHUNK_STATIC_SIZES=256 -DCHUNK_BUILD_DYN=OFF -DCHUNK_VALIDATION_UNITY_BATCH=2
cmake --build build-check --config Release -j 2
cmake --build build-check --config Release -j 2 --target check_build
ctest --test-dir build-check -C Release -j 3
```

`ctest` marque certains tests comme ignorés : ceux qui demandent OpenMP ou une option que ce build
n'a pas. Le compilateur signale des opérations sur `bool` (C4804, C4805) dans
`examples/validation/operators_validation_cases.h`, qui les teste exprès.

Les appels système sont dans `fast_allocators/public/fast_allocators/internal/` :
`os_memory_windows.h`, `os_process_windows.h` et `os_windows.h`.
