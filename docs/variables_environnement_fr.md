# Variables d'environnement et options de compilation

> English version: [environment_variables.md](environment_variables.md).

> État : novembre 2026. Cette page liste ce que règle un **utilisateur** de la bibliothèque : les
> réglages que couvre la politique de versionnage de [CHANGELOG.md](../CHANGELOG.md). Tout le
> reste -- le réglage du décideur et des allocateurs, les traces, le banc, les crochets de test,
> les options de mise au point, les scripts de compilation -- est dans
> [reglages_developpeur_fr.md](reglages_developpeur_fr.md) : des outils de développement, qui
> peuvent changer ou disparaître à chaque version.
>
> Une variable est lue une seule fois ; `0` ou une valeur vide équivaut à son absence. Une
> variable qui n'est pas lue est ignorée sans message : en cas de doute, vérifier avec
> `grep -rn '"NOM"' chunk fast_allocators`.

***

## 1. Variables d'environnement

| variable | défaut | effet |
|---|---|---|
| `CHUNK_LOG` | `warn,rechunk=info` | quels messages de la bibliothèque sont écrits : des éléments séparés par des virgules, appliqués de gauche à droite ; un niveau seul (`off`, `error`, `warn`, `info`, `debug`, `trace`) règle tous les canaux (`rechunk` compris : `CHUNK_LOG=warn` masque les re-chunks), `canal=niveau` un seul (`general`, `env`, `alloc`, `arena`, `pool`, `rechunk`, `drain`, `compress`, `recycle`, `ledger`, `ompt`, `affinity`, `advisor`, `memory`). Exemple : `CHUNK_LOG=warn,rechunk=debug`. Les rapports de la bibliothèque sont des niveaux de leur canal : `arena=info` (l'arène des tampons), `ledger=info` (le registre des blocs, à la sortie), `ompt=info` (les régions de synchronisation, à la sortie) ; un niveau seul `info` ou plus les active tous, avec les compteurs de l'arène et d'OMPT, qui coûtent un peu de temps. Une violation d'invariant est écrite quel que soit le réglage. Un programme peut aussi appeler `shrink_array::logging::configure()`, et confier les messages à son propre logger avec `shrink_array::logging::set_sink()` (`chunk/log.h`) |
| `CHUNK_LOG_FILE` | stderr | fichier où les messages sont ajoutés ; `%p` est remplacé par le numéro du processus |
| `CHUNK_BREAK_ON_FAILURE` | auto | ce que fait une violation d'invariant (ou une autre erreur fatale de la bibliothèque) une fois son rapport -- message, pile d'appels, sink -- écrit, avant d'arrêter le programme : sous un débogueur, elle lève `SIGTRAP`, pour que le débogueur s'arrête sur le thread fautif avec ses frames vivantes, après une ligne sur stderr qui le dit ; si l'on continue, le programme s'arrête (`abort`) comme sans débogueur. Auto (absente, ou toute valeur autre que `0` et `1`) : sous Linux, un débogueur est le processus que `TracerPid` désigne dans `/proc/self/status`, quand c'est `gdb`, `cuda-gdb`, `gdbserver`, `lldb` ou `lldb-server` ; strace, ltrace, perf ou rr, qui tracent aussi, n'arrêtent jamais le programme. TotalView et Linaro DDT / Forge ne sont pas détectés : ils s'arrêtent déjà sur `SIGABRT` ; `CHUNK_BREAK_ON_FAILURE=1` force l'arrêt si on le veut. Ailleurs que sous Linux, auto ne s'arrête jamais. `0` : jamais (une exception à la règle ci-dessus : `0` n'est pas le défaut). `1` : toujours, débogueur ou non -- sans débogueur, `SIGTRAP` tue alors le programme (code de sortie 133), sauf s'il traite le signal |
| `CHUNK_THREAD_CAPACITY` | max(`omp_get_max_threads()`, cœurs, 256) | nombre de rangs pour lequel les structures par thread sont dimensionnées ; ne peut qu'augmenter le défaut (sursouscription) ; une valeur qui n'est pas un nombre, négative, ou de 65536 et plus est ignorée, avec un avertissement. Un rang qui l'atteint ou la dépasse arrête le programme avec un message qui nomme cette variable |
| `CHUNK_NUM_THREADS` | `OMP_NUM_THREADS`, sinon les threads matériels | backend std (`CHUNK_THREADS=std`) : la taille d'équipe d'une région ouverte sans nombre de threads explicite, ce que rend `max_threads()` ; lue une fois, au démarrage (docs/threading_backends.md, 7b) |
| `CHUNK_COMPRESS_AT_REGION_END` | 1 | `0` : pas de compression à la fin des régions parallèles, dans un build qui l'a (`CHUNK_PHASES=between`) : seulement à `compress_all()` |
| `CHUNK_REQUIRE_OMPT` | — | builds OMPT : `1` arrête le programme à son premier tableau si l'outil OMPT n'a pas été chargé par le runtime, puisque les fins de phase n'auraient alors jamais lieu (sinon : un avertissement du journal, puis l'arrêt à la première écriture différée dans une région que `begin_parallel_phase()` n'a pas ouverte) |
| `CHUNK_VM_ARENA` | non définie | tableaux GPU (`chunk/device/`) : où un tableau en mémoire device prend ses buffers. Non définie ou vide : une plage virtuelle agrandie sur place (`VmRange`) quand l'API est là et que le tableau est assez grand (`vm_min_granules` granules, `chunk/device/arena.h`), sinon des arènes ajoutées à mesure qu'il grandit. `0` : toujours les arènes. Toute autre valeur : la plage pour tout tableau dont l'arène connaît la taille, aussi petit soit-il (ses buffers sont arrondis au granule). Une plage qu'on ne peut pas obtenir laisse les arènes, sans message. Lue une fois |
| `CHUNK_DEKKER` | `auto` | la forme de la poignée de main entre les écritures et la compression, sous Linux (ailleurs, et sous ThreadSanitizer, elle est toujours `symmetric` et la variable est sans effet). `asymmetric` : pas de fence sur les écritures, un appel système `membarrier()` du côté rare (une compression qui croise un écrivain) -- la forme rapide tant que ce côté reste rare. `symmetric` : une fence à chaque écriture, aucun appel système -- la meilleure forme quand les compressions sont denses, comme les remplissages en masse à beaucoup de threads, où chaque `membarrier()` interrompt tous les CPU du processus. `auto` : backend OpenMP, choisie à chaque phase d'après la part de la phase précédente passée dans `membarrier()` (symétrique au-delà de 10 %, de nouveau asymétrique sous 5 %) ; backends std et TBB, asymétrique pour tout le run (`symmetric` n'y est pas plus rapide sur les charges mesurées : shrink_bench sur GH200 et Grace, de 1 à 15 % plus lent). Toute autre valeur : un avertissement dans le journal (canal `env`), et `auto`. Si le noyau refuse l'enregistrement de `membarrier()` (antérieur à 4.14, seccomp), le run est symétrique quel que soit le réglage. `Runtime::chunk_stats()` (`CHUNK_STATS=ON`) nomme la forme utilisée |

## 2. Options CMake

| option | défaut | effet |
|---|---|---|
| `CHUNK_OPENMP` | `OFF` | construire avec OpenMP |
| `CHUNK_THREADS` | vide | backend de threads de la bibliothèque : `openmp`, `std` (des workers `std::jthread` à elle, sans OpenMP) ou `serial` ; vide : `openmp` avec `CHUNK_OPENMP=ON`, `serial` sinon. Renseigné, il fixe `CHUNK_OPENMP` en conséquence |
| `CHUNK_PHASES` | `manual` | qui marque les phases des régions OpenMP, et quand la bibliothèque compresse ([getting_started_fr.md](getting_started_fr.md), section 5). `manual` : le programme fait les appels de phase ; avec OMPT (Clang, oneAPI) la bibliothèque les fait. `auto` : la bibliothèque les fait aussi avec la libgomp de GCC. `between` : aucune compression pendant une région, aucun appel de phase non plus ; avec la libgomp la bibliothèque compresse à la fin des régions, ailleurs le programme appelle `compress_all()`. Sans effet sur un build série |
| `CHUNK_STATIC_SIZES` | `auto` | tailles de chunk statiques construites (cibles `_<taille>`) ; `auto` : `256;1024`, `256` seule dans un build Debug ou sanitizer |
| `CHUNK_SIZE` | vide | une seule taille statique, à la place de celles de `auto`, et celle des bibliothèques sans taille dans leur nom (`chunk`, `chunk_vector` : 64 par défaut) |
| `CHUNK_BUILD_DYN` | `ON` | construire aussi une bibliothèque à géométrie dynamique (`_dyn`) par variante |
| `CHUNK_VARIANTS` | `zero;zero_or_value;zero_any` | les variantes construites, une liste séparée par des points-virgules ; une seule variante ne construit que ses bibliothèques et ses exemples (les anciens noms `chunk`, `chunk2`, `chunk2a`, `zero_one_value` sont refusés, avec le nouveau nom dans le message) |
| `SHRINK_ARRAY_BUILD_EXAMPLES` | `ON` au niveau racine | construire les exemples, le banc et les tests de validation ; `OFF` par défaut quand le projet est inclus dans un autre (`add_subdirectory`, `FetchContent`) |
| `SHRINK_ARRAY_BUILD_TESTS` | `ON` au niveau racine | enregistrer les tests auprès de CTest ; `OFF` par défaut quand le projet est inclus dans un autre, dont le `ctest` ne les lance alors pas |
| `CHUNK_STD_ALLOC` | `OFF` | allocateur standard pour les tampons de chunks au lieu de `fast_allocators` (utile sous ASan : chaque tampon est un vrai `malloc`) |
| `CHUNK_SECOND_VALUE_INDEXED` | `OFF` | `zero_any` : l'emplacement de seconde valeur contient un identifiant de 4 octets au lieu de la valeur (moins de mémoire, +3 % de temps d'écriture) |
| `CHUNK_STATS` | `OFF` | compteurs d'instrumentation et rapport `Runtime::chunk_stats()` |
| `CHUNK_CHECK_OPTIM` | `OFF` | vérifications d'invariants en build optimisé |
| `CHUNK_SANITIZER` | `none` | `thread`, `address`, `undefined` (UBSan, le premier rapport arrête le programme) ou `token` (AllocToken, Clang ≥ 22), pour tous les types de build |

## 3. Variante et géométrie

Le programme ne les règle pas : elles viennent avec la cible de bibliothèque qu'il lie
(`shrink_array::zero_any_256`, `shrink_array::zero_dyn`, ...), qui porte les macros
`CHUNK_VARIANT_ZERO` / `CHUNK_VARIANT_ZERO_OR_VALUE` / `CHUNK_VARIANT_ZERO_ANY`, et `CHUNK_DYNAMIC` pour une
géométrie dynamique (taille choisie à l'exécution, tableau par tableau ; `DYN_CHUNK_SIZE`
est une macro du bench, pas de la bibliothèque). Voir [getting_started_fr.md](getting_started_fr.md).

Les options communes à toutes les bibliothèques d'un build (§2) sont consignées par CMake dans les
en-têtes générés `chunk/build_options.h` et `fast_allocators/build_options.h`, installés avec les
bibliothèques ; les en-têtes les lisent là, quoi que définisse le programme. Un fichier compilé
avec OpenMP contre une bibliothèque construite sans, ou l'inverse, ne compile pas. Un programme qui
écrit la variante ou la géométrie autrement que la bibliothèque qu'il lie ne se lie pas : le
symbole indéfini (`shrink_array::link_check::variant_...`) nomme les réglages avec lesquels il a
été compilé.
