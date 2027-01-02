# Réglages de développement

> English version: [developer_settings.md](developer_settings.md).

> État : novembre 2026. Les interrupteurs des développeurs de la bibliothèque : réglage du décideur
> et des allocateurs, traces, rechunks forcés, banc, macros de compilation, options de mise au
> point et de compilation, scripts de compilation. Ce sont des **outils de développement** : hors
> de la politique de versionnage de [CHANGELOG.md](../CHANGELOG.md), ils peuvent changer ou
> disparaître à chaque version. Ce que règle un utilisateur de la bibliothèque est dans
> [variables_environnement_fr.md](variables_environnement_fr.md).
>
> Sauf mention contraire, une variable est lue une seule fois, et `0` ou une valeur vide équivaut à
> son absence -- sauf pour `NO_IO`, `COMPRESS`, `BLK_HUGE` et `CHUNK_VALIDATION_CHILD`, actives dès
> qu'elles sont définies (même à `0`), et pour les variables dont la ligne dit ce que fait `0`.
> Une variable qui n'est pas lue est ignorée sans message : en cas de doute, vérifier avec
> ``grep -rn '"NOM"' chunk fast_allocators examples``.
>
> **Dates de retrait.** Un interrupteur qui garde un ancien comportement, ou un choix qu'aucun build
> ne teste, porte une date de retrait dans sa ligne ; à cette date il part, avec son chemin de
> code, sauf si une mesure consignée ici justifie de le garder. Un nouvel interrupteur de ce genre
> reçoit sa date à son ajout.

***

## 1. Réglage de la reconstruction et des allocateurs

Les seuils du décideur (`RechunkPolicy`) ne sont pas des variables d'environnement : un
programme renseigne les champs, et `shrink_bench` les expose en options (§4). Voir
[rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md) §3.

| variable | défaut | effet |
|---|---|---|
| `CHUNK_RECLAIM_THREADS` | 1 | threads qui émettent les `madvise` d'un balayage ; `0` : la taille d'équipe du backend (`max_threads()`). Sur Milan (64 threads), `0` est 3,5 % plus rapide pour `zero_or_value` et identique pour les autres variantes ; il reste à 1 tant qu'il n'est pas mesuré sur Grace, où 288 threads les émettraient |
| `CHUNK_SECOND_VALUE_ID_LIMIT` | non défini | crochet de test : abaisse le nombre d'identifiants du registre des secondes valeurs de `zero_any` (sinon la capacité de la région), et dimensionne la table des valeurs en conséquence, pour qu'un test de validation atteigne la limite du registre avec quelques valeurs (`second_value_registry_validation`, `second_value_reclaim_validation`) ; ne peut que l'abaisser |
| `CHUNK_RECHUNK_SWEEP_ADVISE` | non défini | géométrie dynamique : un rechunk rend au noyau (`madvise`) les slabs vides de l'ancienne géométrie, au lieu de les garder résidents dans l'arène des valeurs pour les allocations suivantes. Désactivé par défaut : sur Turin, 128 threads, zero_or_value int64 dyn `--multiply 10`, ce conseil coûtait ~89 M défauts de page pour ~336 Gio par run (un TLB shootdown par suite de slabs, puis un défaut et une mise à zéro par le noyau pour chaque page réutilisée) |
| `CHUNK_DEFERRED_POOL_KB` | 64 | taille des slabs des pools d'écritures différées, en Kio (les slabs d'opérations ne sont jamais rendus : plus gros, moins d'appels à l'allocateur mais plus de mémoire résidente) |
| `CHUNK_PMP_JOIN_US` | 5000 | backend std avec les équipes de la bibliothèque sur TBB (`shrink_array::tbb::use_tbb_for_library_teams()`) : combien de temps une équipe attend que ses tâches TBB démarrent, en microsecondes ; celles qui ont démarré font l'équipe (un seul thread, l'appelant, au pire), une tâche plus tardive repart aussitôt ; `0` : pas d'attente. 5 ms plutôt que 200 µs : sinon une tâche en retard est prise puis abandonnée par un worker TBB pendant la région suivante du programme (144 threads : 79,5 s -> 50,9 s sur le banc TBB) |
| `CHUNK_PMP_SPIN_US` | 1000 | backend std : durée pendant laquelle un thread qui attend à une barrière d'équipe, à sa fin ou l'équipe suivante tourne en attente active avant de s'endormir, en microsecondes (le blocktime d'OpenMP) ; `0` : s'endort tout de suite. Attente active : à 160 threads, le vidage aux frontières de tranches du rechunk est passé de 2,45 s à l'ordre des 0,24 s du build OpenMP |

`python/ab_settings_campaign.py` mesure un tel réglage contre les défauts (temps de calcul,
mémoire au pic et en fin de run) sur `zero`, `zero_any` et `zero_or_value` en dyn, trois runs
par point, entrelacés ; à lancer dans une allocation de job (`--help` liste les points), et à
relancer avec le même `--out` pour reprendre une campagne interrompue. Sa première campagne
(Milan, octobre 2026) a figé les réglages de l'allocateur qui se lisaient ici auparavant : le mode
d'affinité par variante, la restitution partielle des slabs en service, le budget de réemploi, et
pas de balayage après les passes de compression (CHANGELOG.md, Removed).

## 2. Traces et diagnostics

Les traces sont des messages du journal de la bibliothèque, choisis par `CHUNK_LOG` (voir
[variables_environnement_fr.md](variables_environnement_fr.md)). Les variables des anciennes
traces (`CHUNK_RECHUNK_TRACE`, `CHUNK_RECHUNK_TRACE_SLICES`, `CHUNK_RECHUNK_MEMTRACE`,
`CHUNK_RECHUNK_TRACE_MEM`, `CHUNK_AFFINITY_TRACE`, `CHUNK_RECYCLE_TRACE`, `FAST_ALLOC_TRACE`) et
des anciens rapports (`CHUNK_ARENA_REPORT`, `CHUNK_LEDGER_REPORT`, `CHUNK_OMPT_STATS`,
`CHUNK_CST2_PROBE`) ne sont plus lues. Un rapport est
activé par le niveau de son canal, puis écrit en entier ; un niveau seul (`CHUNK_LOG=info`) les
active tous, et avec eux les compteurs de l'arène et d'OMPT, qui coûtent un peu de temps.

| réglage | ce qu'il affiche |
|---|---|
| `CHUNK_LOG=rechunk=info` | les décisions du décideur (``decide <tableau>: re-chunk S=.. -> S'=.. ... [APPLIED]``, ou `[dry-run] would re-chunk`), la durée de chaque rechunk (`done`) ou le fait qu'il n'a pas été fait, les rechunks forcés, et les tableaux dont le grossissement est désactivé après un gain inférieur à la prévision (`learn`) |
| `CHUNK_LOG=rechunk=debug` (autrefois `CHUNK_RECHUNK_TRACE`, et `CHUNK_RECHUNK_CHURN` pour le churn) | en plus, les verdicts d'attente, pour chaque rechunk la durée des phases et des tranches, et à chaque passage, par tableau analysé, les matérialisations depuis le passage précédent et une estimation du coût passager qu'elles impliquent (ligne `churn`) ; pour zero_any (et pattern), une ligne `teardown split` découpe la phase `tmp teardown` de chaque rechunk en ses étapes (vidage, candidats, passe terminale, région de rangement, libération du registre, tables de métadonnées, vidage de la clé, retrait du registre, libération de `chunk_list_`, reste) |
| `CHUNK_LOG=rechunk=trace` (autrefois `CHUNK_RECHUNK_TRACE_SLICES`) | en plus, la mémoire à chaque tranche de la reconstruction de `zero` |
| `CHUNK_LOG=memory=info` (autrefois `CHUNK_RECHUNK_MEMTRACE`) | à chaque passage de l'advisor : mémoire exacte, dont la part résidente de l'arène des tampons |
| `CHUNK_LOG=memory=debug` (autrefois `CHUNK_RECHUNK_TRACE_MEM`) | en plus, le côté mémoire de la trace des rechunks : mémoire exacte à chaque étape (ligne `rss`), occupation de la nouvelle géométrie, chunks repliés, refusés et installés directement, recensement des allocateurs. Coûteux (des secondes par run à des dizaines de Go) : un canal à part des mesures de temps |
| `CHUNK_LOG=advisor=info` | builds de vérification : à la destruction d'un tableau, la taille de chunk qui aurait pris le moins de mémoire, quand elle en économise au moins 10 % |
| `CHUNK_LOG=advisor=debug` (autrefois `CHUNK_ADVISOR_TABLE`) | en plus, la table complète de l'advisor de chaque tableau analysé, à chaque passage |
| `CHUNK_LOG=affinity=debug` (autrefois `CHUNK_AFFINITY_TRACE`) | chaque jeu d'allocateurs par tableau créé (clé, taille, budget) |
| `CHUNK_LOG=compress=info` | tout build : à la destruction d'un tableau, son bilan de compression (et le nombre de secondes valeurs de `zero_any`) ; les chunks uniformes que `compress()` de `zero_any` a trouvés sans qu'aucune écriture les ait mis en file. Builds de vérification, en plus : les blocs restant à compresser après le dernier vidage, et les blocs constants de `zero_any` jamais mis en file ; ce que `compress()` a trouvé sans qu'aucune écriture l'ait mis en file (zero_or_value::Array, zero_any::Array) ; `compress=debug` ajoute le détail par chunk de zero_or_value::Array et, sous OpenMP, une ligne `dekker:` par phase (sa part passée dans `membarrier()`, la forme de la suivante) |
| `CHUNK_LOG=arena=info` (autrefois `CHUNK_ARENA_REPORT`) | le bilan de l'arène des tampons à chaque point de vidage (slabs distribués, rendus au système ; sa ligne `partial`, les pages libres rendues des slabs encore utilisés ; ses lignes `freepath`, comptées seulement à ce niveau) |
| `CHUNK_LOG=recycle=debug` / `recycle=trace` (autrefois `CHUNK_RECYCLE_TRACE`) | builds de vérification : les blocs étrangers que le pool des écritures différées abandonne, à intervalles doublants / une ligne par bloc |
| `CHUNK_LOG=ledger=info` (autrefois `CHUNK_LEDGER_REPORT`) | le rapport du registre des blocs (builds avec registre), à la sortie |
| `CHUNK_LOG=ompt=info` (autrefois `CHUNK_OMPT_STATS`) | statistiques des régions de synchronisation (builds OMPT), à la sortie |
| `CHUNK_LOG=compress=info` dans `shrink_bench` (autrefois `CHUNK_CST2_PROBE`) | `zero_any` : en plus, le rapport du registre des secondes valeurs à chaque passage de l'advisor (`gc_mark_report()`) |
| `CHUNK_SECOND_VALUE_RECLAIM` | `zero_any`, `N` : toutes les N itérations, libère les secondes valeurs qu'aucun chunk n'utilise plus (`reclaim_second_values()`) et affiche leur nombre, puis pour chaque type les identifiants en usage face à la capacité, libres, les libérations et les refus (`second_value_stats()`) (banc, tout build) |
| `ALLOC_TOKEN_REPORT` | les builds `CHUNK_SANITIZER=token` impriment toujours, à la sortie, les allocations par jeton (les 40 plus grosses) ; elle en fixe le nombre : `0` aucune, `N` les N plus grosses, `all` toutes |
| `CHUNK_LOG=alloc=info` | une ligne quand la bibliothèque démarre avec le fast allocator, avec son seuil d'affinité |
| `CHUNK_LOG=alloc=trace` (autrefois `FAST_ALLOC_TRACE`) | une ligne `munmap` par slab vidé que la réserve d'un pool ne garde pas et qui est libéré |

Les traces par tableau (la ligne `churn`, la table de l'advisor) couvrent tous les tableaux que
le décideur analyse ; `RechunkPolicy::trace_array` (`shrink_bench --rechunk_trace_array <nom>`)
les limite à un seul, comme le faisaient les valeurs `=nom` des anciennes `CHUNK_RECHUNK_CHURN`
et `CHUNK_ADVISOR_TABLE`.

## 3. Rechunks forcés (tests)

`RechunkPolicy::force_size` et ses compagnons ; dans `shrink_bench`, les options :

| option | effet |
|---|---|
| `--force_rechunk <taille>` | force un rechunk vers cette taille, même si le décideur ne le ferait pas |
| `--force_rechunk_at <itération>` | retarde ce rechunk forcé jusqu'à cette itération |
| `--force_rechunk_toggle` | rechunk à chaque passage, en alternant avec `--force_rechunk_alt <taille>` (64 par défaut) |

## 4. Le banc `shrink_bench`

| variable ou option | effet |
|---|---|
| `--mode check\|perf` | `check` (défaut) : petits tableaux, comparés aux fichiers de référence de la version vector ; `perf` : grands tableaux, chronométrés |
| `--multiply <x>`, `--divisor <x>` | les tailles des tableaux et des intervalles multipliées, divisées par ce réel (1) |
| `--iter_max <n>` | nombre d'itérations en mode `perf` (2000) ; le mode `check` en fait toujours 33 |
| `--checksum_only` | la version vector n'écrit que les checksums de sa référence, pas les données : un run réussit ou échoue alors sur le seul checksum |
| `--write_trace`, `--read_trace` | écrire dans un fichier l'endroit de la première différence avec la référence ; aller droit à celui qu'un run précédent a écrit |
| `--test_stl`, `--test_prealloc` | en plus, des vérifications de l'interface STL des tableaux ; de `alloc_chunk()` avant une boucle sur une partie d'un tableau |
| `--advisor_period <n>` | période des passages de l'advisor, en itérations (défaut `max(10, iter_max / 20)` ; 0 le désactive) |
| `--advise_five` | seuls les cinq tableaux historiques sont confiés au décideur, avec `array_mask` dans un build `zero_or_value` (défaut : tous les tableaux sauf `array_bool` et `array_bool_bits`, et sauf `array_mask` dans les autres builds) |
| `--advise_bool` | `array_bool` et `array_bool_bits` sont aussi confiés au décideur (défaut : ils restent à leur géométrie de naissance, pour que les deux conteneurs de booléens soient comparés tels quels) |
| `--rechunk_dry_run` | le décideur analyse et journalise, mais n'applique aucun rechunk (`RechunkPolicy::dry_run`) |
| `--rechunk_max_coarsen <n>` | facteur maximal d'un grossissement (`max_coarsen_factor`, 4 ; 1 = sans limite) |
| `--rechunk_min_gain_mb <x>` | seuil absolu de gain côté données, en Mo (`min_gain_bytes`, 8 ; 0 le supprime) |
| `--rechunk_grid_bits <n>` | les tailles candidates de l'advisor entre les puissances de deux : les multiples de 64 dont C / 64 a au plus ce nombre de bits significatifs (`advisor_grid_bits`, 2 : 192, 384, 768... ; 3 : aussi 320, 448, 640 ; 1 : puissances de deux seules). Voir [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md) §2 |
| `--rechunk_coarsen_min_meta_mb <x>` | gain minimal de métadonnées d'un grossissement, en Mo (`coarsen_min_meta_gain_bytes`, 1 ; 0 le supprime) |
| `--rechunk_coarsen_min_meta_rate <x>` | gain de métadonnées minimal par seconde de reconstruction estimée, en Mo/s (`coarsen_min_meta_rate`, 250 ; 0 le supprime) |
| `--rechunk_backoff_max <n>` | plus long espacement des analyses d'un tableau stabilisé, en passages (`max_backoff_ticks`, 8 ; 0 ou 1 le désactive) |
| `--rechunk_trace_array <nom>` | les traces par tableau du décideur (ligne `churn` de `CHUNK_LOG=rechunk=debug`, table de l'advisor de `CHUNK_LOG=advisor=debug`) pour ce tableau seulement (`trace_array` ; par défaut : tous les tableaux) |
| `SHRINK_BENCH_EXACT_RSS` | `1` : toutes les lignes de mémoire sont exactes (coûteux) |
| `SHRINK_BENCH_RSS_SAMPLE_MS` | période d'échantillonnage du pic exact, en ms (désactivé par défaut) |
| `CHUNK_BENCH_MEM_PERIOD` | période de la ligne de mémoire, en itérations |
| `CHUNK_BENCH_KSUM_PERIOD` | période de la ligne de checksum, en itérations |
| `SHRINK_BENCH_AUDIT_FREQ` | période de l'audit de compression (builds de vérification) |
| `CHUNK_BENCH_ULONG_BANDS` | nombre de secondes valeurs distinctes du tableau `unsigned long` (4 096 ; 0 = sans limite) |
| `CHUNK_BENCH_COMPRESS_ONLY` | builds zero_any : `0` construit `array_temp` sans sa liste `CompressOnly` (zero_any tel quel, mêmes données), pour comparer les secondes valeurs qu'il enregistre (1) |
| `CHUNK_MALLOC_ARENAS` | nombre d'arènes `malloc` de la glibc (0 = inchangé) |
| `SHRINK_BENCH_MALLOC_TRIM` | `1` : `malloc_trim` à chaque ligne de mémoire, et pas seulement aux points de contrôle (« after init », « end ») ; déforme la courbe et coûte dans la boucle chronométrée |
| `SHRINK_BENCH_KEEP_POOLS` | `1` : pas de `trim_reuse_pools` aux points de contrôle (les tampons mis de côté et, avec l'allocateur rapide, les slabs vidés restent résidents) |
| `BENCH_SCHED_BLOCK` | taille des blocs d'ordonnancement des phases du banc (64 ; 0 = tranches contiguës) |
| `BENCH_RANK_TIMING` | `1` : tous les backends du banc (OpenMP, std, TBB), chronomètre chaque région par rang (par rang virtuel sous TBB) et affiche en fin de run, par site d'appel, la répartition du temps des threads en travail / déséquilibre / démarrage / fin, et le temps en série entre les régions (stderr, lignes `[rank-timing]`). Sous TBB la fin de phase (`finalize_parallel_phase`) est chronométrée à part ; ailleurs elle tombe dans la fin là où la bibliothèque voit les régions (OMPT, `CHUNK_PHASES=auto` ou `between` avec libgomp), sinon dans le temps en série (les appels du banc, entre les régions) |
| `BENCH_TBB_PARALLEL_PHASE` | `1` : banc TBB seulement. L'arena du banc ouvre une seule phase parallèle oneTBB pour tout le run (`task_arena::start_parallel_phase()`, une préversion de oneTBB 2022.x, `TBB_PREVIEW_PARALLEL_PHASE` posé par CMake). Elle ne change que la politique de sortie de oneTBB : un worker sans travail peut alors rester dans l'arena, en attente active, 1 ms au plus -- ce qu'il peut déjà faire sauf sur les CPU hybrides (cœurs P et E), où TBB le fait sortir tout de suite par défaut. Utile là seulement ; aucun effet mesuré sur un nœud AArch64 de 72 threads. Une ligne sur stderr dit si elle est active ; ignorée, en le disant, avec un oneTBB sans cette préversion |
| `BENCH_TBB_LINGER_US` | `<us>` : banc TBB seulement. Combien de temps une tâche de région, son rang fini, attend (en attente active) les autres rangs avant de rendre la main à TBB, pour que le worker reste dans l'arena au-delà de la milliseconde de TBB quand les rangs sont déséquilibrés, pour l'équipe du finalize et la région suivante. Elle n'attend qu'une fois tous les rangs démarrés, jamais plus que le budget. `0` (défaut) : elle rend la main tout de suite |
| `BENCH_TBB_PIN` | Actif par défaut, `0` le coupe. Banc TBB seulement, Linux. L'équivalent TBB de `OMP_PROC_BIND=close` : un thread qui entre dans l'arena du banc (le thread principal compris) est épinglé sur le CPU de son slot, le slot `s` sur le `s`-ième CPU du masque d'affinité du processus à la création de l'arena (cgroup, `taskset`), si bien qu'avec le partitionneur statique le rang `k` tourne sur le même cœur d'une région à l'autre. En sortant de l'arena, un thread reçoit les CPU des slots de l'arena (les `max_concurrency()` premiers du masque), pas tous les CPU du processus : le code série du thread principal entre les régions reste sur le socket de l'arena. Sans épinglage, sur un nœud GH200 à 256 threads, le banc prenait 50 à 70 s contre 14 s épinglé. Mettre `0` sur une machine que le run partage : un thread épinglé ne peut pas fuir un cœur occupé et toute l'équipe l'attend à chaque join (15 à 30 fois plus lent à côté d'un build à 3 jobs, 14 threads). Une ligne sur stderr donne les CPU utilisés ; ignorée, en le disant, ailleurs que sous Linux |
| `BENCH_TBB_FINALIZE_INSIDE` | `1` : banc TBB seulement. Quand tous les rangs d'une région sont finis, la première tâche qui le voit exécute elle-même `finalize_parallel_phase()`, et les autres tâches de la région servent les équipes de la bibliothèque (elles prennent tout de suite leur place dans l'équipe) au lieu que des tâches TBB soient mises en file puis attendues -- 0,19 ms + 0,33 ms par finalize sur un nœud AArch64 de 72 threads quand elles sont mises en file une à une (`BENCH_TBB_TEAM_LOOP`), pour 0,19 ms de travail. Seulement si aucune tâche de la région n'est repartie dans TBB avant (sinon le finalize se fait après les tâches, comme sans l'option) ; attend les rangs jusqu'à `BENCH_TBB_LINGER_US` (20 ms s'il n'est pas défini). Une ligne sur stderr dit qu'elle est active |
| `BENCH_TBB_TEAM_LOOP` | `1` : banc TBB seulement, pour une comparaison A/B sous `BENCH_RANK_TIMING`. Le lanceur d'équipes du banc met les tâches d'une équipe de la bibliothèque en file l'une après l'autre, au lieu du lancement en arbre de la bibliothèque (`shrink_array::tbb::internal::enqueue_team_tree()`, 8 branches). Absente ou `0` : l'arbre. Une ligne sur stderr quand elle est active |
| `NO_IO`, `COMPRESS` | équivalents de `--no_io` et `--compress` ; actives dès qu'elles sont définies, même à `0` |
| `--no_mask`, `--mask_scale <x>` | sans `array_mask` ; ou sa taille, `x × sz` (défaut 1/32) |
| `--no_conn`, `--conn_scale <x>` | sans `array_conn`, la connectivité de maillage (`pattern::Array` dans les builds `zero_or_value` et `zero_any`) ; ou sa taille, environ `x × sz` en rangées entières (défaut 1/32) |
| `--no_struct` | sans les tableaux de structures (`Point3`, `Cell`) |

## 5. Macros de compilation

Valeurs de réglage auxquelles les en-têtes donnent un défaut, et crochets de test. Les macros de
variante et de géométrie, et la façon dont les options communes parviennent aux en-têtes, sont
dans [variables_environnement_fr.md](variables_environnement_fr.md) §3.

Le build ne transmet pas ces macros aux programmes : donner à une macro la même valeur dans toutes
les unités de traduction d'un programme, et dans tout objet partagé qui inclut les en-têtes. Le
contrôle de lien (`chunk/internal/link_check.h`) refuse un programme dont la valeur diffère de
celle de la bibliothèque pour les macros qu'il liste ; `CHUNK_DYN_MAX_SIZE`,
`CHUNK_ALLOC_AFFINITY_MIN_BYTES`, `CHUNK_NO_LEDGER` et `CHUNK_NO_FREE_GUARD` n'en font pas partie.
Deux valeurs de `CHUNK_DYN_MAX_SIZE`, qui dimensionne les tampons partagés des constantes,
définissent différemment des entités inline : un chunk compressé peut alors être lu au-delà de son
tampon.

| macro | effet |
|---|---|
| `CHUNK_DYN_MAX_SIZE=<n>` | géométrie dynamique : plus grande taille de chunk qu'un rechunk peut atteindre, puissance de deux (4096) ; dimensionne les tampons partagés des valeurs constantes, `const_buffer_size × sizeof(T)` par seconde valeur distincte |
| `CHUNK_SECOND_VALUE_MAX_IDS=<n>`, `CHUNK_SECOND_VALUE_REGION_BYTES=<n>` | `zero_any` (et `pattern`) : la capacité du registre des secondes valeurs par type d'élément, `4 << 20` identifiants et `2 << 30` octets de région (64 octets par identifiant ; la plus petite borne l'emporte), de l'espace d'adressage seulement tant qu'il n'est pas utilisé. Au-delà, une nouvelle seconde valeur est refusée et son chunk reste matérialisé ; l'avertissement à l'exécution nomme ces macros. Valeurs par défaut des en-têtes (`second_value_registry.h`), non enregistrées dans l'en-tête d'options généré (`build_options.h.in`) : définir la même valeur pour la bibliothèque et pour chaque programme qui l'utilise (`CMAKE_CXX_FLAGS` des deux builds) |
| `CHUNK_ALLOC_AFFINITY_MIN_BYTES=<octets>` | seuil de métadonnées au-delà duquel un tableau peut avoir ses propres allocateurs (16 Mio ; 0 = jamais) |
| `CHUNK_COMPRESS_MAX_YIELDS=<n>` | attente d'un compresseur garé avant de renoncer à sa passe (10 000 *yields* ; 0 : renoncer au premier écrivain vu). Voir [synchronisation_dekker_fr.md](synchronisation_dekker_fr.md) |
| `CHUNK_WRITE_WAIT_MAX_YIELDS=<n>` | attente d'un écrivain devant un compresseur avant de différer son écriture (64 *yields*) |
| `CHUNK_READ_RECLAIM_SLOTS=<n>` | nombre de threads lecteurs vivants à la fois suivis individuellement par la récupération des tampons (1 024) |
| `CHUNK_STATS_MAX_THR=<n>` | nombre de rangs des compteurs `CHUNK_STATS` (1 024) |
| `CHUNK_READ_DEP_ORDER=1` | **expérimental**, AArch64 seulement, inactif sous TSan : une lecture pure charge le pointeur `values` du chunk en relaxed, ordonné avec la lecture de l'élément par leur dépendance d'adresse au lieu d'un acquire (`chunk_config::read_dep_order`, config.h). En évaluation sur Grace (`access_cost`) : à passer dans `CMAKE_CXX_FLAGS` d'un build à part |
| `CHUNK_TEST_READ_DELAY_EVERY=<n>`, `CHUNK_TEST_READ_DELAY_US=<µs>` | crochet de test : une lecture sur N d'un thread qui l'a demandé attend (50 µs), pour élargir la fenêtre lecteur / récupération (`read_reclaim_validation`) |
| `CHUNK_TEST_PASS_DELAY_EVERY=<n>`, `CHUNK_TEST_PASS_DELAY_US=<µs>` | crochet de test : délai (200 µs) dans une passe de compression sur N |
| `CHUNK_LOG_MAX_LEVEL=<n>` | plus haut niveau de journal compilé, de 0 (fatal) à 5 (trace, le défaut) ; les messages au-dessus sont retirés du build |
| `CHUNK_NO_LEDGER` | pas de registre des blocs (`pool_ledger.h`), quel que soit le build ; l'emporte sur `CHUNK_FORCE_LEDGER` |
| `CHUNK_NO_FREE_GUARD` | sans la recherche des blocs rangés deux fois, avant leur libération à la destruction |
| `CHUNK_DIRTY_WORD_ALIGN=<octets>` | alignement, donc taille, d'un mot du bitset dirty des chunks (64 sur aarch64, 128 ailleurs) |
| `CHUNK_SECOND_VALUE_LOOKUP_LOG2=<n>` | `zero_any` : log2 du nombre initial de cases de l'index d'une seconde valeur vers son tampon, par type d'élément (18) |
| `CHUNK_MOTIF_REGION_BYTES=<n>`, `CHUNK_MOTIF_SEGMENT_BYTES=<n>` | `pattern` : espace d'adressage réservé aux motifs, par type d'élément (1 Gio), et le segment qu'en possède une taille de chunk (64 Mio) |
| `CHUNK_GCOV_DUMP` | builds de couverture (`--coverage`) : le rapport fatal écrit les compteurs gcov avant `abort()`, pour que les chemins des tests de mort soient comptés ; posée par le job de couverture du nightly |

Les macros qui fixent une disposition, une table partagée par tous les fichiers ou l'allocation
doivent avoir la même valeur dans la bibliothèque et dans le programme : `CHUNK_DIRTY_WORD_ALIGN`,
`CHUNK_READ_RECLAIM_SLOTS`, `CHUNK_STATS_MAX_THR`, `CHUNK_SECOND_VALUE_REGION_BYTES`,
`CHUNK_SECOND_VALUE_MAX_IDS`, `CHUNK_SECOND_VALUE_LOOKUP_LOG2`, `CHUNK_MOTIF_REGION_BYTES`,
`CHUNK_MOTIF_SEGMENT_BYTES`, `FAST_ALLOC_STD_ALLOC`, `FAST_ALLOC_SIMD_SZ`, ainsi
que ThreadSanitizer ou AddressSanitizer. Un programme construit autrement ne se lie pas, et le
symbole manquant nomme le réglage (`chunk/internal/link_check.h`). Leurs valeurs par défaut sont
dans `internal/abi_settings.h` de chunk et de fast_allocators.

Les seuils des passes de compression de `zero_any` sont des constantes de `zero_any_chunk_def.h`.

## 6. Options CMake

Les options de [variables_environnement_fr.md](variables_environnement_fr.md) §2 ne sont pas reprises.

| option | défaut | effet |
|---|---|---|
| `CHUNK_DEFAULT_SIZE` | vide | la taille statique des cibles de bibliothèque sans taille (`chunk_zero_any`, ...), que prennent aussi plusieurs exemples ; vide : la première de `CHUNK_STATIC_SIZES` |
| `CHUNK_WITH_TBB` | `OFF` | builds std et série : construire aussi `tbb_validation` et, dans un build std, le banc TBB ; demande oneTBB, que la bibliothèque elle-même ne lie pas |
| `CHUNK_WRITE_MARKING` | `ON` | `OFF`, prototype, avec `CHUNK_PHASES=between` et sans OMPT seulement : les écritures ne mettent rien en file, une passe balaie tous les chunks qui ont un tampon |
| `CHUNK_CHECK_JOBS`, `CHUNK_CHECK_EXCLUDE` | 4, vide | la cible `check` : son nombre de tests à la fois (`ctest -j`), et les tests qu'elle laisse de côté (`ctest -E`) |
| `CHUNK_DEVICE_CORE_CHECK` | `OFF` | construire `device_core_validation`, qui compare à l'hôte le code partagé avec un device CUDA ; demande un compilateur CUDA |
| `SHRINK_BENCH_DYN_SIZE` | 64 | taille de départ des cibles `_dyn` |
| `SHRINK_BENCH_INT64` | `OFF` | cibles à indice 64 bits (`_int64`) |
| `SHRINK_BENCH_INT64_SIZES` | 1024 | avec `SHRINK_BENCH_INT64` : les tailles de chunk statiques qui reçoivent un jumeau `_int64`, un sous-ensemble de `CHUNK_STATIC_SIZES` (les cibles `_dyn` en ont toujours un) |
| `SHRINK_INTEL_LIBM` | `ON` | x86-64 : lier la libm d'Intel si elle est trouvée |
| `CHUNK_INTEL_LIBM_DIR`, `CHUNK_INTEL_ICPX`, `CHUNK_INTEL_ICPX_GLOB` | vide, vide, `$CHUNK_INTEL_ICPX_GLOB` | où `SHRINK_INTEL_LIBM` trouve la libm : son répertoire ; sinon (après `$CMPLR_ROOT/lib` et l'`icpx` du `PATH`) un `icpx`, ou un motif dont la correspondance la plus récente est prise |
| `SHRINK_ARM_LIBM` | `OFF` | aarch64 : lier `libamath` d'ArmPL (aucun gain mesuré sur Grace) |
| `CHUNK_ARMPL_LIBM_DIR` | vide | le répertoire où `SHRINK_ARM_LIBM` trouve `libamath.so` ; vide : celui du module armpl |
| `ARMPL_ROOT` | `$ARMPL_ROOT`, sinon `$ARMPL_DIR` | Clang sur aarch64 : l'installation d'ArmPL dont les cibles fast-math des exemples prennent les fonctions vectorielles |
| `CHUNK_ICPX_O0_WORKAROUND` | `OFF` | contournement d'une erreur interne d'icpx sur trois fichiers |
| `CHUNK_MM_PROTECT` | `OFF` | le tampon de la première valeur dans un mappage en lecture seule à lui (`mmap` + `mprotect`) au lieu d'un tableau constant. Tous les builds arrêtent déjà le programme par une erreur de segmentation sur une écriture dans un chunk compressé (`arr(i) = v`) : les tampons de la première valeur et de `bool` sont constants, les blocs de secondes valeurs de `zero_or_value` des mappages en lecture seule, la région des secondes valeurs de `zero_any` inaccessible |
| `CHUNK_LIB_UNITY` | `ON` | chaque archive de variante (`chunk_zero_any_256`, ...) compilée en une seule unité (unity build, 4 à 6 fois moins de compilation) ; un fichier qui a ses propres options de compilation reste à part |
| `SHRINK_BENCH_PRINT_MEM` | `ON` | `shrink_bench` affiche ses lignes de mémoire (après l'init, toutes les `freq_mem_report` itérations, après une compression) ; `OFF` pour chronométrer un run sans les lectures de RSS qui les produisent |
| `SHRINK_BENCH_ZSTD` | `ON` | `shrink_bench` compresse les fichiers de référence qu'il écrit avec `--compress` (les oracles de `bench_and_test.py`) avec zstd quand libzstd est trouvée, `.zst` ; sans libzstd, ou `OFF`, avec bzip2, `.bz2`, environ 150 fois plus lent à écrire. Les deux builds relisent les deux |
| `SHRINK_BENCH_UNITY` | `ON` | chaque exécutable `shrink_bench` compilé en une seule unité (unity build, 3,5 à 4 fois moins de compilation) ; `OFF` pour comparer des temps avec des campagnes antérieures, l'inlining entre fichiers du banc pouvant les changer ; `SHRINK_BENCH_UNITY_BATCH` fichiers par unité (0 = tous) |
| `CHUNK_DEBUG_INFO` | `auto` | informations de débogage des builds optimisés : `full` (`-g`), `lines` (`-g1` : noms de fonctions et tables de lignes, assez pour perf et les backtraces gdb, pas pour les variables locales), `none` ; `auto` : `full` avec `CHUNK_CHECK_OPTIM` sans sanitizer, ou avec le sanitizer `token` ; `lines` sinon, sanitizers address, thread et undefined compris, avec ou sans `CHUNK_CHECK_OPTIM` (leurs rapports n'ont besoin que des tables de lignes). Le code machine est le même ; `lines` compile 20 à 27 % plus vite avec 40 % de mémoire de pointe en moins. Les builds Debug ont toujours `-g` |
| `CHUNK_VALIDATION_UNITY` | `ON` | les tests de validation regroupés en un exécutable par variante et géométrie (unity build) ; `OFF` : un exécutable par test |
| `CHUNK_VALIDATION_UNITY_BATCH` | 16 | avec `CHUNK_VALIDATION_UNITY` : nombre de tests par unité de compilation d'un tel exécutable ; 0 : tous ceux d'un groupe dans une seule unité (la plus longue fixe alors la durée du build, environ 190 s avec gcc 16). Une valeur plus petite (3) baisse encore le pic mémoire du compilateur sur une machine qui en a peu |
| `CHUNK_BUILD_VALIDATION` | selon le build | compiler les tests de `examples/validation`, et avec eux les crochets de test (`CHUNK_TEST_HOOKS`) ; par défaut `ON` en Debug, avec `CHUNK_CHECK_OPTIM` ou un sanitizer, `OFF` ailleurs (non mis en cache : suit la configuration courante) |
| `FAST_ALLOC_CHECK_LISTS` | `OFF` | niveau de debug renforcé des listes de slabs : en Debug, vérification complète de la liste à chaque insertion et retrait (lent) ; un Debug ordinaire garde les vérifications légères |
| `CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT` | `OFF` | défaut de la compression « agressive », un réglage d'exécution : `CHUNK_AGGRESSIVE_COMPRESSION=1` (ou `0`) la fixe pour un lancement. La passe entre deux phases est sautée, et toute la compression se fait pendant les régions parallèles, à des instants imprévisibles. Plus lent, mais sollicite les chemins concurrents : un mode de validation, qui n'a plus besoin d'un build à lui |
| `CHUNK_FORCE_LEDGER` | `OFF` | garde le registre des blocs (`pool_ledger.h`) actif dans les builds à threads (OpenMP ou std), où il est éteint par défaut : son mutex global sérialise chaque allocation et libération. Détecte double libération et remise illégale en réserve |
| `CHUNK_DEFERRED_DRAIN_THRESHOLD` | vide (4 096) | seuil de vidage de sa propre file par un rang |
| `CHUNK_FORCE_DEFER_EVERY` | 0 | une écriture sur N par le chemin différé, dans tout l'arbre (validation ; 32 threads au plus). Y compris les écritures du code séquentiel, qu'aucune passe ne diffère jamais : `ctest` lance sans le crochet les tests qui vérifient ce que cela retarde (`_validation_no_forced_defer`, `examples/validation/CMakeLists.txt`) |
| `CHUNK_VALIDATION_STRESS` | `OFF` | enregistre les tests `stress` (`ctest -L stress`) : chaque test avec des nombres de threads à chaque nombre de `CHUNK_VALIDATION_STRESS_THREADS`, et à 8 threads avec écritures différées et abandons de `start()` forcés ([contributing_fr.md](contributing_fr.md), section 2) |
| `CHUNK_VALIDATION_STRESS_THREADS` | `32;64` | les nombres de threads des tests `stress` ; sur un gros nœud, son nombre de cœurs |
| `CHUNK_DEBUG` | selon le build | les vérifications de mise au point de la bibliothèque ; `ON` avec `CMAKE_BUILD_TYPE=Debug` (non mis en cache : suit la configuration courante), et dans la configuration Debug d'un générateur multi-config |
| `CHUNK_OPTIMISTIC_READS` | `ON` | lectures simples revérifiées contre l'époque de récupération au lieu d'être annoncées (`read_reclaim.h`) ; effectif sur x86-64 et AArch64 avec le fast allocator, hors ThreadSanitizer seulement. `OFF` : chaque lecture simple s'annonce |
| `CHUNK_POOL_NO_REUSE` | `OFF` | pools d'opérations différées sans liste libre : chaque bloc un vrai `new` / `delete` (ASan, TSan) |
| `CHUNK_DO_CHECK` | `OFF` | chaque valeur écrite vérifiée contre NaN |
| `CHUNK_RECHUNK_LEDGERTRACE` | `OFF` | tracer chaque transition du registre des blocs |
| `CHUNK_RING_LOG_DEBUG`, `CHUNK_RING_LOG_OP` | `OFF` | journal circulaire de mise au point de tous les événements (lourd) ; des seuls événements du cycle de vie des opérations (léger) |
| `CHUNK_GLIBCXX_ASSERTIONS` | `OFF` | assertions de la libstdc++ (`_GLIBCXX_ASSERTIONS`) dans la bibliothèque et les programmes qui l'utilisent |
| `CHUNK_UBSAN` | `OFF` | UndefinedBehaviorSanitizer (à associer à ASan, pas à TSan) |
| `CHUNK_ALIGN_CHECK` | `OFF` | arrêt si un bloc de slab est mal aligné pour son type |
| `CHUNK_NO_IPA_ICF` | `OFF` | désactive `-fipa-icf` (GCC fusionne sinon des fonctions identiques, ce qui brouille les piles d'appels) |
| `CHUNK_WARNINGS`, `CHUNK_WERROR` | `ON`, `OFF` | `-Wall -Wextra` sur tous les builds ; avertissements en erreurs en Debug |
| `CHUNK_HEAVY_JOB_POOL` | vide | pool de jobs Ninja pour les exécutables compilés en une unité (limite la mémoire de compilation) |
| `CHUNK_X86_MARCH` | `native` | GCC, Clang sur x86-64 : `-march=` des builds optimisés ; un niveau fixe donne un binaire indépendant de la machine (`x86-64-v3` dans le job ASan du nightly, `native` y plante sur Zen 5) |
| `CHUNK_NATIVE_TUNING` | ON (OFF dans un projet qui intègre la bibliothèque : add_subdirectory, FetchContent) | OFF : aucune option de cible venant du projet (`-march=`/`-mcpu=native`, `-tp=host`, `-xHost`) : la cible est celle de l'appelant. La recette Spack le met à OFF, pour que le `target=` de la spec soit celui compilé ; l'option du projet passait après celle du wrapper et l'emportait |
| `CHUNK_USE_LIBCXX` | `OFF` | builds Clang : `ON` pour libc++ (`-stdlib=libc++`) au lieu de la bibliothèque standard par défaut du compilateur, libstdc++ sous Linux. Un `-stdlib=` déjà présent dans `CMAKE_CXX_FLAGS` (celui d'un projet parent, sous `add_subdirectory` / FetchContent) est gardé tel quel. Pas pour AppleClang |
| `CHUNK_GCC_TOOLCHAIN_DIR` | `$CHUNK_GCC_TOOLCHAIN_DIR` (posée par `scripts/site_env.sh`), sinon vide | builds Clang : l'installation de GCC dont clang prend la libstdc++ et le runtime (`--gcc-toolchain=`) ; vide : le choix du driver. Un chemin sans `lib/gcc` (pas d'installation de GCC) est ignoré, avec un avertissement ; la variable l'est aussi quand `CMAKE_CXX_FLAGS` contient déjà un `--gcc-toolchain=` |
| `CHUNK_USE_CCACHE` | `AUTO` | compiler à travers ccache (>= 4.8) : `AUTO` (s'il est trouvé, dans le `PATH` ou avec `-DCCACHE_EXECUTABLE=...`), `ON` (une erreur sinon), `OFF`. Le cache est séparé par CPU de l'hôte, donc les objets `-march=native` ne passent pas d'un nœud à l'autre ; un `CMAKE_CXX_COMPILER_LAUNCHER` déjà donné est conservé |
| `CHUNK_COMPILE_PIPE` | `OFF` | passer `-pipe` à gcc / clang : l'assembleur reçoit le code assembleur par un tube au lieu d'un fichier dans `TMPDIR`. Pour les nœuds de calcul dont `/tmp` est un tmpfs compté dans la mémoire du job, où l'assembleur peut mourir d'un SIGBUS sur le fichier d'une grosse unité ; `scripts/compile_all_gnu.sh` l'active |
| `CHUNK_PGO`, `CHUNK_PGO_DIR` | `OFF`, `<répertoire de build>/pgo-profile` | optimisation guidée par profil du code C++, deux passes dans le même répertoire de build : `GENERATE` instrumente (GCC, Clang, IntelLLVM), les exécutables lancés écrivent leurs profils dans `CHUNK_PGO_DIR`, `USE` recompile avec eux (Clang : fusionnés par `llvm-profdata` à la configuration). `compile_all.sh --pgo=generate|use` le règle |
| `CHUNK_PGO_UPDATE` | `single` | avec `CHUNK_PGO=GENERATE` : comment le code instrumenté met à jour ses compteurs (`-fprofile-update=`, GCC et Clang). `single` : incréments simples, quelques-uns perdus quand des threads touchent le même compteur en même temps, ce qui ne change pas les proportions de branches que lit PGO. `atomic` / `prefer-atomic` : exacts, mais chaque branche du code chaud devient une opération atomique sur une ligne que tous les threads écrivent -- sur Turin, un entraînement à 16 threads mettait des minutes à remplir ses tableaux au lieu d'une ou deux secondes |
| `CHUNK_USE_MOLD` | `AUTO` | lier avec mold : `AUTO` (s'il est trouvé et que le build le supporte), `ON` (une erreur sinon), `OFF` |
| `CHUNK_VEC_REPORT` | `OFF` | cibles fast-math des exemples : le compilateur signale les boucles qu'il n'a pas vectorisées |
| `CHUNK_MODULES` | `OFF` | le module C++ `shrink_array`, expérimental (CMake 4.2 ou 4.3, Ninja, GCC 16, `import std`) : les cibles `chunk_<variante>_module`, installées sous `shrink_array::<variante>_module`, les tests `module_api_<variante>` ; `getting_started`, `bool_arrays`, `advisor_demo`, `mdspan_tiles`, `simple_array` et `vectorisation_demo` l'importent alors au lieu d'inclure les en-têtes |
| `GETTING_STARTED_LIB`, `BOOL_ARRAYS_LIB` | `shrink_array::zero_any`, `shrink_array::zero_or_value` | `examples/getting_started` et `examples/bool_arrays` construits seuls, contre une bibliothèque installée : la cible de bibliothèque qu'ils lient ; avec `-DCHUNK_MODULES=ON`, `GETTING_STARTED_MODULE` et `BOOL_ARRAYS_MODULE` (`shrink_array::zero_any_module`, `shrink_array::zero_or_value_module`) : le module qu'ils importent |
| `CHUNK_USE_GPERF`, `CHUNK_ENABLE_IWYU` | `OFF` | profilage gperftools ; include-what-you-use pendant la compilation |
| `CHUNK_ONEAPI_XHOST`, `CHUNK_ONEAPI_NO_INTEL_LIBS`, `CHUNK_ONEAPI_FAST_FP` | `OFF` | icpx : binaire réservé à Intel (`-xHost`) ; aucune bibliothèque d'exécution Intel ; garder `-fp-model=fast` |

Pour les builds clang sur x86-64, `CHUNK_LIBMVEC_LINKS` (dans le cache, calculée à la
configuration) indique si la bibliothèque vectorielle de la glibc fournit les fonctions
mathématiques des bancs ; sinon, leurs boucles restent scalaires (glibc < 2.35).

## 7. Les scripts de compilation

`scripts/compile_all.sh` configure et construit toute la matrice (GNU, LLVM, oneAPI, AOCC,
NVHPC, sanitizers) ; il délègue les builds GNU à `scripts/compile_all_gnu.sh`, en lui
transmettant les options communes. `--help` donne la liste complète.

| option | effet |
|---|---|
| `--dryrun` | afficher les commandes sans les exécuter |
| `--build` | sans reconfigurer (reconstruction seule) |
| `--fresh-cache` | supprimer le `CMakeCache.txt` de chaque build sélectionné avant de configurer |
| `--debug-only` | seulement les builds Debug |
| `--only=<c>`, `--no-<c>` | un seul compilateur, ou sans lui (`gnu`, `oneapi`, `nvhpc`, `llvm`, `aocc`, `acfl` ; `oneapi` et `aocc` sur x86-64 seulement, `acfl` sur ARM seulement) |
| `--list-targets`, `--list-execs`, `--list` | liste les configurations qu'accepte `--target` (configurée ici ou non, x86-64 ou ARM seulement), les cibles qu'accepte `--exec` dans chaque répertoire de build configuré, ou les deux ; rien n'est construit. Elles respectent `--target=<glob>` et `--exec=<glob>` |
| `--with-nvhpc` | ajouter NVHPC, désactivé par défaut (environ 1 h 30 par build sur x86, sans gain) |
| `--no-sanitizers` | sans les builds LLVM sous sanitizer |
| `--with-ledger` | ajouter `cmake-build-omp-gnu-debug-ledger` (Debug OpenMP avec `CHUNK_FORCE_LEDGER=ON`), désactivé par défaut ; un `--target` qui le sélectionne le construit aussi |
| `--with-token-sanitizer` | ajouter `cmake-build-omp-llvm-debug-std-alloc-token-sanitizer` (`CHUNK_SANITIZER=token`), désactivé par défaut ; un `--target` qui le sélectionne le construit aussi ; `--no-sanitizers` l'en retire |
| `--std=<n>` | standard C++ des configurations gnu, 20, 23 ou 26 (`CHUNK_CXX_STANDARD=<n>` fait de même) ; par défaut, chaque configuration a le sien. À 26, seuls les builds gnu sont faits |
| `--target=<glob>` | seulement les configurations dont le nom correspond (`omp-llvm`, un motif du shell entre apostrophes, ou une liste séparée par des virgules) ; un motif qui ne correspond à rien est une erreur |
| `--exec=<glob>` | seulement les cibles Ninja correspondantes dans chaque build (`shrink_bench_omp_zero_256`, ou un motif du shell entre apostrophes : ``'shrink_bench_*_zero_256'`` la prend quel que soit le backend), ou une liste séparée par des virgules |
| `--jobs=<n>` | nombre de configurations compilées en même temps (4 par défaut) ; le budget de cœurs est partagé entre elles (par un jobserver avec ninja 1.13 ou plus, voir plus bas) |
| `--tmp[=<dir>]` | copier les sources (fichiers suivis et non suivis, pas les ignorés) dans `<dir>/src` et compiler dans `<dir>/build` (`${TMPDIR:-/tmp}/shrink-array-$USER` par défaut), sans ccache ; `cc1plus` et `cc1` de GCC sont copiés dans `<dir>/compiler`, dont le noyau ne peut pas jeter les pages quand la mémoire est pleine (`CHUNK_TMP_COMPILER=off` : pas de copie) ; les logs sont recopiés dans `$CHUNK_BUILD_ROOT/logs`. Refusé si `<dir>` est un lien, appartient à un autre utilisateur ou est modifiable par d'autres, et avec moins de `CHUNK_TMP_MIN_GB` Go libres (200 par défaut, 0 : pas de contrôle) ; un run complet prend environ 170 Go sur x86. Un tmpfs prend de la mémoire : supprimer `<dir>` à la fin |
| `--no-ccache` | configurer chaque build avec `CHUNK_USE_CCACHE=OFF` (`CHUNK_CCACHE=off` fait de même) : un run complet rate presque toujours le cache |
| `--lto` | optimisation à l'édition de liens (`CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`) sur les builds optimisés, pas sur les Debug, sanitizer ni nvhpc ; transmis à `compile_all_gnu.sh`. Le réglage reste dans le cache de chaque répertoire de build : donner à un run LTO son propre `CHUNK_BUILD_ROOT` pour garder les builds sans LTO à comparer |
| `--pgo=<passe>` | optimisation guidée par profil en deux passes sur les mêmes répertoires de build (les builds optimisés, comme `--lto`) : `generate` les instrumente ; lancer leurs exécutables (un run de shrink_bench avec `--iter_max 200` suffit, un run instrumenté est plusieurs fois plus lent en parallèle), qui écrivent les profils dans `<répertoire de build>/pgo-profile` ; `use` recompile avec eux (`CHUNK_PGO`). Donner aussi à ces runs leur propre `CHUNK_BUILD_ROOT` |
| `--no-hardening` | sans `CHUNK_GLIBCXX_ASSERTIONS` ni `CHUNK_UBSAN` sur les builds Debug et sanitizer |
| `--llvm-cs=<n>` | ajouter un build LLVM avec `CHUNK_SIZE=n` |
| `--pool=<id>` | partager les configurations avec les autres runs qui ont le même `<id>` (un job batch par nœud, champ « Nœuds » de `shrink_gui`) : chacun construit celles qu'il réclame le premier ; `<id>` est un nom sous `$CHUNK_BUILD_ROOT/.pools/` ou un dossier partagé par tous les nœuds |

Ce qu'ont valu `--lto` et `--pgo`, en décembre 2026 : builds std-llvm d'une même révision,
shrink_bench `--mode perf` sur zero_int64_1024, meilleur temps de calcul, backends std et TBB.
Sur Turin (`--multiply 3`, de 64 à 320 threads), PGO a retiré 2 à 13 % à presque tous les points
(un point std 9 % plus lent) à mémoire de pic égale ; LTO a laissé std inchangé, rendu TBB 32 à
48 % plus lent et augmenté la mémoire de pic de 2,5 %. Sur GH200 (de 64 à 288 threads, un run
chacun, le run PGO sur un autre nœud), LTO a rendu std 5 à 12 % plus lent à partir de 128 threads
et TBB jusqu'à 14 % plus rapide ; PGO a déplacé les points de -12 % à +15 %, sans direction
constante. Aucun des deux n'est activé par défaut : LTO coûte de la mémoire, et ce que donne PGO
dépend de la machine et demande un run d'entraînement.

D'où viennent les compilateurs, en plus des modules que le script charge : `CHUNK_LLVM_ROOT=<rép>`
pour les builds llvm (`<rép>/bin/clang++`, l'archive de LLVM décompressée, par exemple là où le
module llvm n'a pas de runtime OpenMP) ; sur ARM, `CHUNK_ACFL_ROOT=<préfixe>` pour la famille acfl
(`spack location -i acfl` ; sinon `armclang++` dans le `PATH`, le plus récent
`$CCCWORKDIR/opt/*/acfl-*`, un module acfl). oneTBB pour les cibles TBB des builds std :
`TBBROOT`, `CHUNK_TBB_DIR`, ou le premier construit pour l'architecture du nœud sous
`$CCCWORKDIR` (`tbb-<arch>`, `tbb/<arch>`, `tbb`), `~/opt` (`tbb*`, `oneTBB*`) ou `/opt`
(`tbb*`) ; `CHUNK_WITH_TBB=0` les écarte,
`CHUNK_TBB_TSAN_DIR` est le oneTBB construit avec TSan du build std TSan. Sans modules,
`CHUNK_GXX=<g++>` et `CHUNK_CLANGXX=<clang++>` nomment les compilateurs gnu et llvm.
`CHUNK_SITE=cea` ou `local` remplace la détection du site, `CHUNK_NO_MOLD=1` évite la recherche de
mold par le script, et un `INT64_OPT=` vide écarte les cibles du banc à indice 64 bits.

`compile_all_gnu.sh` accepte en plus `--no-ipa-icf` (`CHUNK_NO_IPA_ICF=ON`). La mémoire de
compilation par job se règle par `CHUNK_MEM_PER_JOB_MB` (3 072 Mo par défaut), et pour les
builds sous sanitizer par `CHUNK_MEM_PER_JOB_MB_SANITIZER` (le double) et
`CHUNK_MEM_PER_JOB_MB_TSAN` (1,5 fois, ceux sous ThreadSanitizer : gcc 16 monte à 4,1 Go sous
TSan, 5,4 Go sous ASan et UBSan, sur le plus lourd des fichiers unity de shrink_bench).

Les jobs de compilation des configurations construites en même temps viennent d'un seul budget,
les cœurs ou ce que la mémoire permet. Avec ninja 1.13 ou plus récent (le ninja avec lequel le
répertoire de build est configuré, son `CMAKE_MAKE_PROGRAM`), les scripts le partagent par un
jobserver GNU make : une configuration qui se termine laisse ses cœurs à celles qui tournent
encore, et la dernière finit sur tout le nœud. Les builds sous sanitizer en font partie aussi :
quand la mémoire limite le run, chacun de leurs jobs de compilation pèse
`CHUNK_MEM_PER_JOB_MB_SANITIZER / CHUNK_MEM_PER_JOB_MB` jetons (`CHUNK_MEM_PER_JOB_MB_TSAN` sous ThreadSanitizer),
arrondi au quart de jeton supérieur (3/2 jetons pour 4 608 Mo contre 3 072), et
`scripts/jobserver_broker.sh` donne à leur ninja un pool à lui, dont chaque jeton en coûte autant
à celui du run (3 du run pour 2 des siens à 3/2). Avec un
ninja plus ancien, chaque configuration
garde la part reçue à son lancement (`cœurs / --jobs`), et les dernières finissent seules sur
cette part. Les scripts prennent le ninja le plus récent du `PATH` qui tourne sur le nœud, avant
celui du module (un `~/.local/bin/ninja` 1.13 plutôt que le 1.11 du module), et, s'il est en 1.13
ou plus, ils y fixent `CHUNK_NINJA`. `CHUNK_NINJA=<ninja>` configure les répertoires de build avec
ce ninja (chaque répertoire qui change de ninja recompile tout une fois : les deux versions ne
relisent pas le `.ninja_log` l'une de l'autre) ; donné à la main, il l'emporte
(`CHUNK_NINJA=<le ninja du module>` garde l'ancien). `CHUNK_JOBSERVER=off` garde les parts fixes.

Ces budgets sont le pire cas de chaque sorte de build, et la plupart des fichiers demandent bien
moins. Quand la mémoire limite le run, `scripts/memory_gate.py` admet les compilateurs selon la
mémoire réellement libre : chacun prend un jeton quel que soit son build, tourne si son pic attendu
tient dans la mémoire libre avec ce que ceux qui tournent ont encore à prendre, et sinon attend
arrêté (`SIGSTOP`) qu'il y ait la place. Le pic attendu est celui mesuré à la dernière compilation
du même objet (`.compile_peaks.json` à la racine des builds), ou dans un build de mêmes
compilateur, type et sanitizer, ou pour une autre variante de la même cible ; un fichier dont on ne
sait rien coûte son budget. Le nombre de compilateurs monte donc au fil des fichiers compilés, et
il est plus haut dès le départ aux runs suivants. Le run se termine par une ligne `[MEM]` : le
plus grand nombre de compilateurs à la fois et la mémoire libre au plus bas.
`CHUNK_MEM_RESERVE_MB` est ce qu'il laisse libre (5 % de la mémoire, entre 1 et 8 Go) ;
`CHUNK_MEM_GATE=off` revient aux seuls budgets, comme sans `python3`.
Avec des pages de 64 Ko (AArch64), le compteur de mémoire du noyau oublie jusqu'à 2 x cœurs pages par
cœur pour chaque processus : le contrôle compte alors les pages elles-mêmes (`smaps_rollup`, une fois
par seconde et par compilateur) et garde ces pics sous des noms à part (`aarch64:<build>`).
Sous Slurm, la limite de mémoire du job compte aussi, et elle peut être bien plus basse que celle du
nœud : demander toute la mémoire (`-M 3027`, en Mo par cœur, sur `gh200-bxi`, où le défaut est 1 600).
Le contrôle réserve à chaque compilateur qui tourne tout ce qu'il doit encore prendre, comme si tous
atteignaient leur pic en même temps. `CHUNK_MEM_GATE_GROWTH=50` (en pourcentage, de 10 à 100, 100
par défaut) en réserve la moitié : plus de compilateurs à la fois, au risque de compilateurs tués
faute de mémoire. Sous 100, la réserve par défaut est un dixième de la mémoire, au plus 64 Go, et
les compilateurs les plus jeunes sont arrêtés quand la mémoire libre passe sous la moitié de cette
réserve.

Le backend de threads std (`CHUNK_THREADS=std`) a ses propres builds : `std-gnu`,
`std-gnu-check` et un build ThreadSanitizer pour `compile_all_gnu.sh`, `std-llvm`,
`std-llvm-check`, un build ThreadSanitizer, `std-oneapi`, `std-nvhpc`, `std-aocc` et `std-acfl`
pour `compile_all.sh`. Ils allongent la
compilation (``--target='omp-*'`` les écarte, ``--target='std-*'`` les construit seuls). Leurs
exécutables de banc le disent dans leur nom, `shrink_bench_std_*` (`shrink_bench_omp_*` dans les
builds OpenMP, `shrink_bench_serial_*` dans les builds série) : aucun n'utilise OpenMP. Le banc
TBB (`shrink_bench_tbb_*`) et `tbb_validation` demandent oneTBB dans ces builds : les scripts
ajoutent `CHUNK_WITH_TBB=ON` quand `TBBROOT` est défini (par le script d'environnement de oneAPI
ou `spack load intel-oneapi-tbb`) ou quand `CHUNK_WITH_TBB=1`, et le disent au début ;
`CHUNK_WITH_TBB=0` écarte TBB. Les builds std sous ThreadSanitizer ne prennent TBB que de
`CHUNK_TBB_TSAN_DIR`, le répertoire du paquet CMake d'un oneTBB compilé avec TSan.

Deux builds gnu couvrent les autres valeurs de `CHUNK_PHASES`, avec quelques exécutables du banc
chacun : `omp-gnu-region-end` (`between`) et `omp-gnu-automatic-phases` (`auto`).
`omp-gnu-debug-region-end` est la première en Debug.

## 8. Variables des outils et des tests

Lues par les outils Python, les scripts de vérification et quelques tests, pas par la bibliothèque.

| variable | défaut | effet |
|---|---|---|
| `CHUNK_BUILD_ROOT` | selon l'outil | où sont les répertoires `cmake-build-<cible>` : défaut de `--build-root` dans `bench_and_test.py` (absente : le répertoire courant), `multi_launch_stress.py` (absente : le dépôt, avec `--builds`) et `thread_speedup.py` (absente : `$CCCWORKDIR/shrink-array` s'il existe, sinon le dépôt) ; `compile_all.sh` y met ses builds (absente : `$CCCWORKDIR/shrink-array`, sinon le dépôt, par `scripts/site_env.sh`). `shrink_gui` l'exporte dans les scripts qu'il soumet |
| `CHUNK_BENCH_EVENTS` | non défini | fichier où les campagnes ajoutent leurs événements, un enregistrement JSON par ligne (défaut de `--events-file`) ; `shrink_gui` le positionne et suit le fichier |
| `CHUNK_POOL_REF_WAIT` | 21 600 | campagnes `--pool` : secondes pendant lesquelles un job attend la référence qu'un autre job génère, avant de sauter ce qui en dépend |
| `CHUNK_POOL_DEAD` | 900 | campagnes `--pool` : secondes sans signe de vie (un par minute) au bout desquelles un job est tenu pour mort, et sa référence n'est plus attendue |
| `CHUNK_POOL_BEAT` | 60 | campagnes `--pool` : secondes entre deux signes de vie d'un job ; à garder bien en dessous de `CHUNK_POOL_DEAD` |
| `CHUNK_POOL_POLL` | 2 | campagnes `--pool` : secondes entre deux regards sur ce que les autres jobs ont fait |
| `CATCH_CRASH_EXE` | non défini | défaut de `--exe` dans `python/catch_crash.py` |
| `CLANG_FORMAT` | non défini | le binaire clang-format que lance `scripts/check_format.py`, avant `clang-format-23` et `clang-format` du PATH (la version 23 est exigée). `ctest` le positionne sur celui que CMake a trouvé |
| `FK_SECONDS` | 2 | durée, en secondes, du stress de `zero_or_value_foreign_key_validation` |
| `READ_RECLAIM_SECONDS`, `READ_RECLAIM_POLLUTE` | 2, 4 | `read_reclaim_validation` : sa durée, en secondes ; les chunks remplis pour chaque tampon rendu, pour qu'il soit réemployé |
| `READ_RECLAIM_DELAY_US`, `READ_RECLAIM_PASS_DELAY_US` | 50, 200 | `read_reclaim_validation` : les délais de ses crochets de test dans une lecture et dans une passe de compression, en microsecondes |
| `BLK_HUGE` | non défini | défini : `blk_allocator_validation` alloue aussi ses blocs au-delà de 2 Gio et 4 Gio (sautés sinon) |
| `CHUNK_TEST_FORCE_DEFER_EVERY`, `CHUNK_TEST_START_GIVEUP_EVERY` | non définis | lus par le pilote des tests de validation (`validation_driver.cpp`), dans les builds avec les crochets de test : une écriture sur N par le chemin différé, un `start()` de compression sur N abandonné comme si sa fenêtre d'écrivains ne s'était jamais ouverte. 0 éteint le crochet, y compris dans un build `CHUNK_FORCE_DEFER_EVERY`. Positionnés par les tests `stress` ; un test qui règle lui-même un crochet les remplace |
| `CHUNK_VALIDATION_CHILD` | non défini | positionné par un test sur les processus fils qu'il lance pour les regarder échouer : le fils désactive son core dump. À ne pas positionner à la main |
