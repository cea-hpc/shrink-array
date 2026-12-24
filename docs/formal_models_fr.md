# Modèles formels des protocoles sans verrou

> English version: [formal_models.md](formal_models.md).

[synchronisation_dekker_fr.md](synchronisation_dekker_fr.md) explique les trois protocoles de la
bibliothèque et argumente leur correction sur le papier. `formal/` contient les mêmes protocoles
sous forme de **modèles réduits** : de petits programmes C11, un par protocole, et d'autres
pour la case d'offset de pattern::Array (section 7) et pour des points plus étroits (les lecteurs
optimistes, la borne d'un balayage, la restitution de la file, le bord commun de deux
remplissages), qui ne gardent
que les atomiques du source avec leurs ordres mémoire exacts, et qu'un vérificateur de modèles --
[GenMC](https://github.com/MPI-SWS/genmc) -- explore exhaustivement sous le modèle mémoire C11
(RC11, et IMM en contre-vérification). Ce document dit ce que sont les modèles, comment les lancer, ce
qu'ils ont prouvé et ce qu'ils ont trouvé.

## 1. Ce qu'un modèle prouve, et ce qu'il ne prouve pas

Un modèle réduit est un programme de quelques threads (jusqu'à 5 écrivains et une passe) et d'un chunk. Le vérificateur énumère
**toutes** les exécutions que le modèle mémoire autorise -- chaque entrelacement, chaque choix
de lecture qu'un processeur faible pourrait faire -- et signale une assertion violée, un accès à
une mémoire libérée ou (avec `--check-liveness`) une boucle d'attente qui ne finit jamais. Là où
les séries de `multi_launch_stress.py` trouvent un défaut une fois sur des milliers de runs, le
vérificateur le trouve à la première exécution qui le montre, en une fraction de seconde, et dit
« aucun » sinon.

Ce que « aucun » veut dire a des limites, listées en section 9 : le modèle est une réduction (la
fidélité est le risque), il est borné (jusqu'à 5 écrivains), et C11 n'a pas de `membarrier()`. Pour
pouvoir se fier à un modèle, il faut le **calibrer** : lui donner les bugs que la
bibliothèque a vraiment eus, sous forme de mutations du modèle, et vérifier que le vérificateur
les refuse tous. La section 4 est cette calibration.

## 2. Lancer les modèles

GenMC a besoin d'une installation de développement de LLVM 19 ou plus et d'un compilateur C++20.
Sous Ubuntu 24.04 :

```shell
sudo apt install llvm-19-dev clang-19 libclang-19-dev libffi-dev g++-14
git clone https://github.com/MPI-SWS/genmc.git && cd genmc
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 \
      -DLLVM_DIR=/usr/lib/llvm-19/lib/cmake/llvm -DClang_DIR=/usr/lib/llvm-19/lib/cmake/clang -B build
cmake --build build -j && export PATH=$PWD/build/bin:/usr/lib/llvm-19/bin:$PATH
```

Sans root, Spack fournit la même chose (`spack install llvm@19 +clang`, puis les lignes `cmake`
ci-dessus contre son préfixe), ou un conteneur de cet Ubuntu (podman, les lignes ci-dessus dedans).
Vérifier le build avec `run_genmc.sh` avant de croire un verdict : un GenMC construit contre LLVM 21
(une installation en bibliothèques par composant, sans RTTI) s'est trompé sur 38 de ses 110
verdicts, mutations acceptées et seqlock C11 refusé, dans tous les modèles. Ensuite, depuis le dépôt :

```shell
formal/run_genmc.sh            # toutes les configurations et mutations, RC11 ou le modèle propre au cas ; sortie 1 sur un verdict inattendu
formal/run_genmc.sh --imm      # la même chose sous IMM, sauf les cas qui nomment leur modèle
genmc --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT formal/writer_compressor.c   # un cas à la main
```

Avec CMake, `ctest -L formal` lance `formal_genmc` (quand `genmc` est sur le PATH ou que
`-DGENMC_EXECUTABLE=` le nomme) et `formal_native_*` : chaque modèle sauf `rank_bound.c`,
compilé comme un programme ordinaire et lancé à répétition (300 fois, moins pour les programmes qui
bouclent eux-mêmes), ce qui prouve que le modèle est un vrai programme et sert d'oracle
faible pour le protocole. Ils sont compilés avec `-UNDEBUG` quel que soit le type de build :
leurs `assert()` sont le test. Rien de `formal/` n'entre dans la bibliothèque ni n'est installé.

## 3. Le modèle du protocole 1 : écrivain contre compresseur

`formal/writer_compressor.c` transcrit les sections 5.1 à 5.3 et 5.6 du document de synchronisation :
NWRITERS écrivains (2 par défaut) écrivent chacun une fois un élément d'un chunk, pendant qu'une
passe de compression marque le chunk, ouvre sa fenêtre, le parcourt et vole son tampon s'il est
tout à zéro. Chaque nom du modèle correspond à un endroit du source, avec le même ordre mémoire :

| modèle | source (`chunk/public/chunk/internal/`) |
|---|---|
| `flag[r]`, `announce_write()`, `end_write()` | `write_compress_sync_policy.h` : `WritingFlag::v`, `announce_write()`, `end_write()` |
| `any_writing_on_marked()`, `any_writing()` | `write_compress_sync_policy.h` : `any_thread_writing_on_marked()`, `any_thread_writing()` |
| `hard_inflight`, `stealing_inflight`, `must_defer_write()`, `is_stealing()` | `compression_manager.h` : `hard_inflight_`, `stealing_inflight_`, `must_defer_write()`, `is_hard_compression_inflight()` |
| `compressor_start()`, `compressor_finish()`, `heavy_barrier()` | `compression_manager_inline.h` : `start()`, `finish()` ; `dekker::heavy_barrier()` |
| `mark`, `steal_mark()`, `steal_marked()`, `steal_unmark()` | `chunk_base.h` : `steal_mark_` et ses trois verbes |
| `values`, `values_load()`, `cas_install()`, `steal()` | `chunk_base.h` : `values`, `values_load()`, `compare_and_swap_gen()` ; `zero_any_chunk.h` : `try_mark_const_and_get_old()` |
| `materialise()`, le parcours, l'écriture d'élément | `zero_any_chunk_inline.h` : `create_value()`, `wait_before_materialise()`, `classify_candidate()` ; `relaxed_element.h` |
| `writer()` | `proxy_base_inline.h` : `write_with_optional_lock_impl()` |

Le modèle vérifie trois propriétés : **P1**, un écrivain n'écrit jamais dans un tampon que la passe a
rendu (le modèle le libère, et GenMC signale tout accès ultérieur) ; **P2**, une écriture qui a
pris le chemin direct est dans le chunk quand tous les threads ont fini, et une écriture différée
est comptée -- une écriture n'est jamais perdue en silence ; **P3**, avec `--check-liveness`,
chaque boucle d'attente se termine.

Le modèle a les deux **formes** de la section 4 du document de synchronisation. `SHAPE_SYMMETRIC`
(le défaut) est ce que le vérificateur peut vérifier : C11 n'a pas de `membarrier()`.
`SHAPE_ASYMMETRIC_NAKED` est la forme asymétrique avec l'écriture simple de l'écrivain et *sans*
`membarrier()` en face : elle doit échouer, et son échec est exactement ce que l'appel système
répare. La réduction de l'asymétrique au symétrique est l'argument de la section 4.2 et du contrat
de `membarrier(2)`, pas un résultat du vérificateur. Les **configurations** sont `INIT_CONSTANT` (le chunk part
comprimé, les écrivains le matérialisent ; le défaut est un tampon tout à zéro, candidat pour la
passe), `BOUNDED_COMPRESSOR_WAIT` (le budget `CHUNK_COMPRESS_MAX_YIELDS` réduit à son effet : un
regard, puis abandon) et `NWRITERS`.

## 4. La calibration

Chaque ligne ci-dessous est un cas de `run_genmc.sh` ; les verdicts sont ceux de GenMC 0.19 sous
RC11 et sous IMM (identiques), et GenMC 0.20 donne les mêmes verdicts et les mêmes nombres
d'exécutions (vérifié le 2026-11-19, avec LLVM 21). « Exécutions » est le nombre d'exécutions
complètes explorées.

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| le protocole du source, marques, départ sur tampon | passe | passe | 21 |
| source, marques, départ sur constante (les écrivains matérialisent) | passe | passe | 26 |
| source, marques, 3 écrivains ; départ sur constante, 3 écrivains | passe | passe | 120 ; 191 |
| source, vivacité, attente **non bornée** du compresseur, départ sur tampon ou constante | passe | passe | 21 ; 26 |
| source, vivacité, départ sur constante, 3 écrivains ; attente bornée (la bibliothèque) | passe | passe | 191 ; 82 |
| source, vivacité, 5 écrivains, départ sur tampon ; sur constante | passe | passe | 3 938 ; 9 637 |
| `MUT_NO_CHECK2` : pas de regard sur la porte après l'annonce | échoue | écriture perdue | -- |
| `SHAPE_ASYMMETRIC_NAKED` : forme asymétrique sans `membarrier()` | échoue | accès à une mémoire libérée | -- |
| `MUT_NO_FENCE_COMPRESSOR` : le compresseur annonce sans sa barrière | échoue | accès à une mémoire libérée | -- |
| `MUT_WAIT_ON_HARD` : la matérialisation attend sur `hard_inflight_` (le triangle du 5.3) | échoue | violation de vivacité | 5 |
| `MUT_RELAXED_MARK` : la marque relaxed au lieu de release/acquire (5.3) | échoue | accès à une mémoire libérée | 8 |
| `MUT_MATERIALISE_WAIT_UNDER_FLAG` : l'attente de matérialisation d'avant **F2**, attente non bornée du compresseur | échoue | **violation de vivacité** | 4 |
| la même avec l'attente bornée de la bibliothèque : sûre, un arrêt seulement | passe | passe | 116 |

Toutes les mutations sont refusées, et le protocole du source passe dans toutes ses
configurations. Les deux dernières lignes sont le comportement que ce travail a changé dans le
source (section 8, F2) : la bibliothèque d'avant est refusée, la bibliothèque d'aujourd'hui passe. Le verdict sur `MUT_RELAXED_MARK` mérite un mot : la section 5.3 dit que
la marque « a besoin de sa propre paire release/acquire » et qu'une lecture relaxed a été
« confirmée par TSan » -- TSan ne modélise pas les barrières, cette confirmation seule aurait pu
être un artefact du build symétrique. Le vérificateur tranche : l'acquire est *indispensable*, et la
trace montre comment. Un écrivain lit la marque à zéro **après** `steal_unmark()` ; avec une
lecture relaxed, rien ne l'ordonne après le CAS de la passe, donc son `values_load()` peut rendre
l'ancien tampon -- celui que la passe vient de rendre -- et l'écriture tombe dans une mémoire
libérée. L'acquire s'apparie avec le release de `steal_unmark()` et emporte le CAS avec lui.

**La borne du balayage (`formal/rank_bound.c`).** Le compresseur balaie les drapeaux d'écrivains
au-dessous du plus grand rang vu, et un thread peut prendre entre-temps un rang plus élevé ; le nombre
d'écrivains de `writer_compressor.c` est fixe, il ne peut donc pas le voir. La borne doit être lue après
la barrière lourde : lue avant, comme le faisait la bibliothèque, le drapeau du nouveau rang peut
échapper au balayage alors que cet écrivain manque la marque (`MUT_BOUND_BEFORE_BARRIER`).

## 5. Le modèle du protocole 2 : compresseur contre flush

`formal/compressor_flush.c` ajoute la section 5.4 par-dessus le protocole 1. NWRITERS écrivains (1
par défaut, jusqu'à 3 vérifiés) écrivent chacun une fois un élément -- **différé** quand le regard
n° 2 voit la marque de la passe, direct sinon -- et un écrivain qui a différé vide ensuite son
propre rang, comme la bibliothèque le fait au-delà du seuil d'arriéré : `announce_flush()`
(incrément seq_cst, barrière), l'attente des voleurs sur `stealing_inflight_`, puis l'application
exactement comme `lbd_equal_asynch` le fait : une écriture **simple** (« les flushes excluent les
voleurs » ; la bibliothèque la fait relâchée pour les types d'éléments de `relaxed_element.h`, que
d'autres écrivains peuvent lire), la confirmation après écriture, la boucle de reprise. La passe a ses deux regards sur
les flushs, la sortie anticipée après `hard_inflight_++` et le second regard après
`stealing_inflight_++`. Une quatrième propriété rejoint les trois du protocole 1 : **P4**,
l'écriture simple de l'application n'est jamais en course avec le parcours de la passe (la détection de
courses de GenMC).

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| source, 1 écrivain ; 2 écrivains ; 3 écrivains (vivacité vérifiée) | passe | passe | 12 ; 403 ; 25 810 |
| `MUT_NO_SECOND_LOOK` : le bug du 5.4 (1 et 2 écrivains) | échoue | **course** ; avec la détection de courses coupée, l'**application perdue** elle-même | 1 |
| `MUT_NO_SECOND_LOOK` + `MUT_NO_POSTCHECK` | échoue | application perdue | 1 |
| `MUT_FLUSH_NO_DRAIN` : le flush applique sans attendre la fin des voleurs | échoue | application perdue | 1 |
| `MUT_NO_FIRST_LOOK` : la sortie anticipée retirée (1 et 2 écrivains) | passe | passe | 10 ; 357 |
| `MUT_NO_POSTCHECK` : la confirmation après écriture retirée (1 et 2 écrivains) | passe | passe | 12 ; 403 |

La table montre trois choses. Le **second regard** est la paire : sans lui le premier
contre-exemple du vérificateur est le bug de l'historique, ligne pour ligne -- l'écrivain diffère
sur la marque ; le flush annonce, trouve `stealing_inflight_` à zéro (la passe est garée),
applique l'écriture, sa confirmation après écriture passe ; la passe ouvre alors sa fenêtre, entre en vol,
parcourt les zéros d'avant l'application, remet le chunk sur la constante par CAS et rend le tampon ;
l'écriture appliquée a disparu. Le **premier regard** « ne s'apparie avec rien », comme le dit la
section 5.4 : le retirer ne change aucun verdict, c'est une optimisation. La **confirmation après
écriture** est une seconde ligne de défense, pas l'exclusion : avec le second regard en place elle
ne sert jamais, et sans le second regard elle ne sauve pas l'écriture (le CAS de la passe peut
tomber après la lecture de la confirmation).

## 6. Le modèle du protocole 3 : lecteurs contre réemploi des tampons

`formal/reader_reclaim.c` transcrit la section 5.5 (`internal/read_reclaim.h`). Un chunk tenant un
tampon tout à zéro ; NREADERS lecteurs (2 par défaut, 3 vérifiés) faisant chacun NREADS lectures
pures (1 par défaut ; 2 et 3 exercent la règle « attendre que la séquence bouge, pas qu'elle soit
paire »), à travers l'annonce que font toujours les balayages du compresseur, et les lectures
simples dans un build sans lectures optimistes (section 6.1) : l'écriture impaire d'entrée et sa
barrière, `values_load()`, la lecture de l'élément, l'écriture paire de sortie (release).
Une passe lancée en région vole le tampon (CAS vers la constante), attend la période de grâce
comme `PassScope` -- barrière lourde, puis chaque slot, les impairs jusqu'à ce qu'ils bougent,
puis le compteur de débordement -- et recycle le bloc, modélisé par une écriture de poison (la
valeur qu'un autre chunk y mettrait) suivie du `free`. `OVERFLOW_READER` envoie un lecteur sur le
chemin du compteur partagé d'un programme qui a plus de threads lecteurs que
`CHUNK_READ_RECLAIM_SLOTS`. `SLOT_HANDOFF` modélise les slots rendus : chaque lecteur prend le
plus petit slot libre parmi `NSLOTS`, relève la marque haute que la passe parcourt, et rend le slot
en se terminant, pour qu'un autre reprenne son numéro de séquence ; celui qui n'en trouve pas passe
par le débordement. La boucle bornée sur la marque tient lieu de celle de la bibliothèque : écrite
sans borne, GenMC signale une violation de vivacité sur une itération qui sort. Les propriétés : un lecteur ne déréférence jamais un tampon libéré, ne
lit jamais une valeur que le chunk n'a jamais tenue, et la période de grâce se termine.

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| source, 2 lecteurs ; 3 lecteurs ; une lecture chacun, vivacité vérifiée | passe | passe | 25 ; 125 |
| source, 2 lectures par lecteur ; 3 lectures ; 3 lecteurs × 2 lectures | passe | passe | 225 ; 1 089 ; 3 375 |
| source, lecteur en débordement ; avec 2 lectures | passe | passe | 15 ; 90 |
| `SLOT_HANDOFF` : 2 lecteurs, 1 slot ; 2 lectures ; 3 lecteurs, 2 slots | passe | passe | 68 ; 316 ; 8 868 |
| `MUT_ENTER_RELAXED`, 2 lectures : l'écriture impaire d'entrée telle qu'elle était -- **F3** | échoue | **accès à une mémoire libérée** | 19 |
| `MUT_ENTER_RELAXED`, 1 lecture : le trou demande des lectures enchaînées | passe | passe | 25 |
| `MUT_WAIT_FOR_EVEN`, 2 lectures (l'issue de F3 côté passe, non retenue) | passe | passe | 169 |
| `MUT_NO_GRACE` : la passe libère sans attendre | échoue | accès à une mémoire libérée | -- |
| `MUT_NO_HEAVY_BARRIER` : la passe lit les slots sans sa barrière | échoue | accès à une mémoire libérée | -- |
| `MUT_LEAVE_RELAXED` : l'écriture paire de sortie relaxed au lieu de release | échoue | accès à une mémoire libérée | -- |
| `SHAPE_ASYMMETRIC_NAKED` : le lecteur sans sa barrière (pas de `membarrier()`) | échoue | accès à une mémoire libérée | -- |
| `MUT_OVERFLOW_NO_FENCE` : l'annonce de débordement telle qu'elle était -- **F4** | échoue | accès à une mémoire libérée | -- |
| `MUT_HANDOFF_RELAXED` : le slot rendu et repris en relaxed (`--disable-ipr`) | échoue | accès à une mémoire libérée | -- |
| `MUT_MARK_AFTER_ANNOUNCE` : la marque haute relevée après la barrière d'annonce | échoue | accès à une mémoire libérée | -- |

Le protocole tient, toutes les mutations sont refusées, et les deux lignes marquées F3 et F4 sont
la bibliothèque telle qu'elle était avant ce travail (section 8) : refusée telle qu'elle était,
acceptée telle qu'elle est.

### 6.1 Les lecteurs optimistes (`formal/optimistic_read.c`)

Le même protocole avec le lecteur de `chunk_config::optimistic_reads` (section 5.5 de
[synchronisation_dekker_fr.md](synchronisation_dekker_fr.md)) : il n'annonce rien, charge
l'époque, `values` et l'élément (NELEMS = 1, ou un bloc de 2 et son repli), et revérifie l'époque à
une adresse qui dépend de la valeur. La passe vole le tampon, incrémente l'époque, et réemploie le
bloc aussitôt -- des stores de poison, par son propre thread ou, avec `RECYCLER_THREAD`, par un
autre à qui le bloc est passé par un drapeau. Le bloc n'est jamais libéré : c'est la prémisse du
protocole. La propriété : une lecture que la revérification accepte ne rend jamais le poison.
Chaque cas nomme son modèle mémoire : l'argument est celui du matériel, le verdict doit donc
différer entre eux -- correct sous ARMv8 et TSO, refusé sous RC11 et IMM, ce qui calibre que le
modèle voit la différence. GenMC 0.20, 2026-11-25 (sur la branche exp/optimistic-read, le même
protocole) :

| cas | ARMv8 | TSO | RC11 | IMM |
|---|---|---|---|---|
| source : 1 élément ; un bloc de 2 ; 2 lecteurs x 2 lectures ; le bloc réemployé par un autre thread | passe | passe | échoue (bloc de 2) | échoue (bloc de 2, avec ou sans barrière release dans la passe) |
| `ENTRY_DEP` : l'époque en relaxed, `values` à une adresse qui en dépend (l'entrée sous clang) | passe | passe | -- | -- |
| `MUT_ENTRY_NO_DEP` : `values` en relaxed sans la dépendance | échoue | passe (TSO garde l'ordre des chargements) | -- | -- |
| `MUT_NO_RECHECK` ; `MUT_BUMP_AFTER_RELEASE` | échoue | échoue | -- | -- |
| `MUT_RECHECK_UNORDERED` ; `MUT_ENTER_RELAXED` | échoue | passe (TSO) | -- | -- |
| `MUT_FOLD_FIRST_ONLY` : la dépendance du bloc sur l'élément 0 seul | échoue | -- | -- | -- |
| `SHAPE_FENCE` (une barrière acquire avant la revérification) seule ; avec `PASS_RELEASE_FENCE` (le seqlock C11) | -- | passe, le bloc réemployé par un autre thread aussi | échoue ; passe | -- ; passe |
| le seqlock C11, le bloc réemployé par un autre thread | -- | -- | échoue (ses stores ont aussi besoin d'un release) | -- |

`SHAPE_FENCE` sous TSO est la forme des lectures de bloc sur x86 (`read_reclaim::fold_block` y est
faux) : il passe, le bloc réemployé par le thread de la passe (8 exécutions) ou par un autre (13),
GenMC 0.20 construit contre LLVM 19, 2026-11-27, tous les autres verdicts de `run_genmc.sh` conformes
(110 cas). Son build natif (`formal/CMakeLists.txt`) tourne à chaque push, sur x86 et AArch64
(`ctest -L formal`, ci.yml) ; le job `genmc` de ci.yml lance aussi `run_genmc.sh`.

## 7. Le modèle du protocole 4 : lecteurs d'un motif contre réécritures de la case d'offset

`formal/motif_offset.c` transcrit la section 6 de [algo_pattern_fr.md](algo_pattern_fr.md). Un chunk de
`pattern::Array` compressé vers un **motif** pointe sur un motif partagé, enregistré, et garde son
**offset** dans sa case de seconde valeur : l'élément `j` vaut `motif[j] + offset`, deux mots, le
pointeur et la case, lus l'un après l'autre. La case est réécrite par une passe de compression,
avant qu'elle ne bascule le pointeur : vers le nouvel offset quand la passe compresse le chunk
vers un motif, vers la seconde valeur de `zero_any` -- ou remise à 0 -- quand elle le compresse
vers une constante. Le modèle a un chunk de deux éléments au motif A plus 10 ; NREADERS lecteurs
(1, 2 et 3 vérifiés) lisant chacun l'élément 1 NREADS fois (jusqu'à 3) sous une `ReadSection`,
comme `element_at(offset, slot)` ; un écrivain qui matérialise le chunk depuis son motif et écrit
les deux éléments ; une passe qui compresse le tampon vers sa CIBLE -- un autre motif, le même
motif (le pointeur revient : un ABA), la première ou la seconde constante -- par l'écriture de la
case puis le CAS, puis attend la période de grâce et recycle le tampon ; une passe vers un motif
attend d'abord les lecteurs. `TWO_PASSES` ajoute un second cycle (section 8.9) : la première passe
rend le chunk égal à la seconde constante, l'écrivain le rematérialise et laisse le motif A plus
20, et une seconde passe, sur son propre thread, le remet sur A pendant que la première est
peut-être encore dans sa période de grâce. L'écrivain et la passe ne
travaillent jamais en même temps sur le chunk : c'est le protocole 1, supposé acquis (la passe
attend la marque de l'écrivain). La propriété : un lecteur rend une valeur que l'élément 1 a tenue
à un moment, et n'accède jamais à la case en course avec une écriture non atomique ; les sections
de lecture et la libération du tampon sont vérifiées comme en section 6.

| modèle | source (`chunk/public/chunk/`) |
|---|---|
| `values`, `slot` | `internal/chunk_base.h` `ChunkBase::values_` ; la `SecondValueRef<T>::slot` du chunk |
| `read_element()` | `internal/chunk_base_inline.h` `element_at_unguarded(offset, slot)`, `read_block()`, `read_block_or_constant()` ; `internal/proxy_base_inline.h` `read_values_at()` ; `pattern_chunk.h` `Chunk::motif_offset()` |
| `writer()` | `internal/zero_any_chunk_inline.h` `create_value()`, la branche motif |
| `pass()`, un motif | `internal/pattern_chunk_inline.h` `block_clear_motif()` ; sa première `wait_for_readers()` : `compress_motif_candidates()`, `compress_to_motif()` (dans un `PassScope`) |
| `pass()`, une constante | `internal/second_value_chunk_base_inline.h` `block_clear_common()` (`reset_release()`) ; `internal/zero_any_chunk_inline.h` `find_or_register_second_value_release()` |

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| source : un autre motif ; le même motif ; première constante ; seconde constante | passe | passe | 15 ; 15 ; 23 ; 23 |
| source, 3 lectures ; 2 lecteurs × 2 lectures ; 3 lecteurs | passe | passe | 506 ; 12 544 ; 3 375 |
| source, `TWO_PASSES` ; avec 2 lecteurs | passe | passe | 121 ; 14 285 |
| `MUT_NO_RECHECK` : le lecteur tel que l'étape 2 l'a laissé -- **F5**, première constante ; seconde constante | échoue | **violation de sûreté** (une valeur que le chunk n'a jamais tenue) | 2 |
| `MUT_NO_RECHECK`, un autre motif (la première exécution de F5) : l'attente de la passe motif le couvre désormais | passe | passe | 11 |
| `MUT_NO_RECHECK`, le même motif : la case tient alors l'offset du nouvel état | passe | passe | 11 |
| `MUT_SLOT_STORE_PLAIN` : l'écriture de la passe comme `reset()` et `set_from_array()` de `zero_any` -- **F5** | échoue | **course non atomique** | -- |
| `MUT_SLOT_LOAD_RELAXED` : la relecture avec une lecture relaxed de la case ; seconde constante ; `TWO_PASSES` | échoue | violation de sûreté | 17 ; 85 |
| `MUT_SLOT_STORE_RELAXED` : l'écriture de la case par la passe en relaxed ; seconde constante | échoue | violation de sûreté | 17 |
| `MUT_CAS_BEFORE_SLOT` : le pointeur basculé avant la réécriture de la case | échoue | violation de sûreté | 6 |
| `MUT_NO_MOTIF_WAIT`, `TWO_PASSES` : la passe motif sans sa première attente -- **F8** | échoue | **violation de sûreté** (5 + 30 = 35) | 111 |
| `MUT_NO_GRACE` : le tampon libéré sans période de grâce (calibration) | échoue | accès à une mémoire libérée | 4 |

Les mêmes verdicts sous IMM. L'argument de la note de conception contre ce danger ne tenait pas
(section 8.6) : le modèle l'a trouvé en deux exécutions, et le source a été corrigé avant que la
variante ne soit annoncée.

## 8. Constats

### 8.1 F1 : la porte du build sans marques lisait `hard_inflight_` en relaxed (clos : le build a été retiré)

Le build `SHRINK_SMALL_CHUNK` -- chunks de 8 octets, pas de marque par chunk, une porte globale --
avait `CompressionManager::must_defer_write()` égal à `hard_inflight_.load(relaxed) > 0`. Le
vérificateur, sur la configuration de ce build dans le modèle, a trouvé cette exécution : la passe va jusqu'au bout -- marque, `start()`, parcours,
CAS de `values` vers la constante, tampon rendu, `finish()` -- et c'est seulement ensuite que le
regard n° 2 de l'écrivain lit `hard_inflight_`, revenu à zéro. L'écrivain continue ; son
`values_load()` (acquire) n'est pas ordonné après le CAS de la passe, puisque rien ne s'est
synchronisé avec lui, et rend l'**ancien** pointeur : l'écriture part dans le tampon rendu. Les
barrières symétriques ne sont pas en cause : elles promettent seulement que l'écrivain voit
l'incrément *ou une valeur plus tardive* du compteur, et le décrément est une valeur plus tardive.
La marque par chunk n'a pas ce trou parce que `steal_unmark()` est une écriture release et
`steal_marked()` une lecture acquire. Sur AArch64 le `ldr` relaxed du compteur peut être servi
après un `ldar` ultérieur de `values` ; sur x86 les deux lectures restent dans l'ordre et le trou
est fermé par le matériel.

Le correctif tenait en un mot, `memory_order_acquire` sur cette lecture, et le vérificateur
l'acceptait à 2 et 3 écrivains. Le build a ensuite été **retiré** (CHANGELOG, *Removed*) : une
macro `-D` qu'aucun test ni script de build n'utilisait, qui faisait échouer ses propres tests, et un
second protocole d'écriture à garder correct. Tout build parallèle a désormais les marques
(`chunk_config::use_chunk_steal_mark`), et la configuration du build retiré a quitté le modèle
avec lui : cette section est le compte rendu du constat, et la section 5.3 de
`synchronisation_dekker_fr.md` en garde une ligne.

### 8.2 F2 : un écrivain qui matérialise et un compresseur garé s'attendaient (corrigé)

Le commentaire de `wait_before_materialise()` disait qu'elle « est un no-op en pratique : un
écrivain du chemin rapide n'arrive jamais ici avec le chunk marqué (la porte l'a arrêté) ». Le
modèle montre la fenêtre que la phrase oubliait : la marque peut arriver **entre** le regard n° 2 et
`wait_before_materialise()`. Un écrivain passe le regard n° 2 sur un chunk comprimé, trouve
`values` à la constante et entre dans `create_value()` ; la passe marque le chunk et se gare dans
`start()`, à attendre les drapeaux qui pointent vers un chunk marqué -- celui de cet écrivain.
L'écrivain tourne sur la marque, le compresseur sur le drapeau. Dans la bibliothèque l'attente du
compresseur est bornée (`CHUNK_COMPRESS_MAX_YIELDS`, 10 000 yields de 1 000 pauses) : pas un
interblocage, mais un arrêt des deux threads pendant tout ce budget, après quoi la passe est
abandonnée (le compteur de porte des abandons sur attente trop longue, dans le rapport
`CHUNK_STATS`, les compte). Il faut un chunk à une constante tout en étant dans une liste de
candidats -- le cas contre lequel `classify_candidate()` se prémunit avec `is_not_first_value()` -- donc c'est
rare, pas impossible.

Le correctif découle du protocole lui-même : un écrivain du chemin rapide tient son drapeau et a
passé le regard n° 2, donc une marque qu'il voit maintenant appartient à un compresseur
**garé** sur ce drapeau ; rien ne peut voler le chunk avant `end_write()`, et l'attente ne
protège rien. `wait_before_materialise()` prend désormais le rang de l'appelant et rend la main
aussitôt quand le drapeau de ce rang est sur le chunk (`WriteCompressSyncPolicy::is_thread_writing_on()`,
une lecture relaxed du drapeau du thread lui-même). Les appelants sans drapeau -- `alloc_chunk()`,
le point d'entrée de préallocation utilisable depuis une région parallèle, et l'application d'un flush --
gardent l'attente, que le modèle ne couvre pas (protocole 2). Avec le correctif, le vérificateur
prouve sûreté et vivacité même avec une attente **non bornée** du compresseur (26 et 191
exécutions) ; `MUT_MATERIALISE_WAIT_UNDER_FLAG` est l'attente telle qu'elle était.

### 8.3 Ce que le vérificateur a confirmé

Les règles de la section 6 du document de synchronisation tiennent dans le modèle : les deux
compteurs doivent rester deux (`MUT_WAIT_ON_HARD` est le triangle, trouvé comme violation de
vivacité en 5 exécutions) ; la barrière du compresseur et le regard de l'écrivain après son
annonce sont chacun indispensables ; la forme asymétrique n'est pas sûre sans `membarrier()` ; et le
protocole tel que livré est correct, avec les marques par chunk, à 2 et 3 écrivains, que le chunk
parte comprimé ou matérialisé.

### 8.4 F3 : lectures enchaînées et la release sequence de C++20 (corrigé)

Ayant vu un slot impair, la passe attend qu'il **bouge**, à dessein : attendre qu'il soit pair
bloquerait derrière un lecteur dont les lectures se suivent. La valeur qu'elle lit alors peut être
l'**entrée impaire de la lecture suivante**, une écriture relaxed. En C++20, une écriture release
suivie d'une écriture relaxed du même thread ne forme pas de release sequence (P0982R1 a retiré ce
cas), donc lire l'entrée impaire ne synchronisait avec rien : dans le modèle, la lecture d'élément
précédente et le `free` de la passe n'étaient pas ordonnés, et GenMC signale l'accès
(`MUT_ENTER_RELAXED` à 2 lectures ; à 1 lecture il n'y a pas d'entrée suivante et le trou n'existe
pas). Le raisonnement de `read_reclaim.h` -- le release de sortie « permet au récupérateur de se
fier à une valeur paire » -- était juste pour une valeur paire et muet sur une impaire.

Sur les mappings où la bibliothèque tourne, le trou était refermé de toute façon : sur AArch64
l'écriture de sortie est un `stlr`, celle d'entrée un `str` ultérieur à la même adresse, et qui
observe la seconde observe la première et tout ce que le release a ordonné avant elle ; sur x86
toute écriture est un release. Le code était donc juste sur toutes les cibles de shrink-array, et
faux au regard du standard. Deux façons de le rendre juste au regard du standard, toutes deux
acceptées par le vérificateur : l'écriture impaire d'entrée en release au lieu de relaxed -- un
`stlr` au lieu d'un `str` sur le chemin de lecture d'AArch64 -- ou `MUT_WAIT_FOR_EVEN`, la passe
attendant une valeur paire, gratuit sur le chemin de lecture, mais c'est le blocage que la conception
a refusé. La première a été mesurée sur Grace avec `examples/access_cost`, deux builds du même arbre
alternés sur 5 tours × 5 répétitions (les temps du vector, même code des deux côtés, à 0,6 % près) :
à 1 thread `read-varied` +1,9 % pour une dispersion de 2-3 %, `read-constant` +0,6 %, `read-random`
+0,0 %, les écritures dans leur dispersion ; à 64 threads rien de mesurable. **Appliqué** : l'écriture
d'entrée est release, la bibliothèque est juste au regard du standard pour au plus deux pour cent
sur le pire cas de lecture, et `MUT_ENTER_RELAXED` est l'écriture telle qu'elle était.

### 8.5 F4 : le lecteur en débordement annonçait sans sa barrière (corrigé)

Un lecteur au-delà de `CHUNK_READ_RECLAIM_SLOTS` annonce par `g_overflow_readers.fetch_add(seq_cst)`
puis charge `values` ; la passe, après sa barrière, charge le compteur en acquire. Un RMW seq_cst
suivi d'une lecture acquire n'est pas une annonce Dekker en C11 : rien ne met le RMW et la barrière
de la passe dans un ordre unique avec les deux lectures, et le vérificateur trouve l'exécution de
store buffering -- le lecteur charge l'ancien tampon pendant que la passe lit le compteur à zéro et
le libère. Sur AArch64 un `ldaddal` retient un `ldar` ultérieur derrière lui et sur x86 un RMW
verrouillé est une barrière complète, donc, comme F3, le trou est celui du standard ; contrairement
à F3 le correctif est gratuit : `announce_fence()` après l'incrément, comme sur le chemin des
slots (une barrière `seq_cst` avec les lectures optimistes ; sans elles, une barrière de compilateur
sous `membarrier()`, une barrière sinon), sur un chemin qu'un programme
n'emprunte qu'avec plus d'un millier de threads lecteurs. Appliqué ; `MUT_OVERFLOW_NO_FENCE` est la
ligne telle qu'elle était.

### 8.6 F5 : un lecteur de motif pouvait ajouter à son motif la case d'un autre état (corrigé avant publication)

Un lecteur d'un chunk motif de `pattern::Array` lit le pointeur des valeurs -- le motif A -- puis
l'offset dans la case. Entre les deux lectures, un écrivain peut matérialiser le chunk (un tampon
rempli depuis A et l'offset, la case intacte) et y écrire, et une passe peut recompresser le
tampon : elle réécrit d'abord la case -- l'offset d'un autre motif B, ou la seconde valeur d'une
constante -- puis bascule le pointeur. Le lecteur rend alors `A[j]` plus la nouvelle valeur de la
case : une valeur que le chunk n'a jamais tenue. Le vérificateur l'a trouvé en deux exécutions (le
lecteur lit A, puis l'offset 20 de la passe, et rend 5 + 20 = 25 là où le chunk a tenu 15, puis
27). La note de conception de `pattern::Array` (sa section 6, aujourd'hui la section 6 de [algo_pattern_fr.md](algo_pattern_fr.md)) écartait ce danger : la case « n'est réécrite que dans
cette passe, après cette attente ». Ce n'est pas le cas -- la période de grâce de `PassScope`
protège le tampon que la passe libère, après le CAS, pas la case qu'elle réécrit avant. Un second
défaut venait avec : pour les deux constantes, la passe réécrit la case par
`SecondValueRef::reset()` et `set_from_array()`, des écritures ordinaires, pendant que le lecteur
la lit par un `atomic_ref` : une course de données, un comportement indéfini quel que soit l'usage
de la valeur (`MUT_SLOT_STORE_PLAIN`).

La correction, acceptée par le vérificateur pour toutes les cibles, jusqu'à 3 lecteurs et 3
lectures : le lecteur lit la case en **acquire** puis relit le pointeur des valeurs ; inchangé,
l'offset est celui de l'état que les deux lectures encadrent, et la valeur est
`motif[j] + offset` ; changé, il recommence (`Chunk::motif_offset()`, utilisée par
`element_at_unguarded(offset, slot)`, `read_block()`, `read_block_or_constant()` et
`read_values_at()`). Les écritures de la case par la passe sont des écritures atomiques
**release** pour un membre à état motif (`reset_release()`, `set_from_array_release()`, et
l'écriture de `block_clear_motif()`, déjà release) ; elles s'apparient à la lecture acquire du
lecteur et portent ce que la passe a vu du tampon matérialisé, si bien qu'un lecteur qui voit la
nouvelle case ne peut plus revoir l'ancien pointeur de motif (`MUT_SLOT_LOAD_RELAXED`,
`MUT_SLOT_STORE_RELAXED`). L'ABA direct -- la passe qui recompresse vers le même motif -- est sans
danger, avec ou sans relecture : le pointeur et la case décrivent alors ensemble le nouvel état.
Un ABA qui passe par un autre état ne l'est pas : section 8.9. La case
d'abord, le pointeur ensuite (section 6 de la note) reste indispensable (`MUT_CAS_BEFORE_SLOT`).

Coût : sur le chemin de lecture d'un chunk motif seulement, une lecture acquire au lieu d'une
relaxed et une seconde lecture du pointeur des valeurs, dans la ligne de cache que la première a
amenée ; le code de `zero_any` est intact (`if constexpr` sur l'état motif ; le code machine de
ses bibliothèques, exemples et programmes de validation comparé fonction par fonction). La
matérialisation lit la case une fois, en relaxed : `wait_before_materialise()` tient la passe à
l'écart du chunk (protocole 1), la case y est donc stable.

### 8.7 F6 : un chunk rendu constant pendant la restitution d'une passe n'était jamais mis en file (corrigé)

Le modèle est `formal/queue_handback.c` ; il ne vérifie aucun ordre mémoire, mais un protocole :
le drapeau « en file » d'un chunk (`candidate_flags`) et la marque de la
passe. Une passe restitue chaque candidat par `steal_unmark()`, puis remet son drapeau (la fin de
`make_block_compression()` ; l'ordre est gardé exprès : une fois le drapeau baissé, une autre passe
peut mettre le chunk en file et le marquer, et une levée de marque tardive effacerait sa
réservation). Elle le remettait à 0. Entre les deux, un écrivain trouve la marque baissée et écrit
en direct ; si son écriture fait passer le dernier élément à la constante, la CAS 0 -> 1 du
marquage trouvait le drapeau encore levé et renonçait, puis la remise à 0 retirait le chunk de
toutes les listes. Un chunk constant restait matérialisé jusqu'à sa prochaine écriture. Aucune
valeur n'était fausse : le coût était de la mémoire, et le décompte de fin de run, qui classe un
chunk écrit sur son contenu, ne le voyait pas. La fenêtre dépassait la dernière boucle : un chunk
que la passe comprime est démarqué juste après son effacement.

Le correctif (`chunk/internal/queue_flag.h`) : dès que la passe a parcouru un candidat, et tant
que sa marque tient encore les écrivains à l'écart, le drapeau du candidat passe de 1 à 2,
« restitué » (`queue_flag::hand_back`, dans le parcours même, avant que le parcours lève la marque d'un
chunk qu'il écarte, dans les trois variantes) ; un écrivain dont le marquage trouve 2 le change
en 3, « écrit entre-temps », au lieu de renoncer (`queue_flag::try_queue`, à chaque site
d'écrivain : `queue_as_candidate()`, sa forme asynchrone, les écritures par plage qui y
passent) ; la passe remet ensuite 2 -> 0 par CAS et, sur un 3, remet elle-même le chunk dans la
liste de son rang (`queue_flag::release`). Dans les passes de `zero`, `zero_or_value` et
`zero_any` (avec la validation des motifs de `pattern`), builds threadés ; le build série n'a pas
de passe concurrente. 2 et 3 n'existent qu'à l'intérieur d'une passe : en dehors, le drapeau vaut
0 ou 1 et « 1 <=> en liste » tient. Coût : sur le chemin d'un écrivain, une comparaison de plus,
sur le marquage refusé seulement ; dans la passe, un échange et une CAS par candidat au lieu d'une
écriture. Les builds check vérifient le protocole (`hand_back` sur un drapeau à 1, `release` sur
2 ou 3).

Le modèle a un chunk de deux éléments, 0 et 7, candidat d'une passe ; W écrit 0 à la place du 7
(différé tant que la marque est levée, puis rejoué) ; avec `-DWITH_W2`, un second écrivain range
une valeur quelconque dans l'autre élément, la vérification d'exclusion (la passe ne doit ni la
perdre ni la laisser atteindre un tampon rendu). La propriété Q1 : un chunk matérialisé dont le
contenu est constant est en liste ; Q2 : le drapeau est levé exactement quand le chunk est en
liste, une fois.

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| source : le drapeau restitué | succès | succès | 7 |
| source, avec W2 | succès | succès | 28 |
| `MUT_OLD_HANDBACK` : `steal_unmark()`, puis la remise à 0 du drapeau -- **F6**, avant | échec | **violation de sûreté** (Q1) | -- |
| `MUT_HANDBACK_AFTER_UNMARK` : le drapeau mis à 2 après la baisse de la marque | échec | violation de sûreté | -- |
| `MUT_WRITER_IGNORES_2` : l'écrivain renonce sur un 2 comme sur un 1 | échec | violation de sûreté | -- |

Les mêmes verdicts sous IMM. `zero_any` (et `pattern`) restituait d'abord les drapeaux après tous
les parcours, alors que son parcours levait déjà la marque d'un candidat écarté : pour ceux-là,
l'ordre de `MUT_HANDBACK_AFTER_UNMARK`, et la fenêtre de F6 rouverte. Il restitue désormais chacun
dans le parcours, comme `zero`. Dans la bibliothèque, le mode `remark` de `read_reclaim_validation`
(des passes avec un délai dans la fenêtre de restitution, des écrivains sur les mêmes chunks) est
passé par la nouvelle branche -- une écriture notée sur un drapeau restitué, le chunk remis en
file par sa passe -- 267 536 fois pour `zero_any` et 1 849 pour `zero_or_value` en 8 s à 4
threads, autant de mises en file que l'ancien code perdait.

Mesuré avant le correctif : l'audit des builds check (« never queued for compression ») comptait
d'abord 34 à 140 chunks de ce genre par run de `shrink_bench`, à 1 thread aussi -- ce que F6 ne
peut pas être : ils venaient d'un autre trou, les tranches partielles de `fill_range_mt()` sur
`std::complex<double>` (corrigé, voir CHANGELOG.md). Avec ce correctif et celui de F7 (section
8.8), l'audit n'en comptait aucun sur Milan jusqu'à 128 threads (`zero_any` en géométrie 256,
1024 et dynamique, trois graines chacune) : F6 était réel mais rare dans ce bench.

**Deux passes : l'ordre de la restitution.** `queue_flag::release_candidates()` (la restitution
des trois variantes depuis qu'elles la partagent) rend à chaque candidat sa marque **avant** son
drapeau. Tant que le drapeau n'est pas libre, le chunk n'est dans aucune autre liste, aucune autre
passe n'a pu le marquer, et la baisse de la marque ne retire que la réclamation de cette passe. Le
modèle à une passe ne pouvait pas dire si cet ordre compte : il n'y a pas d'autre réclamation à
effacer, et l'ordre inverse passe. `-DTWO_PASSES` en donne une : quand l'écriture de W met le chunk
en file (dans la liste de son propre rang), le thread de W lance la passe B dessus, comme le fait
le déclenchement en boucle. Le modèle fait aussi ce que fait la source là où la première version
prenait un raccourci : un candidat que le parcours écarte voit sa marque baissée dans le parcours,
et la boucle de restitution baisse à nouveau celle de chaque candidat -- la baisse redondante qui,
faite après le drapeau, tombe sur la réclamation de la passe B.

| cas | attendu | verdict (natif, ordonnancement forcé) |
|---|---|---|
| source, deux passes | succès | succès (l'écriture de W est notée sur le drapeau restitué, la passe B ne tourne jamais) |
| `MUT_RELEASE_BEFORE_UNMARK`, une passe | succès | -- |
| `MUT_RELEASE_BEFORE_UNMARK`, deux passes : le drapeau rendu, puis la marque | échec | **P2 à chaque run**, et une écriture dans le tampon libéré (AddressSanitizer : heap-use-after-free) |

Le scénario : la passe A écarte le chunk et baisse sa marque dans le parcours ; W, différé
jusque-là, écrit 0 à la place du dernier 7 juste après la restitution de A, trouve le drapeau libre
et met le chunk en file ; la passe B le marque et passe start() ; la baisse tardive de A efface la
marque de B ; W2 s'annonce, ne trouve pas de marque et continue ; B trouve le chunk constant, le
vide et libère le tampon ; W2 y écrit, et sa valeur est perdue. Dans l'ordre de la source, la baisse
de A arrive quand le drapeau vaut encore 2 ou 3 : rien ne peut mettre le chunk en file avant elle.
Les runs natifs ci-dessus forcent cet entrelacement-là avec des pauses (`-DDEMO_SCHEDULE` : le test
`formal_native_queue_handback_two_passes_schedule`, à côté des runs libres à deux passes) : un
oracle pour lui, pas une vérification exhaustive. GenMC les explore tous (`run_genmc.sh`, trois
lignes de plus ; GenMC 0.20) :

| cas | attendu | verdict RC11 | verdict IMM | exécutions |
|---|---|---|---|---|
| source, deux passes (vivacité vérifiée) | succès | succès | succès | 3161 |
| `MUT_RELEASE_BEFORE_UNMARK`, une passe | succès | succès | succès | 12 |
| `MUT_RELEASE_BEFORE_UNMARK`, deux passes | échec | échec : **écritures non ordonnées** de `mark` | échec : **accès à la mémoire libérée** | 5 ; 229 |

Sous RC11 le vérificateur s'arrête un pas plus tôt, sur la cause : la marque de la passe B et la
baisse tardive de la passe A sont deux écritures de `mark` que rien n'ordonne -- le revisitage en
place de GenMC 0.20 traite cet avertissement comme une erreur. Avec `--disable-ipr`, il va jusqu'au
même accès au tampon libéré que sous IMM (229 exécutions).

### 8.8 F7 : deux threads remplissant les deux bouts d'un chunk pouvaient le laisser tous deux hors file (corrigé)

`formal/range_edges.c`. `fill_range_mt()` (et `copy_range_mt()`, `transform_range_mt()`) sur des
éléments `zero_any` à accès relâché range sa tranche, puis décide sur trois éléments du chunk --
0, S/2, S-1, lectures relâchées -- si le chunk peut être uniforme et doit être mis en file
(`may_be_uniform_relaxed()`, étape 7 de `store_range_mt()`). Deux threads remplissant les deux
bouts d'un même chunk avec la même constante rangent chacun leur moitié, puis lisent le bord de
l'autre : une forme de store buffering, que permettent le relaxé de C11, x86-TSO et AArch64. Les
deux lisent l'ancien bord, aucun ne met le chunk en file, et un chunk uniforme reste
matérialisé. L'audit des builds check l'a compté sur Milan une fois corrigé le trou des tranches
partielles des agrégats : 6 à 52 blocs par run de `shrink_bench` de 16 à 128 threads, tous sur
`arr1` et `arr2` (`double`, remplis par `fill_range_mt()` à 0 ou à la seconde valeur), aucun sur
les types d'éléments sans ce filtre. Le chunk du modèle a 4 éléments ; il a trouvé le trou tout de
suite, et une exécution native sur x86 le rencontre en quelques centaines de milliers d'essais.

Le correctif : quand le premier regard dit « pas uniforme », une barrière seq_cst et un second
regard. Avec la barrière des deux côtés, le second regard de l'un des threads voit les écritures
de l'autre ; un premier regard qui dit « uniforme » n'a besoin ni de l'une ni de l'autre. Coût :
une barrière par tranche dont le chunk ne paraît pas uniforme.

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| source : un regard, puis une barrière et un second regard sur un « non » | succès | succès | 21 |
| `MUT_ONE_LOOK` : un regard, sans barrière -- **F7**, avant | échec | **violation de sûreté** | -- |
| `MUT_FENCE_ONE_SIDE` : la barrière dans un seul thread | échec | violation de sûreté | -- |
| `MUT_RECHECK_NO_FENCE` : le second regard sans la barrière | échec | violation de sûreté | -- |

Les mêmes verdicts sous IMM. Le filtre propre au chemin élément, `zero_any::Proxy::may_become_uniform()`,
a la même forme, et son commentaire le dit, mais il ne filtre que les écritures d'une troisième
valeur (les clauses « discover » et « leave ») : une écriture de l'une des deux constantes est
mise en file sans lui. Une barrière sur son « non » serait payée par chaque écriture de données
variées ; il est laissé tel quel.

### 8.9 F8 : le pointeur de motif pouvait revenir en passant par une constante (corrigé)

Trouvé à la lecture du source (l'audit de develop, 2026-12-18), puis modélisé. La relecture de la
section 8.6 suppose qu'un pointeur vu deux fois signifie un seul état. Ce n'est pas vrai quand le
chunk passe par un autre état et revient entre les deux lectures du lecteur :

1. le lecteur lit le motif A (offset 10 dans la case) ;
2. un écrivain matérialise le chunk et l'écrit ;
3. la passe X le compresse vers une constante, la case à sa seconde valeur 30 (release), puis le
   pointeur ; elle libère son claim, et n'attend les lecteurs que dans le destructeur de
   `PassScope` ;
4. le lecteur lit la case : 30 ;
5. un écrivain matérialise la constante et laisse A plus 20 ;
6. la passe Y, sur un autre thread, écrit 20 dans la case et remet le pointeur sur A ;
7. le lecteur relit le pointeur : A. La relecture passe, et la lecture rend `A[1] + 30` = 35, là
   où le chunk a tenu 15, 30, puis 25.

Un lecteur optimiste n'est pas à l'abri non plus : sa relecture de l'époque peut précéder
l'incrément de X, qui attend le destructeur de X, alors que le CAS de Y est déjà visible.

La passe unique du modèle ne pouvait pas le voir ; `TWO_PASSES` ajoute le second écrivain et la
seconde passe (section 7), et sans le correctif (`MUT_NO_MOTIF_WAIT`) le vérificateur trouve le
35. Le correctif : une passe dans une région (`PassScope`) qui compresse vers un motif attend
d'abord les lecteurs en cours -- une fois par lot dans `compress_motif_candidates()`, par chunk
dans `compress_to_motif()`. Tout candidat est alors matérialisé et tenu par la passe : un lecteur
qui a lu plus tôt le motif d'un candidat a fini avant que le pointeur puisse y revenir, et un
lecteur optimiste voit l'époque que l'attente incrémente. Une passe entre régions n'a aucun
lecteur à côté et n'attend pas. Avec l'attente, la relecture reste indispensable pour les passes
vers une constante : les mutations sur l'ordre de la case de la section 7 tournent désormais sur
cette cible.

Coût : une période de grâce par passe en région qui compresse au moins un chunk vers un motif.

## 9. Limites

- **Fidélité.** Le modèle est une réduction écrite à la main depuis le source : une ligne que le
  modèle simplifie est une ligne que le vérificateur ne voit pas. La table de correspondance de la
  section 3 est ce qu'il faut relire quand le source change, et les mutations sont le garde-fou contre
  un modèle qui ne prouve rien.
- **Bornes.** Jusqu'à 5 écrivains (protocole 1 ; 3 pour le protocole 2, chacun avec son flush ;
  3 lecteurs et 3 lectures chacun pour le protocole 3 ; 3 lecteurs, ou 2 lecteurs de 2 lectures,
  et une matérialisation puis une compression pour le protocole 4, ou deux cycles avec
  `TWO_PASSES`), un chunk, une passe, une écriture chacun (5 écrivains avec matérialisation :
  9 637 exécutions, 7 s). Hormis les cas `TWO_PASSES` du protocole 4 et de la
  restitution de la file (section 8.7), un bug qui demande deux passes ou un
  chunk recyclé deux fois est hors champ.
- **`membarrier()`.** Aucun modèle mémoire de langage ne l'a. Le vérificateur vérifie la forme
  symétrique ; l'asymétrique repose sur la section 4.2 et sur le contrat de `membarrier(2)`. GenMC
  traite aussi `atomic_signal_fence()` comme une barrière de thread, donc la barrière de
  compilateur de la forme asymétrique est laissée hors du modèle (l'IR que GenMC explore garde de
  toute façon l'ordre du programme).
- **Modèle, pas matériel.** RC11 et IMM sont le modèle C11 et un raffinement de celui-ci, pas le
  modèle propre d'AArch64. Une exécution qu'ils interdisent est interdite sur tout compilateur et
  tout processeur conformes ; une exécution qu'ils autorisent peut être observable ou non sur
  Grace.

## 10. Prochaines étapes

- Dartagnan sur les modèles des protocoles, sous le modèle AArch64 officiel : la dernière limite
  ci-dessus tombe pour la machine que vise la bibliothèque.

## 11. La phase d'écriture du device (`formal/device_claim.c`)

Le backend GPU (branche `gpu`, [conception_gpu_fr.md](conception_gpu_fr.md) 6.2 à 6.4,
[gpu_assign_fr.md](gpu_assign_fr.md) 3.3 à 3.5) écrit avec des atomiques relaxed seulement, tous à
la portée device. Sa note de conception tenait d'abord le device hors de `formal/` : un rôle par
kernel plus un CAS de publication, un argument d'un paragraphe. Les replis ont ensuite poussé
autour de ce CAS -- la réservation de `Writer::assign`, son attente bornée, l'append-buffer, la
case de réserve et la liste des tampons perdus de `Writer::write`, les plages en échec réécrites
par `finish(f)`, la bitmap `written` et le rejeu qui saute ce qu'une écriture directe a marqué --
et l'argument ne tient plus en un paragraphe. Le modèle les vérifie sous RC11 : avec une seule
portée et ni acquire ni release, les modèles de PTX et de HSA se ramènent, pour ces accès, aux
atomiques relaxed de C11.

**Le modèle.** Un chunk, compressé au début de la phase. NASSIGN threads (2 ou 3) appellent
chacun `assign()` sur son propre élément ; un bloc de `Writer::write`, réduit à son thread 0,
écrit un autre élément (une partie du chunk). Les écrivains touchent des éléments distincts :
deux écritures d'un même élément dans un kernel sont une course de l'appelant. Après les
jointures -- la frontière du kernel -- l'hôte exécute un `finish()` réduit : le rejeu de
l'append-buffer (le dernier append de chaque élément, sauté là où le bit de l'élément est posé,
l'arène agrandie d'abord), le règlement, les plages en échec réécrites avec la même valeur, la
case de réserve et la liste des tampons perdus rendues. La correspondance avec la source est la
table en tête du fichier. Les propriétés :

- P1, aucune écriture perdue : chaque élément lit sa dernière écriture, sauf autant que le
  débordement de l'append-buffer en a comptées (l'exception que lève `finish()`), qui lisent
  leur valeur d'avant la phase ;
- P2, chaque tampon donné par l'arène est en exactement un endroit : le chunk, la case de
  réserve, la liste des perdus, ou rendu ;
- P3, aucune course sur un accès ordinaire ; P4, avec `--check-liveness`, toute attente non
  bornée se termine.

| cas | attendu | verdict | exécutions |
|---|---|---|---|
| 2 assign ; 3 assign (arène de 1, attente non bornée, vivacité) | passe | passe | 16 ; 288 |
| 2 assign, arène 0 : toutes les écritures en append | passe | passe | 48 |
| 2 assign, constante de zéro octet (tampon zeroed) | passe | passe | 8 |
| 1 assign + plage ; 2 assign + plage (arène de 1 : le perdant du CAS se gare) ; arène de 2 | passe | passe | 14 ; 1 264 ; 280 |
| 2 assign + plage, arène 0 : `fail()` et appends | passe | passe | 8 096 |
| 2 assign + plage, zeroed | passe | passe | 1 168 |
| attentes abandonnées tout de suite (`SPIN_MAX=1`) : 2 assign + plage ; 3 assign | passe | passe | 1 872 ; 624 |
| append-buffer d'une entrée, arène 0 : 2 assign ; 2 assign + plage | passe | passe | 48 ; 4 048 |
| le thread 0 écrit une valeur, puis la constante : arène 0 ; arène 1, attente abandonnée ; + plage, arène 0 ; + plage, zeroed, attente abandonnée | passe | passe | 216 ; 34 ; 104 816 ; 16 447 |
| deux kernels (1 assign + plage, puis assign + plage) : arène 0 ; arène 1 (vivacité) ; arène 1, attente abandonnée ; zeroed, arène 0 | passe | passe | 576 ; 104 ; 130 ; 576 |
| `MUT_CLAIM_LOSS_AS_WIN` : une réservation perdue publie quand même | échoue | violation de sûreté (une écriture perdue) | 4 |
| `MUT_SPAN_IGNORES_BUSY` : `Writer::write` trouve une réservation après son CAS et n'écrit nulle part | échoue | violation de sûreté (une écriture perdue) | 4 |
| `MUT_NO_PARK` : le perdant du CAS de `Writer::write` lâche son tampon | échoue | violation de sûreté (un tampon nulle part) | 4 |
| `MUT_NO_WRITTEN_BIT` : `assign()` dans un tampon frais ne pose pas de bit | échoue | violation de sûreté (le règlement écrit par-dessus) | -- |
| `MUT_REPLAY_IGNORES_BITS` : le rejeu écrit par-dessus une écriture directe plus récente | échoue | violation de sûreté | 7 |
| `MUT_NO_APP_CHECK` : la constante abandonnée sur un chunk qui a fait des appends -- les sommes de contrôle fausses de `kokkos_shrink_bench` sur la MI300A | échoue | violation de sûreté | -- |
| `MUT_OVERFLOW_THROWS_EARLY` : `finish()` lève au débordement avant de rejouer -- `replay_appends()` avant la correction de décembre 2026 | échoue | violation de sûreté (un append stocké jamais rejoué) | -- |
| `MUT_SPAN_VOTE_IGNORES_APP` (deux kernels, arène 0) : la constante supprimée par le vote sur un chunk qui a fait des appends -- avant 95975e2f5 | échoue | violation de sûreté (P1 : l'ancienne valeur rejouée) | -- |
| `MUT_NO_KEEP_LATE` (deux kernels, arène 0) : la plage en échec écrite en dernier -- avant 0287b63ec | échoue | violation de sûreté (P1 : l'`assign()` suivant perdu) | -- |

GenMC 0.20 construit contre LLVM 19 (conteneur Ubuntu 24.04, 18 décembre 2026 ; la table
précédente venait d'un build contre LLVM 21.1, qui donnait de faux verdicts sur d'autres
modèles) : les 140 verdicts de `run_genmc.sh`, tous modèles, tous conformes. Les exécutions ont
crû avec le modèle (les notes du chunk et le chargement du vote font deux accès relaxed de plus
par écriture). Aucun constat : dans ces bornes, la réservation, la publication relaxed, les
replis et les phases de deux kernels ne perdent ni écriture ni tampon. Deux leçons de l'écriture
du modèle lui-même : une attente écrite `while (x == BUSY) x = load(...)` a été explorée comme
une boucle non bornée (le chargement dans la condition est la forme que GenMC prend pour une
attente), et une boucle de reprise de CAS qui sort sur une borne a été signalée comme violation
de vivacité (la prise dans l'arène est un `fetch_add` dans le modèle). L'exécution native du cas
à deux kernels est un test à part (`formal_native_device_claim_two_kernels`, ctest -L formal).

Ce que le modèle ne voit pas, au-delà des limites de la section 9 :

- **SIMT.** Une lane est un thread ici. L'exécution en lockstep -- la raison des attentes
  bornées : une réservation tenue par une lane de la wavefront même de l'attente ne peut pas
  progresser pendant que celle-ci boucle -- et l'agrégation HIP par wavefront
  (`materialise_grouped`, `mark_written`) ne sont pas modélisées ; le chemin CUDA, une lane à la
  fois, l'est.
- **Portées et caches.** Tous les atomiques sont à la portée device, comme dans la source. Un
  chargement ordinaire que le L1 non cohérent pourrait servir périmé n'apparaît que comme une
  course sur un accès ordinaire.
- **L'arène** est un compteur de tampons numérotés de zéro octet, pas la prise de
  `DeviceArena` ; la liste des tampons frais est laissée de côté (l'hôte règle le seul chunk) ;
  `fold_whole` aussi (un bloc qui écrit tout le chunk recouvre tout autre écrivain de ce chunk :
  hors contrat).
