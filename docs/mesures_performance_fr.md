# Mesurer la mémoire et le temps sans se tromper

> English version: [performance_measurement.md](performance_measurement.md).

> État : fin septembre 2026. Ce document rassemble ce que les campagnes de septembre 2026 sur
> Grace (aarch64, pages de 64 Kio, RHEL 9.6, 64 threads) ont appris, souvent à nos dépens :
> plusieurs conclusions ont dû être retirées parce que l'instrument de mesure mentait.

***

## 1. La mémoire

### 1.1 `VmRSS` est faux à plusieurs threads

`VmRSS` (`/proc/self/status`), `/proc/self/statm` et `ru_maxrss` (`getrusage`) lisent les
compteurs de mémoire résidente du noyau. Ces compteurs sont tenus **par thread**, et répercutés
dans le total du processus seulement de temps en temps. Avec 64 threads qui font des défauts
de page, le total prend du retard. Mesuré sur `shrink_bench_omp_zero_any_dyn` :

| moment | `VmRSS` | exact (`smaps_rollup`) | retard |
|---|---|---|---|
| initialisation | 9 576 Mio | 11 675 Mio | 2 099 Mio |
| début du régime | 11 820 Mio | 12 436 Mio | 616 Mio |
| fin du run | 11 870 Mio | 13 442 Mio | 1 571 Mio |

`VmRSS` était resté à ~11,8 Gio pendant tout le run, alors que le processus grossissait d'un
gigaoctet : on en avait conclu à tort que les rechunks ne faisaient rien gagner.

### 1.2 La mesure exacte : `smaps_rollup`

`/proc/self/smaps_rollup` parcourt les tables de pages au moment de la lecture : c'est exact.
Mais le coût croît avec la mémoire résidente (~10 à 20 ms pour un processus de 13 Go) : à
réserver aux points de contrôle, jamais à un chemin périodique chaud (les 200 lectures que
faisait la boucle chronométrée du banc lui coûtaient 1 à 2 s).

Dans la bibliothèque : `shrink_array::exact_rss_kib()` (`internal/exact_rss.h`). Dans le banc :

- les lignes « Memory consumption **after init** » et « **end** » sont exactes ;
- les lignes périodiques relisent `statm` (en retard, mais gratuit), sauf avec
  `SHRINK_BENCH_EXACT_RSS=1` ;
- le « peak » est le maximum de `ru_maxrss` et des lectures exactes ;
  `SHRINK_BENCH_RSS_SAMPLE_MS=<ms>` ajoute un échantillonnage de fond ;
- les traces mémoire (`CHUNK_LOG=memory=info` / `memory=debug`) lisent la valeur exacte.

### 1.3 Localiser la mémoire

| question | outil |
|---|---|
| combien dans les tampons de chunks, combien ailleurs ? | `CHUNK_LOG=memory=info` : à chaque passage de l'advisor, la mémoire exacte, dont la part résidente de l'arène des tampons (`mincore`) |
| que font les slabs ? | `CHUNK_LOG=warn,rechunk=info,arena=info` (slabs distribués, rendus au système) |
| quelle zone de l'espace d'adressage grossit ? | deux `pmap -x <pid>` à deux instants, comparés par zone |
| que rend chaque rechunk ? | `CHUNK_LOG=memory=debug` : ligne `rss` (mémoire à chaque étape, `end-entry`) |

Un piège : le compteur « materialised » du build stats est une différence de compteurs
(alloué − libéré). Il n'est juste que si chaque libération est comptée, ce qui n'était pas le
cas des libérations sans compression (rechunk, destruction) jusqu'à fin septembre 2026 : on
avait vu 12 982 Mo « matérialisés » dans un processus de 12 012 Mo.

**Les mesures de mémoire, elles, sont reproductibles** : d'un run à l'autre et d'un build à
l'autre, au mégaoctet près. Un seul run suffit.

## 2. Le temps

### 2.1 Trois sources de bruit, bien plus grandes que les effets cherchés

- **La bimodalité, fixée au démarrage.** Sur dix runs identiques sans advisor, sept à
  6,4-6,8 s et trois à 7,7-8,0 s (+18 %). `perf stat` : même fréquence (3,26 GHz), même nombre
  d'instructions, mêmes défauts du dernier niveau de cache, mais un IPC de 3,45 au lieu de
  3,95 et +10 points de cycles bloqués sur la mémoire. Chaque accès mémoire coûte plus cher,
  sans doute selon la disposition physique des pages reçues au démarrage. `zero_or_value` a un mode
  lent encore plus marqué (~+40 %, des runs à 16 s au lieu de 11).
- **La dérive entre fenêtres de temps.** Un même binaire, sans aucune recompilation : 10,75 à
  11,53 s dans une fenêtre, 9,49 à 10,08 s une heure plus tard.
- **L'écart entre deux builds du même code.** Même commit, mêmes options, aucune modification
  locale : un build à 10,5 s, un autre à 9,7 s, de façon stable. Vraisemblablement la
  disposition du code en mémoire (alignement des boucles chaudes).

Un **test A/A** (le même code, deux fois, en alternance) donne la mesure du bruit : sur les
bancs dynamiques à 64 threads, ~10 % d'écart entre extrêmes.

### 2.2 La règle

**Ne comparer des temps que sur un même binaire**, en changeant le comportement par une
variable d'environnement, en **alternant** les modes dans la même fenêtre de temps, sur **au
moins trois tours**, et en comparant les **moyennes**. Ne retenir qu'un écart nettement
au-dessus de 10 %.

Comparer deux builds (même le même jour, avec les mêmes options) n'est pas fiable en dessous
de ±10-15 %. Quand c'est inévitable (mesurer une modification du code), construire les deux
dans des répertoires neufs avec la même configuration, alterner, et se méfier.

### 2.3 Les interrupteurs faits pour ça

| comparer… | interrupteur |
|---|---|
| sans advisor / analyses seules / avec rechunks | `--advisor_period 0` / `--rechunk_dry_run` / rien |
| taille maximale d'un pas de grossissement | `--rechunk_max_coarsen <n>` |

La liste complète est dans [reglages_developpeur_fr.md](reglages_developpeur_fr.md).
Les réglages du décideur sont des options de `shrink_bench` (la bibliothèque ne les lit dans
aucune variable). Attention : `--rechunk_min_gain_mb 1000000` ne bloque plus les grossissements
depuis le critère « gain par coût » ; utiliser `--rechunk_dry_run`.

### 2.4 Ce que coûte une lecture threadée

Mesuré sur Grace (GCC 16, `-mcpu=native`, `access_cost_zero_any_256`, 2²⁷ éléments, trois
tours alternés), en reconstruisant le même arbre quatre fois : sans la section de lecture
(`ReadSection`, read_reclaim_inline.h : deux stores release de la séquence du thread et une
barrière compilateur), sans la porte de lecture (`sync_chunk` : un load acquire du mot du
bitset dirty du chunk), sans les deux, ou avec les deux. Les retirer n'est sûr que dans une
telle mesure : ces cas de lecture ne font tourner ni écriture ni passe de compression en même
temps que les lectures. Médiane du tableau, ns par élément :

| threads | cas | tout | sans section | sans porte | aucune des deux |
|---|---|---|---|---|---|
| 1 | read-varied | 2,172 | 0,934 | 2,169 | 0,639 |
| 1 | read-constant | 2,166 | 0,914 | 2,165 | 0,627 |
| 1 | read-second | 2,192 | 1,244 | 2,185 | 0,931 |
| 1 | read-random | 27,161 | 20,743 | 20,568 | 14,368 |
| 1 | read-bulk | 0,663 | 0,653 | 0,655 | 0,664 |
| 64 | read-varied | 0,035 | 0,020 | 0,035 | 0,019 |
| 64 | read-constant | 0,036 | 0,015 | 0,035 | 0,010 |
| 64 | read-second | 0,036 | 0,021 | 0,036 | 0,014 |
| 64 | read-random | 0,481 | 0,391 | 0,382 | 0,297 |
| 64 | read-bulk | 0,019 | 0,020 | 0,019 | 0,020 |

- **Lectures séquentielles, un élément à la fois** (`operator[]`) : la section prend environ
  la moitié du temps (57 % à 1 thread). La porte ne coûte rien tant que la section est là, et
  0,3 ns une fois qu'elle est partie : les deux coûts ne s'additionnent pas. Sans doute le
  compilateur : une barrière et deux stores atomiques par élément l'empêchent de vectoriser ou
  de dérouler la boucle. À 64 threads, read-varied sans la section est déjà limité par la bande
  passante mémoire.
- **read-bulk** (`for_each_value`) est au coût de « aucune des deux » : il amortit déjà les
  deux. **Boucles chaudes : `for_each_value` ou les itérateurs, pas `operator[]` élément par
  élément.**
- **Lectures aléatoires** : les deux coûts s'additionnent, environ un quart du temps chacun.
  C'est sur eux que repose la correction (l'acquire du bit dirty, l'ordre release de la sortie
  de section) : rien de bon marché à retirer, et toute modification passe d'abord par
  formal/reader_reclaim.c.
- **Ce qui en est sorti** : la section de lecture est désormais optimiste sur x86-64 et AArch64
  (ni store, ni barrière : une revérification dépendante d'une époque, `CHUNK_OPTIMISTIC_READS`),
  et le bit dirty est lu en relaxed, sa barrière acquire prise hors ligne quand il est levé. Grace,
  contre l'annonce, 1 et 72 threads : lectures élément par élément gcc -27 à -37 %, llvm -41 à
  -54 % ; read-bulk, rmw et write dans le bruit ; read-random gcc +1 à 2 % (le chargement
  dépendant de la revérification après le défaut de cache), llvm +5 à 6 % (zero, zero_or_value)
  et +1 % (zero_any) : l'entrée ordonnée par dépendance de clang fait aussi attendre l'époque à
  l'adresse de l'élément. Avec l'entrée acquire, les lectures aléatoires de llvm sont 1 à 8 % plus
  rapides que l'annonce, mais ses lectures élément par élément perdent leur gain
  (`chunk_config::optimistic_dep_entry`).
- **Les ordres mémoire sont déjà les moins chers** : GCC 16 émet ldapr (RCpc) pour les loads
  acquire du chemin de lecture ; ses ldar (loads seq_cst) sont tous dans les chemins de
  compression, de purge et de fin de phase.

### 2.5 La politique d'attente de libgomp au-delà de 128 threads

Avec la politique d'attente par défaut de libgomp, un thread qui attend à une
barrière ou entre deux régions tourne un moment, puis s'endort dans le noyau.
Réveiller une équipe de 256 threads répartie sur les 4 sockets d'un GH200 à
chaque région coûte plus que le travail : `shrink_bench` `zero_any@dyn` (int64,
gcc 16.1), temps de calcul :

| threads | défaut | `OMP_WAIT_POLICY=active` | `passive` |
|---|---|---|---|
| 128 | 6,9 s | 6,5 s | 9,9 s |
| 256 | 11,2 s | 6,75 s | 16,2 s |

`GOMP_SPINCOUNT=10000000` donne la même chose qu'`active` ; zero_or_value le
même tableau (12,4 -> 7,6 s à 256). Au profil, le défaut passait ~20 % dans
`gomp_team_barrier_wait_end` et ~15 % de threads inactifs entre les régions.
La bibliothèque ne peut pas choisir pour le programme (libgomp lit son
environnement au chargement) : une mesure de passage à l'échelle passe donc
**`OMP_WAIT_POLICY=active`** ; les lanceurs Python (`numa_launch.pinned_env`,
`thread_speedup.py`) le posent sauf si l'environnement en nomme un autre. Le
prix : chaque thread qui attend garde son cœur occupé -- une exécution qui
partage ses cœurs (une compilation à côté) veut `passive`.

### 2.6 Ce que coûte chaque `CHUNK_PHASES` avec GCC

`shrink_bench --mode perf`, chunks de 256, Turin (2 x 160 cœurs Zen 5), GCC 16.1, threads fixés au
plus près, `OMP_WAIT_POLICY=active` ; décembre 2026, médianes de 3 à 6 passages. Les modes sont ceux
de [getting_started_fr.md](getting_started_fr.md), section 5.

Mémoire, en Go, à 32 threads : le pic du programme entier (`ru_maxrss`), puis la mémoire résidente
après le remplissage initial et à la fin.

| variante | mode | pic | après le remplissage | à la fin |
|---|---|---|---|---|
| `zero_any` | `manual` | 5,1 | 2,2 | 5,0 |
| | `auto` | 5,1 | 2,2 | 5,1 |
| | `between` | **45,1** | 3,0 | 5,8 |
| `zero_or_value` | `manual` | 23,3 | 18,5 | 22,8 |
| | `auto` | 23,3 | 18,5 | 22,8 |
| | `between` | **43,9** | 19,6 | 24,3 |
| `zero` | `manual` | 49,4 | 42,6 | 48,2 |
| | `auto` | 49,4 | 42,6 | 48,1 |
| | `between` | 49,5 | 42,6 | 48,2 |

Temps, en secondes : la boucle de calcul, puis le programme entier.

| variante | mode | calcul, 32 threads | entier, 32 | calcul, 160 threads | entier, 160 |
|---|---|---|---|---|---|
| `zero_any` | `manual` | 16,2 | 21,4 | 5,9 | 7,8 |
| | `auto` | 16,0 | 21,1 | 6,1 | 8,1 |
| | `between` | 13,1 | 19,2 | 5,2 | 10,0 |
| `zero_or_value` | `manual` | 15,6 | 21,9 | 5,9 | 10,0 |
| | `auto` | 15,6 | 22,0 | 5,8 | 10,0 |
| | `between` | 12,0 | 20,5 | 4,6 | 19,1 |
| `zero` | `manual` | 12,4 | 18,1 | 4,6 | 8,2 |
| | `auto` | 12,5 | 18,1 | 4,6 | 7,9 |
| | `between` | 9,0 | 13,6 | 3,6 | 7,2 |

`auto` coûte ce que coûte `manual`. `between` calcule plus vite, mais le banc remplit tous les
tableaux dans UNE région, qui les garde non compressés jusqu'à sa fin : c'est l'essentiel du pic. Le
même remplissage en plusieurs régions, `zero_any` à 32 threads :

| régions du remplissage | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| pic avec `between`, Go | 45,2 | 19,0 | 13,0 | 13,0 |

Le reste vient de deux autres régions du banc, non découpées ici : le remplissage des tableaux de
structures (8 Go écrits d'un coup), puis une remise à zéro qui réécrit 167 millions d'éléments de la
plupart des tableaux en une région. En `between`, le pic suit ce qu'écrit la plus grande région, ici 60
à 90 octets par élément environ ; la longueur de cette remise à zéro est aléatoire, et d'autres graines
ont donné de 11 à 45 Go. `manual` est resté à 5 Go ou moins.

## 3. Recettes

**Le coût de l'advisor sur un même binaire** (trois tours, moyennes) :

```
rm -f /tmp/modes.txt
for r in 1 2 3; do
  for mode in no_advisor dry_run normal; do
    case $mode in
      no_advisor) opt="--advisor_period 0" ;;
      dry_run)    opt="--rechunk_dry_run" ;;
      normal)     opt="" ;;
    esac
    t=$(OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active $BIN --mode perf --no_io $opt 2>/dev/null \
        | grep -oE "Elapsed time computation : [0-9.]+" | awk '{print $NF}')
    echo "$mode $t" >> /tmp/modes.txt
  done
done
awk '{ s[$1] += $2; n[$1]++ } END { for (k in s) printf "%-26s %.2f s\n", k, s[k] / n[k] }' /tmp/modes.txt
```

**La durée de chaque intervalle entre deux passages de l'advisor**, pour voir si un
ralentissement vient des rechunks ou de ce qui les suit :

```
tick_times() {
  env "$@" CHUNK_LOG=warn,memory=info,rechunk=info OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active \
    $BIN --mode perf --no_io 2>&1 >/dev/null \
  | while read -r l; do
      case "$l" in
        *"[memory][I]"*)  echo "T $(date +%s.%N) ${l#*tick }" ;;
        *APPLIED*)        echo "R" ;;
      esac
    done \
  | awk '$1 == "R" { nr++; next }
         { t = $2; k = $3; if (p != "") printf "  %2d->%-2d %5.2f s%s\n", pk, k, t - p, nr ? sprintf("   (%d rechunks)", nr) : ""; p = t; pk = k; nr = 0 }'
}
```

**Le comportement seconde par seconde** (cœurs occupés, IPC, cycles bloqués sur la mémoire) :

```
perf stat -I 1000 -x, -e task-clock,cycles:u,instructions:u,stall_backend_mem:u -o /tmp/pi.csv -- $BIN --mode perf --no_io
```

Le nombre de cœurs occupés est `task-clock / 1000` pour chaque seconde. C'est ce qui a montré
que `zero`, après son rechunk, n'occupait plus que ~40 cœurs au lieu de ~52.

**Temps utilisateur, temps système, défauts de page** :
`/usr/bin/time -f "%e s réel, %U s utilisateur, %S s système, %R défauts mineurs" $BIN …`.

**La fragmentation de la mémoire du nœud** : `cat /proc/buddyinfo`. Sur un noyau à pages de
64 Kio, la dernière colonne compte les blocs libres de 512 Mio.

**Ce qui distingue un run lent d'un run rapide** (la bimodalité du 2.1) :
`python/bimodal_probe.py` lance N fois le même binaire et relève, pour chaque run, les pages par
nœud NUMA, AnonHugePages, la mémoire libre et les blocs libres d'ordre maximal de chaque nœud
avant le run, et les compteurs perf pour mille instructions (parcours de TLB, recharges L1D / L2,
accès distants). Il sépare les runs en deux groupes au plus grand écart de temps et indique quelles
grandeurs les distinguent. `--mode` alterne des environnements (`--mode "" --mode "CHUNK_RECLAIM_THREADS=0"`,
`--mode "numactl --membind=0"`).

```
python3 python/bimodal_probe.py --runs 12 -- $BIN --mode perf --no_io
```

## 4. Pièges rencontrés

- **Un binaire qui n'a pas été reconstruit**, ou un script qui n'a pas été appliqué : une
  variable d'environnement qu'aucun code ne lit est ignorée sans message. Vérifier avec
  `strings $BIN | grep NOM_DE_LA_VARIABLE`, ou par l'effet attendu.
- **Un cache CMake hérité** : des options de configurations anciennes restent dans
  `CMakeCache.txt`. En cas de doute, reconfigurer dans un répertoire neuf. Pour comparer deux
  builds, la commande `ninja -C <build> -t commands <cible>` montre les options réellement
  utilisées.
- **Un build neuf n'a pas les options voulues** : `CHUNK_OPENMP` vaut `OFF` par défaut, et un banc
  série tourne sur un seul cœur. Vérifier le backend dans le nom de l'exécutable :
  `shrink_bench_omp_*`, `shrink_bench_std_*` ou `shrink_bench_serial_*`.
- **L'assembleur trop ancien** pour `-mcpu=native` avec GCC 16 (« unknown architecture ») :
  charger des `binutils` récents.
- **Une référence `std::vector` initialisée sur un seul thread** : `std::vector<T> v(n)` écrit
  ses zéros depuis le thread qui le construit, donc la création est séquentielle et toutes les
  pages sont sur le nœud NUMA de ce thread ; les boucles parallèles qui suivent lisent de la
  mémoire distante, et les tableaux par chunks, qui n'allouent rien à la création, paraissent
  plus rapides qu'ils ne sont. `shrink_bench` et les exemples ont une référence mise à zéro en
  parallèle (`examples/common/baseline_vector.h`) : la garder en ajoutant une phase ou un type, et
  ne pas comparer ses temps de création avec des runs antérieurs à ce changement.
- **La taille d'un tableau calculée en `int`** : 8 × 10⁹ déborde et devient négatif. Les
  cibles à indice 64 bits (`_int64`) n'ont pas ce problème.
