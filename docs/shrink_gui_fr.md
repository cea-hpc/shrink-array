# shrink_gui : lancer et suivre les runs sur le calculateur

> English version: [shrink_gui.md](shrink_gui.md).

> Novembre 2026, `shrink_gui` 0.19 (prototype). Une fenêtre sur le portable pour soumettre
> `compile_all.sh`, `bench_and_test.py`, `multi_launch_stress.py` et `thread_speedup.py` sur le calculateur, ou
> pour les lancer sur le portable lui-même (§3, « Cette machine »), suivre
> leur log, lire leur résumé et rapatrier leurs résultats. Le détail du code est dans la
> docstring de `python/shrink_gui/__init__.py`.

***

## 1. Principe

Tout passe par `ssh <calculateur>`, donc par la connexion maître (ControlMaster) que vous
ouvrez vous-même : l'interface ne manipule jamais de mot de passe. Rien n'est installé sur le
calculateur. À chaque appel, un petit programme Python (`remote_helper.py`, compatible
Python 3.6) est envoyé sur l'entrée de ssh et exécuté par le `python3` du nœud de login.

Un **run** est un dossier sur le calculateur, `<dossier des runs>/<id>/` :

| fichier | contenu |
|---|---|
| `meta.json` | ce qui a été demandé : programme, partition, commande, mode, commit |
| `run.sh` | ce qui tourne sur le nœud de calcul : dépôt, `site_env.sh`, commande |
| `job.sh` | le script batch donné à `ccc_msub` (directives `#MSUB`) |
| `launch.sh` | mode détaché : `ccc_mprun <options> bash run.sh` |
| `node.sh` | un job de N nœuds : ce que `run.sh` lance sur chaque nœud, dans son dossier `n<K>/` (§3) |
| `out.log` | tout ce que le job a écrit |
| `jobid` | (`ccc_msub`) l'identifiant batch, pour `squeue` et `ccc_mdel` |
| `submit.log` | (`ccc_msub`) la commande de soumission (`$ ccc_msub job.sh`) et la réponse du système batch |
| `start_time` | l'heure de démarrage sur le nœud (secondes depuis l'époque), pour la colonne Durée |
| `exit_code` | écrit quand la commande se termine |
| `stopped` | écrit quand le run est arrêté (« Arrêter », ou le SIGTERM du système batch) |
| `events.jsonl` | (`bench_and_test.py`) l'avancement structuré : phases, k/N |

## 2. Prérequis et lancement

- Sur le portable : Python 3.9 ou plus récent et **PySide6** 6.2 ou plus récent : `pip install ".[gui]"`
  depuis la racine du dépôt (`pyproject.toml` déclare les dépendances des outils ; il n'installe aucun
  module, l'interface se lance toujours depuis `python/`).
- Sur le calculateur : Python 3.6 ou plus récent, le dépôt shrink-array cloné, et la commande de
  soumission du site pour le mode batch (`ccc_msub` sur inti ; voir §6).
- Une connexion maître ssh ouverte, une fois par session :

```sh
ssh -fNM inti          # le nom d'hôte de ~/.ssh/config, avec ControlMaster/ControlPath
```

Puis, sur le portable :

```sh
cd shrink-array/python && python3 -m shrink_gui     # ou, depuis la racine : python3 python/shrink_gui
```

Au démarrage, l'interface vérifie la connexion. La ligne du haut indique le nœud, sa version
de Python, et le commit du dépôt du calculateur, comparé à celui de votre clone local si vous en
avez donné un (« Dépôt local »). Sans connexion maître, elle affiche la commande `ssh -fNM` à
lancer.

Ensuite, toutes les 30 s, elle vérifie que le calculateur répond encore (connexion maître, puis
un `ssh <calculateur> true` limité à 20 s). Si la connexion se perd, une fenêtre le signale (une
seule fois), ainsi que la zone de notification ; relancez `ssh -fNM` : au retour de la
connexion, la vérification complète est refaite d'elle-même.

## 3. La fenêtre

### Où et comment

| champ | rôle |
|---|---|
| Partition | `gh200-bxi` (ARM, 288 cœurs) ou `milan-bxi` (x86, 64 cœurs), puis les autres partitions que `ccc_mpinfo` liste à la vérification de la connexion (ci-dessous) ; fixe aussi l'architecture des valeurs par défaut |
| Soumission | `ccc_msub` (batch, le défaut) ou `ccc_mprun` détaché depuis le nœud de login |
| Durée max (-T) | accepte `2 j`, `1 h 30`, `90 min`, `1-00:00:00` |
| QoS (-Q) | « auto » choisit la QoS d'après la durée, selon les limites lues par `ccc_mqinfo` |
| Mémoire par cœur | `-M`, en Mo : toute celle du nœud par défaut (le `MpC` de `ccc_mpinfo`, sinon le `mem_per_core` du fichier de site), car le gestionnaire seul peut en donner bien moins (1 600 Mo sur 3 027 sur `gh200-bxi`) ; propre à la partition, mémorisée une fois changée ; 0 pour celle du gestionnaire. Un `-M` écrit dans les directives l'emporte |
| Nœuds | en batch : le nombre de nœuds qui se partagent le travail, en un job de N nœuds ou N jobs d'un nœud (ci-dessous) |
| Démarrage | après un run `compile_all.sh` pas encore fini (dépendance Slurm `afterok`/`afterany`), et/ou pas avant une heure donnée |
| Builds à jour | avant la commande, `ninja -n` sur les builds utilisés : refuser (code 96), avertir, ou ne pas vérifier. « Nettoyer les builds… » à côté : §5 |
| Directives, Lanceur (job) | les lignes `#MSUB` et le lanceur sur le nœud ; propres à la partition et mémorisés |
| Dépôt (inti), Runs (inti) | le dépôt shrink-array et le dossier des runs, sur le calculateur |
| Git (inti) | branche, commit, modifications locales, avance ou retard sur la branche suivie ; boutons `git pull` et `git pull --rebase` (§5) |
| Résultats (local), Dépôt local | où « Récupérer » copie sur le portable ; votre clone local, pour comparer les commits |

### Quoi

Le programme à lancer, et ses options **lues dans le script lui-même** sur le calculateur
(« Lire les options ») : l'`argparse` des scripts Python, l'`usage()` de `compile_all.sh`. Une
option ajoutée au script apparaît donc dans le formulaire sans toucher à l'interface. Les options
y sont classées par ordre alphabétique (tirets et casse ignorés), après les arguments positionnels,
laissés dans l'ordre du script. Les options
modifiées sont en gras ; une option laissée à sa valeur par défaut n'est pas mise sur la ligne de
commande. « Enregistrer comme défauts » remplace les valeurs par défaut de ce programme sur
cette architecture. « Commande » montre exactement ce qui sera exécuté.

Sous les arguments en plus, le champ **environnement** reçoit les variables à exporter avant la
commande, sur le nœud : des mots `NOM=valeur` séparés par des espaces (`NOM="a b"` pour une
valeur avec des espaces). Par exemple `CHUNK_LLVM_ROOT=~/llvm-22` pour `compile_all.sh`, ou un
interrupteur d'exécution de la bibliothèque pour un bench. Elles sont exportées avant
`scripts/site_env.sh`, qui peut les lire, puis de nouveau après : la valeur du run l'emporte sur
celle du site. Un `~/` en tête est le répertoire personnel de la machine du run ; rien d'autre
n'est développé dans une valeur. Le champ est mémorisé par programme, écrit dans `meta.json` et
repris par « Reprendre ses options » ; « Commande » montre les variables devant la commande, et
le log du run les donne (`[gui] env: ...`). Un mot qui n'est pas `NOM=valeur`, ou un nom que le
script du run utilise pour lui-même (`RUN_DIR`, `PY`...), bloque la soumission.

Quand la fenêtre n'est pas assez haute pour les deux groupes (un écran de portable), ils défilent
ensemble ; « Soumettre » reste en dessous, toujours visible.

Avant de soumettre un script argparse, la fenêtre fait vérifier la commande par le script
lui-même sur le calculateur : sa fonction `parse_args(argv)` quand il en a une au niveau du
module (`thread_speedup.py` : ses propres contrôles compris, sans lancer `main`), sinon son appel
à `parse_args()`. Une option inconnue, une valeur invalide ou un contrôle du script en échec bloque la
soumission, avec un message dans la barre d'état, au lieu d'un job qui s'arrête aussitôt sur une erreur d'usage.
`"validate": False` dans `PROGRAMS` désactive cette vérification pour un programme.

`compile_all.sh` ne se lance qu'en batch, jamais sur le nœud de login. Ses champs `--target`
et `--exec` ont un bouton « Choisir… » qui liste les configurations et les exécutables
trouvés sur le calculateur.

**Compiler sur plusieurs nœuds.** Avec « Nœuds » N > 1 et « N jobs d'un nœud », « Soumettre » crée N jobs batch d'un
nœud chacun, avec les mêmes directives et la même commande plus ``--pool=<l'id de la
soumission>``. Ils apparaissent dans le tableau comme `compile_all.sh [k/N]`, runs `<id>-n1` à
`<id>-nN`. Chaque job parcourt les configurations dans l'ordre habituel et ne construit une
configuration que s'il est le premier à la réclamer (un `mkdir` atomique dans
`$CHUNK_BUILD_ROOT/.pools/<id>/`) ; il saute celles qu'un autre job a réclamées. La charge
s'équilibre seule : un job ne réclame sa configuration suivante qu'une fois la précédente lancée
sur une place de build de son nœud (une seule réclamée d'avance), quel que soit le coût des builds, et rien n'a besoin de savoir d'avance quelles
configurations cette architecture construit. Un job qui démarre quand les autres ont tout
réclamé finit aussitôt, avec le code 0. Chaque log se termine par
`[POOL] n configuration(s) built by this run, m by the other runs of pool <id>`.
« Démarrage : après » propose ensuite la soumission en une seule entrée, « après `<id>`
(N nœuds) » : le job attend les N (`--dependency=afterok:j1:…:jN`). « Reprendre ses options »
crée un nouveau pool : les valeurs du formulaire ne contiennent jamais le `--pool` ajouté par la
fenêtre. Le champ est masqué en mode détaché. `--pool` peut aussi se donner à la main, à
un `compile_all.sh` lancé depuis un shell (`--help`).

**Un job de N nœuds.** Le choix par défaut à côté de « Nœuds » est « un job de N nœuds » : une
seule soumission dont les directives demandent N nœuds et N tâches (`-N N -n N`, `-c` gardé : les
cœurs d'un nœud par tâche). `run.sh` écrit son en-tête et vérifie les builds une fois, sur le
premier nœud du job, puis lance `node.sh` sur chaque nœud par le lanceur de la partition ou, sans
lanceur, la commande `[batch] step` du site (`ccc_mprun` sur inti, `srun` par défaut), avec
`-N N -n N -c <cœurs>`. Le nœud K (le rang de la tâche + 1) travaille dans `<id>/n<K>` : son
propre `out.log` (celui du nœud 1 est aussi dans le log du run), `events.jsonl`, copies gardées
et `exit_code` ; les scripts le nomment `n<K>` d'après `CHUNK_BENCH_KEEP_DIR`. Le run
(`compile_all.sh [×N]`) échoue si un nœud échoue ; ses onglets Résumé, Graphique, Erreurs et sa
colonne Erreurs réunissent ses nœuds comme pour N jobs. Sur inti, les jobs d'un utilisateur
au-delà de 24 h (`xlong`) se partagent 128 cœurs : N jobs d'un nœud passent alors l'un après
l'autre (la ligne QoS le dit) et un job de N nœuds doit tenir dans `normal` (24 h au plus), sa
QoS vérifiée sur N × les cœurs d'un nœud. Changer « Nœuds » de N1 à N2 multiplie la durée par
N1 / N2 (arrondie au quart d'heure supérieur, 30 min au moins) tant qu'elle n'a pas été tapée à
la main.

`thread_speedup.py` (courbes de speedup en threads d'exécutables shrink_bench sur une cible,
quel que soit ce qui fait tourner les threads -- OpenMP, le backend std::thread ou TBB ; anciennement
`omp_speedup.py` :
`--target`, `--exec` ou `--all-exec`, `--min-threads`, `--max-threads`, `--multiply`) se lance
de même en batch seulement, avec les mêmes boutons « Choisir… ». Son avancement et ses erreurs
s'affichent comme ceux de `bench_and_test.py` ; le Résumé donne son `summary.csv`, et le
Graphique ses courbes (speedup avec la droite idéale, efficacité ou temps ; couleur = la
variante, forme = la taille, trait mixte = le bench TBB, que `--all-exec` prend aussi quand le
build l'a). « Comparer avec » superpose un autre run (un autre compilateur,
un autre commit) et donne le rapport B / A. Ses sorties vont dans
`$CCCWORKDIR/thread_speedup/` (sinon `~/thread_speedup/`) ; les runs enregistrés sous
l'ancien nom sont lus comme les siens.

**Courbes de speedup sur plusieurs nœuds.** « Nœuds » N > 1 marche pour `thread_speedup.py`
comme pour `compile_all.sh` : N jobs d'un nœud, `thread_speedup.py [k/N]`, la même commande
plus `--pool=<id>`. Les jobs se partagent la liste des exécutables : chacun la parcourt dans
l'ordre et ne mesure un exécutable que s'il est le premier à le réclamer (un `mkdir` atomique
dans `$CCCWORKDIR/thread_speedup/.pools/<id>/`), ses répétitions entrelacées sur les nombres
de threads. Chaque job écrit son propre dossier de sortie (`speedup_<cible>_<hôte>_<date>`,
plus `_2`, `_3`… quand deux jobs démarrent dans la même seconde sur des hôtes de même nom), et
son log se termine par
`[pool] n executable(s) measured by this run, m by the other runs of pool <id>`. Le Graphique
et le Résumé de n'importe lequel des N jobs les réunissent tous, un seul jeu de courbes
(« 2 nœuds sur 2 » dans la note) ; « Comparer avec » propose une autre soumission sur
plusieurs nœuds en une seule entrée, et jamais la soumission elle-même. Le speedup d'un
exécutable est mesuré sur un seul nœud : les N nœuds doivent être de même type (une
partition). `--pool` peut aussi se donner à la main (`--help`).

**Les deux autres programmes sur plusieurs nœuds.** « Nœuds » N > 1 marche aussi pour eux. Les
jobs de `multi_launch_stress.py` se partagent les `--runs` : chacun réclame le prochain indice de
run libre, et le premier échec les arrête tous. Ceux de `bench_and_test.py` se partagent, dans
chaque phase, les configurations : chacune est faite par le premier job qui la réclame, et son
oracle n'est généré qu'une fois, les autres jobs l'attendant. Chaque job écrit dans un dossier à
lui (`bench_results/<arch>/pool_<id>/n<K>` pour `bench_and_test.py`, `oracle/` restant partagé). Le
Résumé, le Graphique et les Erreurs de n'importe lequel des N jobs les réunissent tous.

**Une image des N nœuds.** Le `speedup.png` de chaque job ne montre que les exécutables qu'il a
mesurés. Le bouton « Enregistrer l'image… » du Graphique (sur chacune de ses pages, actif dès
qu'un graphique est tracé) écrit le graphique tel qu'il est affiché -- les courbes des N jobs
réunies, les filtres et le run comparé compris -- en PNG, ou en SVG (vectoriel) quand le nom
finit par `.svg` et que PySide6 a QtSvg ; le nom proposé est celui de la soumission
(`<pool>_<cible>_speedup.png`), la boîte de dialogue rouvre le dossier de la dernière image
enregistrée, et la barre d'état donne le chemin écrit. Sur le calculateur,
`thread_speedup.py --merge DIR [DIR ...] --out OUTDIR` ne mesure rien et réunit les dossiers de
sortie des jobs (chacun affiche `<outdir>/summary.csv ...` à la fin) en un seul, tel qu'un run
sur tous les exécutables l'aurait écrit : `summary.csv`, `results.csv`, `meta.json` (les
dossiers réunis, avec leur hôte, leur CPU et leur commande), et `plot.gp` et `speedup.png`
tracés par les fonctions d'un run, le titre nommant les hôtes (`node12+node13+node14`,
« `<n>` nodes » au-delà de quatre). Les speedups sont recopiés, pas recalculés (chacun est
relatif au premier nombre de threads de son run) ; un exécutable présent dans plusieurs
dossiers est pris dans le premier donné, comme le fait le Graphique, avec un avertissement, de
même que toute différence de modèle de CPU, de cible, de `--mode`, `--multiply`, `--metric`,
`--numa`, d'arguments des exécutables ou de liste de threads.

### Les runs

Le tableau liste les runs du dossier des runs, rafraîchi toutes les 15 s : programme,
partition, commit, job, statut, avancement (k/N et temps restant quand le programme les
donne), erreurs (en direct pour `bench_and_test.py`, runs en échec pour
`multi_launch_stress.py`), durée (depuis le démarrage sur le nœud, à la seconde tant que le
run tourne, puis la durée totale une fois fini ; l'infobulle donne le début, la fin et la
durée max demandée), dernière ligne du log. Une notification signale un run qui se
termine, et la première erreur d'un run en cours.

Sous le tableau, deux barres montrent l'avancement du run sélectionné : le run entier et, pour
`thread_speedup.py`, l'itération du banc de l'exécutable en cours de mesure. Elles sont masquées
quand le run ne donne pas d'avancement.

Plusieurs runs se sélectionnent d'un coup : Ctrl / Maj + clic, Ctrl+A, ou le bouton
« Sélection » (tout, les runs finis, les runs en échec, aucun). « Arrêter » arrête alors tous
ceux qui sont actifs, « Supprimer » supprime tous ceux qui sont terminés après une seule
confirmation (en un seul appel sur le calculateur ; les actifs sont laissés), « Récupérer les
résultats » les copie l'un après l'autre. Avec « aussi les sorties », les sorties qui ne sont
pas celles d'un run (aucun dossier annoncé dans son log, ou un dossier partagé qu'un run plus
récent a réécrit) sont gardées, et son dossier de run supprimé quand même ; l'infobulle de la
barre d'état dit lesquelles et pourquoi. Il en va de même pour un run seul. Le log et les onglets suivent la ligne courante.

| onglet | contenu |
|---|---|
| Log | le log du run sélectionné, suivi en direct ; recherche avec Ctrl+F. À la soumission, avant que le log du job existe, le répertoire du run, la ligne de commande du programme et la commande de soumission (`cd <run> && ccc_msub job.sh`, avec la réponse du système batch) |
| Résumé | `multi_launch_stress.py` : par build (runs, échecs, temps) ; `bench_and_test.py` : ses phases (durée, erreurs) ou son `bench_summary.csv` |
| Graphique | `multi_launch_stress.py` : le temps de chaque run selon le nombre de threads, filtrable par build et par variante ; « Comparer avec » superpose un autre run. `bench_and_test.py` : son `bench_summary.csv`, une courbe par variante selon le nombre de threads pour une config (temps, mémoire pic ou speedup) ; « Comparer avec » superpose un autre run de la même architecture en pointillés et donne le rapport B / A (moyenne géométrique sur les points communs, et le pire point) |
| Erreurs | le log d'erreurs lu dans le dossier de sortie : `bench_errors.log` pour `bench_and_test.py` (une entrée par échec, dès qu'il survient), les `error_*.txt` des runs en échec pour `multi_launch_stress.py` ; l'onglet passe en rouge s'il y a des erreurs. Pour `bench_and_test.py`, la liste à gauche donne chaque échec (`failed_cases.jsonl`) ; un clic affiche sa sortie complète (`run_logs/`). « Relancer les échecs… » soumet un run `--rerun-failed --rerun-repeat N` du run affiché, même partition et mêmes options, ses logs à part dans `run_logs/rerun-<date>` |

| bouton | effet |
|---|---|
| Arrêter | `ccc_mdel` du job, ou arrêt de `ccc_mprun` en mode détaché ; refusé pour un run terminé (son PID ou son numéro de job ne sont plus les siens) |
| Récupérer les résultats | copie dans « Résultats (local) » le dossier du run et les fichiers de résumé du programme (CSV, log, erreurs ; jamais les `output_*`) |
| Reprendre ses options | remet dans le formulaire le programme, la partition et les options du run |
| Supprimer | supprime le dossier du run (run terminé seulement : le calculateur le revérifie, et un run dont l'état ne peut pas être connu d'ici -- lancé depuis un autre nœud de login, pas de `squeue` -- demande une seconde confirmation) ; au choix, aussi les sorties propres à ce run (dans un dossier de sortie partagé, `bench_results/<arch>` : les fichiers qu'il a écrits entre sa soumission et sa fin, jamais ceux des runs plus anciens ou plus récents ni `oracle/` ; un dossier qui lui est propre ne part en entier que si aucun autre run n'écrit dedans ou dessous) et la copie locale |

### Cette machine

La case « cette machine », à côté du champ de l'hôte, envoie les runs sur la machine où tourne
la fenêtre au lieu du calculateur : ni ssh ni gestionnaire de jobs. Le helper passe par
`bash -c` ici (depuis Windows, par `wsl.exe` : dans WSL), et le run tourne en arrière-plan.
Il ne dépend pas de la fenêtre : la fermer laisse le run continuer, comme un job batch.

- **Partition** : une seule, « cette machine », avec l'architecture, le nombre de cœurs et la
  mémoire trouvés à la vérification de la connexion. Ses défauts sont les siens
  (`ARCH_DEFAULTS[(programme, "local")]`). La QoS et les directives sont celles du
  gestionnaire de jobs : masquées.
- **Soumission** : « en arrière-plan sur cette machine ». `launch.sh` lance `run.sh`, sous
  `timeout` quand une durée max est donnée (code 124 au-delà).
- **Lanceur** : un préfixe de `run.sh`, mémorisé. Par défaut, là où `systemd-run --user`
  fonctionne, `systemd-run --user --scope -q -p MemoryMax=90% -p MemorySwapMax=0` : un run qui
  dépasse 90 % de la RAM est tué seul au lieu de faire tomber WSL (vide là où systemd-run ne
  fonctionne pas, et tel qu'il a été mémorisé si le lanceur l'a été avant la 0.18). Un plafond
  fixe convient aussi : `-p MemoryMax=16G`.
- **Dépôt, Runs** : distincts de ceux du calculateur (par défaut `~/shrink-array` et
  `~/shrink_runs` de cette machine) ; passer de l'un à l'autre garde les deux.
- **Démarrage, Builds à jour, Arrêter, Récupérer, Supprimer** : comme sur le calculateur.
  « Démarrage : après » attend un run `compile_all.sh` de cette machine ; « Arrêter » termine
  le groupe de processus du run.
- `compile_all.sh` tourne aussi ici : il n'est refusé que depuis le nœud de login du
  calculateur.

## 4. Exemples

**Compiler, puis tester une fois la compilation réussie.** Programme `compile_all.sh`, mode
`ccc_msub`, « Soumettre ». Puis programme `bench_and_test.py`, « Démarrage : après » ce run
de compilation, « si elle réussit », « Soumettre ». Le second job attend le premier dans la
file Slurm ; s'il échoue, le second reste en attente et l'interface le signale.

**Compiler sur trois nœuds, puis tester.** Programme `compile_all.sh`, mode `ccc_msub`,
« Nœuds » 3, « Soumettre » : trois jobs se partagent les configurations. Puis
`bench_and_test.py`, « Démarrage : après » la soumission (« après `<id>` (3 nœuds) »), « si
elle réussit », « Soumettre » : le bench démarre quand les trois jobs ont fini sans échec.

**Une campagne de stress sur x86.** Partition `milan-bxi`, programme
`multi_launch_stress.py`, « Défauts de l'architecture » (8 à 64 threads, builds de
`build_x86_64.txt`), « Soumettre ». L'onglet Graphique se remplit au fil des runs.

**Compiler et tester sur le portable.** Cocher « cette machine », programme `compile_all.sh`
avec son `--target`, « Soumettre » ; puis `bench_and_test.py`, « Démarrage : après » ce run,
« Soumettre ». Avec le lanceur `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0`,
un run qui demande plus de mémoire est tué seul.

Les lignes de commande équivalentes, sans interface, sont dans
[example_bench_test.txt](example_bench_test.txt) et
[example_multi_launch_stress.txt](example_multi_launch_stress.txt).

## 5. Mettre à jour le dépôt du calculateur

La ligne « Git (inti) » est remplie à chaque vérification de la connexion, puis toutes les deux
minutes, après un `git fetch` sur le calculateur : un `git pull` fait ailleurs (dans un terminal)
y apparaît donc aussi. « Relire les branches » le fait tout de suite.

- `git pull` et `git pull --rebase` tournent sans invite (pas de mot de passe demandé, qui
  bloquerait l'appel ssh), avec une limite de 5 minutes.
- L'interface demande confirmation, et prévient quand des runs sont encore actifs : un build
  ou un bench en cours pourrait lire des sources modifiées en cours de route.
- Un conflit **annule** l'opération (`git merge --abort` ou `git rebase --abort`) : le dépôt
  reste tel qu'il était, et une fenêtre montre la sortie de git.
- Si le commit a changé, la connexion est revérifiée et les options du script sont relues.

### Nettoyer les builds

Une fois `compile_all.sh` terminé, un répertoire de build garde ce dont seule la compilation
avait besoin : les fichiers objets (environ la moitié de la taille d'un build : 172 Mio de `.o`
pour 124 Mio d'exécutables dans un build `zero_any` avec ses validations), leurs fichiers de
dépendances, les en-têtes précompilés, les bibliothèques statiques. « Nettoyer les builds… », à
côté de « Builds à jour », liste chaque build configuré de la racine des builds
(`<racine>/cmake-build-<nom>/<arch>`, toutes architectures) avec ce que son nettoyage
libérerait, sa taille totale et son dernier nettoyage ; les builds qui ont quelque chose à
libérer sont cochés.

- **Supprimés** : `*.o`, `*.obj`, `*.o.d`, `*.gch`, `*.pch`, `*.a`.
- **Gardés** : les exécutables, les bibliothèques partagées (un exécutable peut en charger une
  par son RPATH), `build.ninja`, `CMakeCache.txt`, `.ninja_log`, `.ninja_deps`, les sources
  générées (`Unity/`, le build stamp). Le build reste un build : le prochain `compile_all.sh`
  recompile tout et refait les liens, sans reconfigurer.
- L'interface demande confirmation, et prévient quand un run `compile_all.sh` est encore
  actif : nettoyer un build qu'il compile le fait échouer.
- **« Builds à jour » après un nettoyage.** `ninja -n` voudrait refaire chaque objet manquant :
  tout build nettoyé serait « pas à jour ». Le nettoyage lance donc d'abord ce même `ninja -n`
  et écrit son verdict dans `.shrink_gui_cleaned`, dans le répertoire du build. Jusqu'à la
  compilation suivante (un `.ninja_log` plus récent que ce fichier), la vérification de
  `run.sh` juge un build nettoyé sur ses sources : à jour s'il l'était au nettoyage et
  qu'aucune source ou en-tête C/C++, aucun `CMakeLists.txt` ni fichier `*.cmake` / `*.in` du
  dépôt (`CMAKE_HOME_DIRECTORY`) n'est plus récent que ce fichier ; sinon pas à jour, avec la
  raison (« cleaned, chunk/foo.h changed since »). Un nettoyage sans `ninja` sur le nœud de
  login, ou d'un build sans exécutable, note « non vérifié » : le build compte comme pas à
  jour jusqu'à sa prochaine compilation.
- Après une recompilation partielle (un seul `--target`), les builds des autres cibles n'ont
  plus d'objets et la marque a disparu : la vérification les voit pas à jour. Recompilez-les,
  ou réglez la vérification sur « avertir ».

## 6. Adapter l'interface au site

Ce qui dépend du site est dans un fichier TOML, le premier trouvé de :

1. le fichier nommé par la variable d'environnement `SHRINK_GUI_SITE` ;
2. `~/.config/shrink_gui/site.toml` (`$XDG_CONFIG_HOME/shrink_gui/site.toml`) ;
3. `python/shrink_gui/sites/cea_inti.toml`, inti du CEA, le défaut.

Pour en écrire un, copier un exemple dans `~/.config/shrink_gui/site.toml` et l'éditer :
`sites/cea_inti.toml` (`ccc_msub`, `#MSUB`, `ccc_mprun` ; chaque clé commentée) ou
`sites/slurm_example.toml` (Slurm standard : `sbatch`, `#SBATCH`, `scancel`, sans mode détaché).

| table | contenu |
|---|---|
| `[site]` | le nom affiché dans l'interface, l'hôte ssh, le dépôt, le dossier des runs, la racine des builds, la partition au démarrage |
| `[batch]` | l'ordonnanceur : libellé du mode, commandes de soumission, d'annulation et des QoS, motif du numéro de job, préfixe des directives et gabarits de leurs lignes (nom, durée, sortie, erreur, QoS, conditions de démarrage Slurm) |
| `[detached]` | la commande du mode détaché et ses options de durée, de QoS et de mémoire ; absente si le site n'en a pas |
| `[qos]` | les limites des QoS en attendant que la vérification de la connexion les lise |
| `[partitions.<nom>]` | libellé, architecture, directives, lanceur, options du mode détaché, mémoire par cœur (`mem_per_core`, en Mo) |
| `[discovered]` | les gabarits des partitions que liste `[batch] partition_info` (`ccc_mpinfo`, ``sinfo -o '%P %c %D %a'``) et que `[partitions]` ne décrit pas : directives, lanceur et options du mode détaché avec `{name}` et `{cores}` (les cœurs d'un nœud), un motif sur le nom pour les partitions ARM (`arm`, les autres sont x86) et un pour celles à ne pas proposer (`skip`) |
| `[defaults."<programme>".<arch>]` | les valeurs par défaut des options par programme et architecture (`{build_root}` est celle du site) |

Les partitions que liste la machine sont lues à chaque vérification de la connexion et mémorisées
pour le démarrage suivant ; une partition à la fois dans la table et dans `[partitions]` garde
l'entrée du fichier de site. Ce que la fenêtre lira se vérifie sur le calculateur, depuis le
répertoire `python/` du dépôt : `ccc_mpinfo | python3 -m shrink_gui.partitions`.

Un fichier inutilisable (syntaxe, clé inconnue ou manquante, champ de gabarit inconnu) arrête
la fenêtre avec un message qui nomme le fichier et la clé. Le fichier est lu par `tomllib`
(Python 3.11+), `tomli` s'il est installé, sinon par un petit lecteur intégré du sous-ensemble
qu'utilisent les exemples.

Les jobs batch sont des jobs Slurm : l'interface les suit par `squeue`, et les conditions de
démarrage sont des options Slurm (`--dependency`, `--begin`).

Ce qui dépend du dépôt reste dans `python/shrink_gui/config.py` :

| nom | contenu |
|---|---|
| `PROGRAMS` | les programmes : script, répertoire de travail, lecture des options, motifs d'avancement et de sortie |
| `PRESETS["local"]`, `LOCAL_DEFAULTS` | cette machine : sa « partition », son dépôt et son dossier des runs |
| `LOCAL_SHELL` | comment le helper tourne sur cette machine (`bash -c`, ou `wsl.exe -e bash -c` sous Windows) |
| `SHRINK_GUI_SSH` (variable d'environnement) | le binaire ssh à utiliser (défaut `ssh`) |

Les valeurs saisies dans la fenêtre sont mémorisées entre deux sessions (QSettings). La langue
se change en haut à droite (français ou anglais).

## 7. Tests

```sh
pip install ".[test]"   # pytest et PySide6, depuis la racine du dépôt
cd python && python3 -m pytest shrink_gui/tests -q
```

La CI les lance aux versions que fixe `.github/python-tests-requirements.txt`
(`pip install --require-hashes -r .github/python-tests-requirements.txt`). Les tests tournent sans écran (`QT_QPA_PLATFORM=offscreen`) contre un faux calculateur local :
de faux `ssh`, `ccc_msub`, `squeue`, `ccc_mdel`, `ccc_mprun`, `ccc_mqinfo` et `ccc_mpinfo` (`tests/fakes`), avec
le fichier de site d'inti quel que soit le contenu de `~/.config` ; `test_site.py` fait aussi
tourner un site Slurm standard (faux `sbatch` et `scancel`).
Ils sont sautés si PySide6 n'est pas installé.

## 8. Limites

- C'est un prototype, écrit pour les machines du TGCC ; un autre site écrit son fichier de
  site (§6). L'ordonnanceur doit être Slurm en dessous (`squeue`, `--dependency`, `--begin`).
- Une seule connexion à la fois. L'interface n'ouvre pas la connexion maître elle-même.
- Plusieurs nœuds (§3) : le dossier des builds `$CHUNK_BUILD_ROOT` (`compile_all.sh`,
  `multi_launch_stress.py`), le dossier de sortie de `bench_and_test.py` et
  `$CCCWORKDIR/thread_speedup/` (`thread_speedup.py`) doivent être sur un système de fichiers
  partagé par tous les nœuds (les réservations y sont des dossiers). Chaque job
  demande la même durée (-T) qu'un job seul. Un job qui échoue laisse les autres continuer,
  sauf avec `multi_launch_stress.py` (§3) ;
  ses configurations (ses exécutables) ne sont pas reprises par eux.
- « Cette machine » depuis Windows (`wsl.exe`) n'est pas couverte par les tests (ils tournent
  sous Linux). WSL peut arrêter une distribution quand plus aucune de ses fenêtres n'est
  ouverte : en garder une ouverte pendant un run.
