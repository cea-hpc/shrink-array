# Géométrie dynamique et rechunk adaptatif

> English version: [adaptive_rechunk.md](adaptive_rechunk.md).

> État : fin septembre 2026, pour les trois variantes (`zero`, `zero_or_value`, `zero_any`). Les chiffres
> viennent de `shrink_bench` sur Grace (64 threads, `OMP_PROC_BIND=close`,
> `OMP_PLACES=cores`), avec la mémoire mesurée exactement et les temps comparés sur un même
> binaire : voir [mesures_performance_fr.md](mesures_performance_fr.md). En cas de doute,
> c'est le code qui fait foi.

***

## 1. Le principe

En **géométrie statique** (les cibles `_256`, `_1024`, ou la seule taille de `-DCHUNK_SIZE=…`),
la taille des chunks est une constante de compilation. En **géométrie dynamique**
(`-DCHUNK_DYNAMIC`, cibles `_dyn`), chaque tableau a sa propre taille, qu'il peut changer en
cours de run par un **rechunk** : la reconstruction complète de son stockage à une autre
taille.

L'intérêt : partir de **petits chunks** (64 éléments dans le banc, `SHRINK_BENCH_DYN_SIZE`),
qui compressent finement, puis **grossir** quand les métadonnées l'emportent sur ce que la
finesse fait gagner. Les objectifs, atteints pour `zero_or_value` et `zero_any` :

- **au départ**, consommer comme le statique à la même taille ;
- **à la fin**, consommer moins que le meilleur statique.

Trois acteurs : l'**advisor** estime la mémoire du tableau à chaque taille, le **décideur**
choisit s'il faut changer et vers quelle taille, et `rechunk_to()` fait la reconstruction.

## 2. L'advisor : estimer la mémoire à chaque taille

<tt>ChunkSizeAdvisor\<T\>\::analyze(arr)</tt> (`chunk_size_advisor.h`) produit une table : pour chaque
taille candidate, le nombre de chunks, le nombre de chunks matérialisés, et la mémoire
estimée (métadonnées + données matérialisées).

Les candidates : les rapports en puissances de deux (S×2 à S×16, S÷2 et S÷4), et entre ces
bornes tout multiple de 64 dont C / 64 a au plus `Options::grid_bits` bits significatifs
(`RechunkPolicy::advisor_grid_bits`, `--rechunk_grid_bits` dans le banc ; 2 par défaut : 192, 384, 768, 1536... : des pas de 50 % au plus ;
3 ajoute 320, 448, 640, 896... : des pas de 25 %). Seule la taille courante peut être inférieure à
64 (`Options::min_size`), et aucune ne dépasse `const_buffer_size`, la plus grande taille que
`rechunk_to()` accepte. Chaque ligne découpe le tableau en fenêtres de C éléments, lues sur les
chunks actuels :

- une fenêtre **dans une suite de chunks compressés à la même constante** est compressée :
  comptée exactement, à partir des seuls états des chunks ;
- une fenêtre qui **couvre un chunk matérialisé entier** est matérialisée ;
- une fenêtre qui **chevauche en partie un chunk matérialisé** (taille plus fine ou mal
  alignée) est tranchée en lisant les données, sur un **échantillon** des chunks matérialisés
  (65 536 au plus) : elle est compressée si elle ne contient qu'une valeur, et une valeur
  représentable. Pour `zero` et `zero_or_value`, c'est la première ou la seconde valeur ; pour
  **`zero_any`**, toute valeur, puisque chaque chunk enregistre sa propre seconde valeur.

Quand S divise C (S×2, S×3, S×4...), le dernier cas ne se présente jamais : la ligne est un
**repliement exact** de l'état réel des chunks. `advisor_demo` vérifie chaque ligne contre des
tableaux construits à ces tailles, depuis S = 256 et S = 1024.

Pourquoi 2 et pas 3 (shrink_bench zero_any_dyn, `--divisor 4`, 16 threads, mémoire en fin de
run) : 1 bit (puissances de deux seules) 2320 Mo, 2 bits 2317 Mo, 3 bits 2396 Mo. Les
prédictions sont aussi justes à 3 bits, mais la taille la moins chère est alors souvent un
petit pas (256 -> 384) dont le gain en métadonnées est refusé par le seuil de débit du
décideur (`coarsen_min_meta_rate`) ; le décideur ne se rabat pas sur la taille suivante, et deux
tableaux sont restés à 256.

La classification des chunks se fait à la volée, sans tableau de travail : jusqu'en
septembre 2026, chaque analyse allouait un octet et un pointeur par chunk (140 Mo pour un
tableau de 15,6 millions de chunks), et les analyses coûtaient 1 à 2 s sur un run de 6,5 s.
Elles coûtent maintenant ~0,7 s sur un run de `zero_or_value` de 8,4 s.

`CHUNK_LOG=advisor=debug` écrit la table complète de chaque tableau analysé à chaque passage
(celle d'un seul tableau avec `RechunkPolicy::trace_array`, `--rechunk_trace_array <nom>` dans le banc).

## 3. Le décideur : quand et vers où

`RechunkDecider::consider()` (`rechunk_decider.h`, `internal/rechunk_decider_inline.h`) est
appelé à chaque **passage** : toutes les `--advisor_period` itérations dans le banc
(par défaut `max(10, iter_max / 20)`, soit 100 pour 2 000 itérations ; 0 désactive). Il
prend la meilleure taille de la table, puis applique la politique (`RechunkPolicy`). La
bibliothèque ne lit aucun de ces réglages dans l'environnement : un programme renseigne les
champs ; le banc les expose en options (entre parenthèses) :

| réglage | défaut | rôle |
|---|---|---|
| `stability_ticks` | 3 | la meilleure taille doit rester la même pendant 3 passages |
| `cooldown_ticks` | 5 | au moins 5 passages entre deux rechunks d'un même tableau |
| `anti_reversal_ticks` | 30 | pas de retour vers une taille quittée depuis moins de 30 passages |
| `max_coarsen_factor` | **4** | un grossissement multiplie la taille par 4 au plus (`--rechunk_max_coarsen`) |
| `min_gain_bytes`, `min_gain_frac` | 8 Mo, 15 % | seuils de gain côté données (`--rechunk_min_gain_mb`) |
| `coarsen_gain_multiple` | 3 | un grossissement jugé sur les données doit gagner 3 fois le seuil |
| `coarsen_min_meta_gain_bytes` | 1 Mo | gain minimal côté métadonnées (`--rechunk_coarsen_min_meta_mb`) |
| `coarsen_min_meta_rate` | 250 Mo/s | gain de métadonnées par seconde de reconstruction estimée (`--rechunk_coarsen_min_meta_rate`) |
| `coarsen_trust_ratio` | 0,5 | apprentissage : un grossissement qui a rendu moins de la moitié de sa prévision interdit les suivants |
| `dry_run` | `true` | ne rien appliquer (le banc le met à `false` ; `--rechunk_dry_run` le garde) |
| `max_backoff_ticks` | 8 | un tableau dont le verdict est un « pas de mouvement » établi (déjà optimal, gain sous le seuil) n'est réanalysé qu'après 2, 4, puis jusqu'à 8 passages ; tout autre verdict le ramène à chaque passage (`--rechunk_backoff_max`, 0 ou 1 désactive) |
| `advisor_grid_bits` | 2 | les tailles candidates de l'advisor entre les puissances de deux, voir §2 (`--rechunk_grid_bits`) |
| `trace_array` | vide | les traces par tableau (ligne `churn` de `CHUNK_LOG=rechunk=debug`, table de l'advisor de `CHUNK_LOG=advisor=debug`) pour ce tableau seulement ; vide : tous les tableaux (`--rechunk_trace_array`) |
| `force_size`, `force_at`, `force_toggle`, `force_alt` | 0, 0, non, 64 | tests : rechunk de chaque tableau vers `force_size` à partir de l'itération `force_at`, quoi que dise l'advisor ; `force_toggle` alterne avec `force_alt` à chaque passage ; ignorés sous `dry_run` (`--force_rechunk`, `--force_rechunk_at`, `--force_rechunk_toggle`, `--force_rechunk_alt`) |

Un grossissement est accepté si **l'une** des deux branches passe : la branche
**métadonnées** (gain de métadonnées au-dessus de son plancher, et débit suffisant au regard
du coût estimé par `rechunk_cost_ms()`), ou la branche **données** (gain total au-dessus du
seuil multiplié). Depuis ce critère « gain par coût », `min_gain_bytes` ne suffit
plus à bloquer les grossissements : pour mesurer le coût des seules analyses, utiliser
`dry_run` (`--rechunk_dry_run`).

L'apprentissage mesure le gain d'un grossissement **à données constantes** : au passage
suivant, la ligne de l'ancienne taille dans la table (lignes plus fines) donne la mémoire
qu'aurait eue le tableau sans le rechunk, sur ses données actuelles. Comparer simplement
avant et après mélangeait le rechunk avec l'évolution des données pendant une période.

**Pourquoi un facteur 4.** Mesuré sur `zero_any` avec tous les tableaux confiés au décideur :

| facteur | rechunks | mémoire de fin | gain à données constantes / prévu |
|---|---|---|---|
| 2 | 44 | 6 729-6 737 Mo | 3 655 / 3 693 Mo (99 %) |
| **4** | **33** | **6 539-6 542 Mo** | 3 885 / 3 934 Mo (98,8 %) |
| 8 | 20 | 6 721-6 724 Mo | (non mesurable : l'ancienne taille sort de la table) |

La limite à 2 datait de deux mauvais grands sauts mesurés avant les corrections de
septembre 2026 (mesure `VmRSS` faussée, fuite des lignes de `zero_any`, repliements par copie).
À 4, l'ancienne taille reste dans les deux niveaux plus fins de la table, ce qui garde la
mesure à données constantes et la possibilité de revenir en arrière.

## 4. La reconstruction : `rechunk_to()`

`internal/array_chunk_rechunk_inline.h` (le remplissage : `internal/array_chunk_rechunk_refill.h`). Les étapes, avec leur nom dans la trace
`CHUNK_LOG=rechunk=debug` :

1. **prologue** : à l'ancienne géométrie, vider les écritures différées du tableau, puis
   compresser ses candidats en attente avant de les retirer des listes ;
2. **tmp create** : construire le nouveau stockage, à la nouvelle taille ;
3. **refill** : le remplir en parallèle (ordonnancement `guided,16`).
   Un nouveau chunk dont toutes les sources sont à la première valeur est sauté. Un nouveau
   chunk dont toutes les sources étaient compressées est **replié** tout de suite. Pour
   **`zero_any`**, si toutes ses sources sont à la **même** seconde constante, elle est
   **installée directement**, sans tampon ni copie (la copie suivie d'un repliement laissait
   jusqu'à 640 Mo de pages touchées par tableau) ;
4. **flush+swap** : échanger les identités entre l'ancien et le nouveau stockage ;
5. **tmp teardown** : détruire l'ancien stockage ;
6. **old-pool drain** : vider les réserves de l'ancienne taille ;
7. **slab sweep** : remettre les slabs devenus vides à l'arène des valeurs, toujours résidents :
   les rechunks et les écritures suivants les réutilisent sans défaut de page.
   `CHUNK_RECHUNK_SWEEP_ADVISE=1` rend plutôt leurs pages au système
   ([reglages_developpeur_fr.md](reglages_developpeur_fr.md)).

`rechunk_to()` refuse, avec un avertissement, un appel dans une région parallèle ou une taille
invalide (ni puissance de deux ni multiple de 64, ou trop grande). Si ses tables ne peuvent pas être
allouées, il lève `std::bad_alloc` et le tableau garde ses éléments et sa taille de chunk ;
`RechunkDecider` renonce alors au rechunk avec un avertissement ([api_fr.md](api_fr.md), section 3).

Chaque variante libère chaque ancien chunk dès qu'il est recopié (`release_buffer()` : le
tampon retourne à la réserve, le chunk à la première constante ; un chunk à une seconde
constante pointe sur des données partagées et n'est pas touché) et, avec l'allocateur rapide
sous threads, reconstruit **par tranches** (16 au plus, moins pour un petit tableau ; `BitArray`,
compacté bit à bit, garde une seule passe). Entre deux tranches, les réserves de l'ancienne taille
sont vidées et les slabs vidés recyclés pour la tranche suivante, y compris dans la **réserve
partagée** quand l'ancien stockage s'y trouve : sans cela, la mémoire de l'ancien stockage restait
acquise jusqu'à la fin de la reconstruction (sur `rechunk_validation`, pic de la reconstruction 78 →
22 Mo). Mesuré sur `zero` à 64 threads : pic de +6,9 Go en une passe, +1,7 Go avec 16 tranches. Sur
`zero_or_value` (x86-64, 2 threads, 10^8 éléments, 1 000 itérations, trois runs chacun, novembre
2026), le pic du run passe de 1 772 à 1 724 Mo : un rechunk d'un stockage qui a ses propres slabs
ajoute 0 à 60 Mo au lieu de 65 à 196 Mo. Le premier rechunk d'un tableau part encore de la réserve
partagée (affinité paresseuse, section 5), dont les slabs ne se vident pas ; le mode immédiat n'y a
pas fait mieux (pic 1 732 Mo). Le pic de `zero_any`, sur ce banc, est celui de l'initialisation :
ses rechunks matérialisent peu.

## 5. Les allocateurs par tableau (affinité)

Un tableau dont les métadonnées dépassent 16 Mio (`CHUNK_ALLOC_AFFINITY_MIN_BYTES`) peut
avoir son **propre jeu d'allocateurs** (une clé d'affinité), par rang et par taille. Ses
tampons ne partagent alors aucun slab avec un autre tableau : quand il est reconstruit ou
détruit, ses slabs se vident entièrement et retournent à l'arène des valeurs, où les allocations
suivantes les réutilisent.

Le prix : un slab entamé par couple (rang, tableau, taille). Avec les slabs de 1 Mio de l'ancien
plancher de seize pages (pages de 64 Kio), c'était ~780 Mio sur les 16 tableaux du banc à 64 threads ;
les slabs y font maintenant 256 Kio, le quart.

D'où deux modes, fixés par variante :

| mode | quand un tableau reçoit sa clé | défaut pour | pourquoi |
|---|---|---|---|
| **paresseux** | à son premier rechunk | `zero_or_value`, `zero_any` | ils sont surtout faits de métadonnées : un départ sans jeux par tableau consomme exactement comme le statique (`zero_any` : 11 590 Mo après l'initialisation, contre 12 435 Mo en mode immédiat) |
| **immédiat** | à sa création | `zero` | `zero` est surtout fait de données, et sa reconstruction par tranches ne rend la mémoire au fil de l'eau que si l'ancien stockage a ses propres slabs. En mode paresseux, le premier rechunk part de slabs partagés, qui mêlent les blocs de plusieurs tableaux et ne se vident pas : +6,0 Go sur 39,3 Go. Pic de `zero` : 41,2 Go en immédiat, 45,6 Go en paresseux, pour la même mémoire de fin |

Ce choix a été mesuré contre l'autre mode (Milan, `shrink_bench` int64 dyn, 64 threads, trois
runs chacun, octobre 2026) : `zero` en mode paresseux prend +9,8 % de temps, +14,6 % au pic et
+11,8 % en fin ; `zero_any` en mode immédiat +7,4 % au pic ; `zero_or_value` est identique dans
les deux.

## 6. Ce qui doit disparaître avec l'ancien stockage

Un rechunk construit le nouveau stockage sous un **nouvel identifiant de tableau**
(`array_id`) et détruit l'ancien. Tout ce qui était indexé par l'ancien identifiant doit être
**libéré**, pas seulement vidé. Deux fuites de ce type ont été corrigées en septembre 2026 :

- **`zero_any`** : les lignes de métadonnées par chunk (type de constante, 1 octet ; seconde
  valeur, `sizeof(T)` octets par défaut) étaient vidées par `clear()`, qui garde la capacité. Sur le
  banc avec les 15 tableaux rechunkés : 10 276 → 6 730 Mo en fin de run ;
- **les trois variantes** : l'indicateur « en liste de compression » (1 octet par chunk)
  n'était jamais libéré. `zero_any` −0,52 Go, `zero` −0,75 Go.

Par ailleurs, le **seuil de déclenchement des passes de compression** et le **budget des
réserves**, calculés à partir du nombre total de chunks, sont maintenant recalculés aussi à la
destruction d'un stockage, et plus seulement à sa création. Sans effet mesurable sur le temps, mais les seuils
correspondent de nouveau à la géométrie réelle.

## 7. Résultats

Mémoire (Go) sur `shrink_bench`, 64 threads, tous les tableaux confiés au décideur (le
défaut du banc ; `--advise_five` revient aux cinq tableaux historiques) :

| variante | statique 64 (fin) | dynamique sans advisor (fin) | **dynamique avec advisor (fin)** | statique 256 (fin) |
|---|---|---|---|---|
| `zero_any` | 12,7 | 12,7 | **6,0** | 7,3 |
| `zero_or_value` | 21,4 | 21,4 | **16,3** | 17,3 |
| `zero` | 43,6 | 44,6 | **40,3** | 40,2 |

Coût en temps de l'advisor, mesuré sur **un même binaire** (moyennes sur 3 tours) :

| `zero_or_value` dynamique | temps | coût |
|---|---|---|
| sans advisor (`--advisor_period 0`) | 8,38 s | — |
| analyses seules (`--rechunk_dry_run`) | 9,07 s | +0,69 s |
| analyses et rechunks (30) | 11,43 s | +2,36 s |

Pour `zero_any`, le coût des rechunks (33) va de 1 à 3,5 s selon les séries de mesures. Pour
`zero_or_value`, les intervalles qui suivent les rechunks sont aussi rapides que ceux d'avant : le coût
se limite aux reconstructions.

## 8. Limites connues

- **`zero` après son rechunk : plus lent que la taille où il arrive, ce n'est plus le cas.** `zero`
  dynamique tournait 1,5 à 2 fois moins vite par itération que le statique 1 024 après le passage
  à 1 024, et l'on accusait l'état laissé par la reconstruction. Les analyses de l'advisor à chaque
  passage en faisaient l'essentiel (octobre 2026, inti, aarch64, LLVM, 64 threads : +22 % -> +7 %
  avec `max_backoff_ticks`). Remesuré en taille réelle en novembre 2026 (inti, 72 threads, GCC,
  `OMP_PROC_BIND=true`, `--mode perf --iter_max 4000`, meilleur de 3,
  `diag_zero_rechunk_slowdown.py`), face au statique 1 024 sur les mêmes itérations :

  | `zero` dynamique | temps / itération | mémoire résidente |
  |---|---|---|
  | sans advisor (reste à 64, aucun rechunk) | 1,03 | 1,10 |
  | forcé à 1 024 à l'itération 1 700 (`--force_rechunk 1024 --force_rechunk_at 1700`) | **1,03** | 1,04 |
  | le choix de l'advisor (768, dernier rechunk à l'itération 1 700) | 1,05 | 1,03 |

  Un rechunk vers 1 024 ne coûte rien de plus que les 3 % du build dynamique lui-même, rechunk ou
  non. Aucun signe d'un mauvais état non plus : aucun bloc libéré par un rang qui ne possède pas
  sa slab (`parked_foreign` à 0), même IPC (4,4) et même part des échantillons dans la barrière
  OpenMP (environ 14 %) que le statique. Ce qui reste est le choix de l'advisor : il prend 768,
  taille à laquelle `arr3`, `arr4` et `arr5` font du va-et-vient (99, 72 et 68 matérialisations
  par itération, environ 430 tampons libérés par itération contre 5 pour le statique), `arr4` et
  `arr5` continuent de se densifier (+9 à +10 % de chunks matérialisés résidents après le
  rechunk), et 768 ne tient pas moins de mémoire que 1 024 : voir le point suivant. Inexpliqués :
  les 4 % de mémoire résidente qu'un build dynamique forcé à 1 024 tient de plus que le statique
  1 024.
- **Le modèle est statique.** L'advisor juge sur l'état présent des chunks, pas sur les
  écritures à venir. Un calcul qui écrit beaucoup dans des zones constantes peut faire regretter
  un grossissement : c'est le rôle de l'apprentissage (`coarsen_trust_ratio`) et de
  l'anti-retour. Sur ce banc en taille réelle (voir le point précédent), l'advisor installe
  `zero` à 768 sur des tableaux qui continuent de se densifier : environ 2 % par itération et
  aucune mémoire gagnée face à 1 024, les matérialisations se voyant dans la ligne `churn` de
  `CHUNK_LOG=rechunk=debug`.
- **Les tableaux de booléens du banc** : `array_bool` et `array_bool_bits` restent à leur
  géométrie de naissance, sauf si `--advise_bool` les confie au décideur, pour que les deux
  conteneurs de booléens soient comparés tels quels. Le rechunk de `Array<bool>` est vérifié
  par `rechunk_validation` (`bool-grow`, `bool-shrink`, `bool-uneven`, `bool-sliced`, toutes
  variantes), celui d'`BitArray` par `bits_container_validation` (`zero_or_value` en dyn).
- **Le pic n'est pas toujours celui de la géométrie de départ** : un run dynamique qui part
  de 64 a la mémoire du statique 64 après son initialisation ; ses rechunks rendent ensuite
  de la mémoire (la mémoire résidente redescend) ou freinent sa croissance. Le pic du run
  n'est celui de la géométrie de départ que s'il tombe à l'initialisation ; là où la mémoire
  croît pendant le run, le pic reste en dessous. Mesuré avec `top` et `smaps_rollup`
  (x86-64, 8 threads, `shrink_bench` `--multiply 10 --iter_max 1000 --advisor_period 2`,
  contre le même binaire avec `--rechunk_dry_run`, novembre 2026) : `zero_any` redescend de
  481 à 303 Mio après ses rechunks et finit à 238 Mio au lieu de 545, son pic étant celui de
  l'initialisation (582 Mio) ; `zero_or_value` culmine à 1 342 Mio au lieu de 1 523, `zero`
  à 2 531 Mio au lieu de 2 736.
