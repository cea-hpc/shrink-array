# Aperçu de l'API

> English version: [api.md](api.md).

> Novembre 2026. Ce qu'un programme appelle, sur une seule page, regroupé par tâche. Les détails (paramètres, préconditions, complexité) sont dans la référence Doxygen
> (`cmake --build build --target doc`), où l'on peut chercher ces noms. L'utilisation en situation :
> [getting_started_fr.md](getting_started_fr.md).

***

Tous les noms sont dans l'espace de noms `shrink_array`, `build_config` et `chunk_config` compris ; ceux de la bibliothèque d'allocation sont dans `fast_alloc`. Les macros commencent par CHUNK_ ou FAST_ALLOC_.

## 1. Démarrer et arrêter la bibliothèque

| appel | en-tête | quand |
|---|---|---|
| `Runtime::init(true)` | `chunk/runtime.h` | facultatif, une fois, avant le premier tableau, pour choisir les blocs (`true` : gros blocs d'allocation) ; sans lui, le premier tableau lance `init(true)` |
| `release_chunk_pools()` | `chunk/runtime.h` | facultatif, une fois, à la fin ; tant qu'un tableau vit encore (global ou `static`), il ne fait que vider les listes libres |
| `Runtime::shutdown()` | `chunk/runtime.h` | facultatif, juste après `release_chunk_pools()` ; sans effet tant qu'un tableau vit |
| `Runtime::force_compression()` | `chunk/runtime.h` | pour compresser maintenant les candidats en attente du thread appelant, pour une mesure ou un point de reprise ; **(S)** : aucun autre thread n'écrit pendant ce temps (chaque thread d'une équipe au repos l'appelle pour sa propre liste) ; avec `CHUNK_PHASES=between`, sans effet dans une région |
| `Runtime::chunk_stats()` | `chunk/runtime.h` | affiche les compteurs `CHUNK_STATS` (sans effet dans les autres builds) |

## 2. Les conteneurs

| classe | en-tête | compresse les chunks uniformes à… |
|---|---|---|
| `zero::Array<T, IntType = int>` | `chunk/zero_array.h` | `T{}` |
| `zero_or_value::Array<T, IntType = int>` | `chunk/zero_or_value_array.h` | `T{}` ou la seconde valeur du tableau |
| `zero_any::Array<T, IntType = int>` | `chunk/zero_any_array.h` | `T{}` ou n'importe quelle valeur, chunk par chunk |
| `pattern::Array<T, IntType = int>` | `chunk/pattern_array.h` | comme `zero_any`, et un chunk qui est un motif partagé plus un décalage (une connectivité ; builds `zero_any`, types d'au plus 4 octets avec `CHUNK_SECOND_VALUE_INDEXED`) |
| `BitArray` | `chunk/bit_array.h` | `bool`, stocké sur un bit par élément (builds `zero_or_value`) |

`IntType` est le type d'indice : `long` pour plus de 2³¹ éléments. La variante compilée est
celle de la bibliothèque liée (`shrink_array::zero_any`, ...) ; `chunk_config::use_zero`,
`chunk_config::use_zero_or_value` et `chunk_config::use_zero_any` indiquent laquelle, à la compilation.

Un élément relit les bits écrits : les valeurs se comparent avec `same_value()`, bit à bit pour
`float`, `double`, `std::complex` et `std::array` (`-0.0` n'est pas `+0.0`), avec `==` pour les
membres d'un agrégat. `ValueIdentity<T>` (`chunk/value_identity.h`) est le point de
personnalisation qui change cela pour un type : le spécialiser (avec aussi un `less()` pour
`zero_or_value`), ou écrire
`CHUNK_VALUE_IDENTITY(Point3, x, y, z);` après le type, tous les membres dans l'ordre, pour garder
le signe d'un membre nul ([prise en main](getting_started_fr.md)).

## 3. Opérations du conteneur

Les opérations d'un `std::vector`, avec les différences importantes. **(S)** marque un point
séquentiel : à appeler hors de toute région parallèle, ou dans une région depuis un seul thread
pendant que les autres laissent les tableaux en paix ([prise en main, §5](getting_started_fr.md)) ;
il invalide les proxys du tableau.

| opération | membres | remarques |
|---|---|---|
| construction | `(n)`, `(first, last)`, `{a, b, c}`, copie (profonde), déplacement ; `(n, CompressOnly{...})` (`zero_any`) | un nouveau tableau lit `T{}` et n'alloue rien |
| taille | `size()`, `empty()`, `capacity()` | |
| lecture | `operator[](i) const`, `at(i) const`, `front()`, `back()`, `operator()(i) const` | renvoient un `T` |
| écriture | `operator[](i)`, `at(i)` | renvoient un proxy d'écriture (§4) |
| référence brute | `operator()(i)` (non const) | un `T&` dans le tampon : **seulement sur un chunk matérialisé**, contourne la bibliothèque |
| préallocation | `alloc_chunk(i)`, `alloc_chunk(i, rank)` | matérialise le chunk de l'élément `i` s'il est compressé, en gardant ce qu'il lit (`T{}`, ou la seconde valeur à laquelle il était compressé) ; la boucle qui suit peut alors écrire par `operator()(i)`. Sans cet appel, `a(i) = v` sur un chunk compressé est hors contrat : les builds de contrôle (Debug, `CHUNK_CHECK_OPTIM`) s'y arrêtent ; en release, l'écriture provoque une faute, sauf sur un chunk à motif de `pattern::Array`, où elle change en silence tous les chunks de même motif. Appelable dans une région parallèle, chaque thread sur ses propres chunks (`rank` : celui du thread appelant, sa réserve de tampons) |
| agrandir, réduire **(S)** | `resize(n)`, `reserve(n)`, `clear()`, `shrink_to_fit()` | `shrink_to_fit()` replie aussi chaque chunk devenu constant ; un `n` négatif (ici et au constructeur) lève `std::length_error`, comme `std::vector` |
| capacité | `reserve(n)` puis `push_back(v)` | la place dure jusqu'au prochain `resize()`, `assign()` ou `clear()`, qui ramènent le stockage à la taille demandée (`std::vector` garde sa capacité) : réserver après eux |
| ajout | `push_back(v)`, `emplace_back(...)`, `pop_back()` | **(S)** seulement au-delà de la capacité, qui double alors |
| destruction | `~Array()` | **(S)** pour un tableau que plusieurs threads ont écrit ; un thread peut détruire dans une région un tableau de travail qui lui est propre |
| remplacement **(S)** | `assign(n, v)`, `assign(first, last)`, `swap(other)`, `operator=` | |
| itération | `begin()`, `end()`, `cbegin()`, `rbegin()`, `rend()` | itérateurs const à accès aléatoire, par valeur |
| compression **(S)** | `compress()` | une passe de compression complète, immédiate : les chunks en file, puis une relecture de tout le tableau pour les chunks constants qu'aucune écriture n'avait mis en file. Dans une région parallèle, `zero::Array` et `zero_any::Array` (chaque thread sur son propre tableau) : pas de relecture, les chunks que ce thread a mis en file. `zero_or_value::Array` : toute l'équipe l'appelle sur le même tableau, se partage la relecture, et laisse les chunks en file à la passe suivante ; aucun autre thread ne doit écrire dans le tableau tant que toute l'équipe n'en est pas revenue. Avec `CHUNK_PHASES=between`, il ne fait rien dans une région. `make_block_compression()` prend les chunks en file sans relecture, et est refusé dans une région. `compress_all()` ([phases.h](../chunk/public/chunk/phases.h)) prend les chunks en file de tous les tableaux, sans relecture |
| libérer les secondes valeurs **(S)** | `reclaim_second_values()` (statique) | libère les secondes valeurs qu'aucun chunk d'aucun `zero_any::Array<T>` ou `pattern::Array<T>` n'utilise plus, pour que leurs identifiants soient réutilisés ; renvoie leur nombre (`zero_any::Array` ; `pattern::Array`, dont les motifs inutilisés sont libérés aussi) ; un point séquentiel sur **tous** les tableaux du type, voir plus bas |
| statistiques | `stats()`, `written_chunk_count()`, `written(i)` ; `second_value_stats()` (statique, `zero_any`) | pourcentage et nombre de chunks qui détiennent un tampon (avec `CHUNK_LOG=compress=info`, chaque tableau journalise aussi une ligne à sa destruction) ; `written(i)` : si le chunk de l'élément `i` en détient un ; `second_value_stats()` : les identifiants de secondes valeurs du type d'élément, voir l'exemple plus bas |
| géométrie | `chunk_size()`, `rechunk_to(n)` **(S)** | `rechunk_to()` seulement dans les bibliothèques `_dyn` (sans effet dans les statiques) ; hors de toute région seulement : refusé dans une région, avec un avertissement |

`zero_or_value` seulement : `set_second_value(v)` **(S)**, de préférence avant les écritures, et
`second_value()`. Sur un tableau déjà écrit, les chunks compressés à l'ancienne seconde valeur
reprennent un tampon ; `set_second_value(T{})` revient à aucune seconde valeur.

`zero_any` seulement : `Array(n, CompressOnly{v1, v2, ...})` -- ou `CompressOnly(valeurs)` depuis
un `std::vector`, un `std::span` -- restreint les valeurs auxquelles un chunk peut être compressé :
`T{}` et celles de la liste. Un chunk uniforme à une autre valeur reste matérialisé, comme quand
les identifiants de secondes valeurs sont épuisés, et n'enregistre rien. Entre `zero_or_value`
(une seconde valeur par tableau) et `zero_any` (toute valeur), pour un tableau dont on connaît les
constantes : quelques constantes physiques, une valeur de bord, et aucune des valeurs uniformes
transitoires que traverse un calcul. Une liste vide, c'est `zero_any` tel quel. Les valeurs se
comparent avec `same_value()` (`-0.0` n'est pas `+0.0`). La liste suit le contenu du tableau :
une copie, une affectation par copie, un déplacement, `swap()` et un re-chunk la prennent ;
`resize()`, `assign()` et `clear()` la gardent ; `import_array()` et `import_chunk()` appliquent
celle de la cible (une constante hors liste est importée en éléments). `compress_only_values()`
la renvoie (vide : pas de restriction).

**Exemple : un champ de température (`array_temp` de shrink_bench).** Le tableau `array_temp` du
benchmark ([bench_array.h](../examples/shrink_bench/bench_array.h)) est le cas pour lequel
`CompressOnly` est fait. Le champ est surtout à la température ambiante, avec des bandes à 0 (pas
de matière), des bandes préchauffées et une zone de fusion. À chaque itération, un front en
parcourt une partie à une valeur uniforme qui change d'une itération à l'autre. Un `zero_any` tel
quel enregistrerait chaque valeur du front comme nouvelle seconde valeur, détenue par les chunks
que le front a laissés uniformes, puis rematérialiserait ces chunks au passage suivant : un
identifiant par itération, jusqu'à la capacité du type. Avec les trois constantes connues en
liste, ces chunks restent matérialisés et n'enregistrent rien :

```cpp
using shrink_array::CompressOnly;
using shrink_array::zero_any::Array;

Array<double> temp(n, CompressOnly{293.15, 773.15, 1673.15}); // ambiante, préchauffe, fusion

const auto before = Array<double>::second_value_stats().handed_out;
// ... la boucle en temps écrit temp[i] ...
long materialised = 0;
for (long i = 0; i < static_cast<long>(temp.size()); i += temp.chunk_size())
{
    materialised += temp.written(i); // false : compressé, à 0 ou à une valeur de la liste
}
const auto registered = Array<double>::second_value_stats().handed_out - before;
```

`written(i)` dit si le chunk de l'élément `i` détient un tampon. `second_value_stats()` rend un
`SecondValueStats`, qui compte par type d'élément, sur tous les `zero_any::Array<double>` et `pattern::Array<double>` du programme :
`handed_out` est le nombre d'identifiants distribués jusque-là, `in_use()` ceux qu'un chunk peut
encore détenir, `capacity` la limite, et `exhausted` les nouvelles valeurs refusées faute
d'identifiant (leurs chunks sont restés matérialisés). Le benchmark affiche les deux en fin de run
(`print_temp_report()` dans [shrink_bench.cpp](../examples/shrink_bench/shrink_bench.cpp)) ;
`CHUNK_BENCH_COMPRESS_ONLY=0` construit `array_temp` sans la liste, sur les mêmes données, pour
comparer ([réglages développeur](reglages_developpeur_fr.md)).

**`reclaim_second_values()` : une précondition sur tout le type.** Les autres opérations **(S)**
concernent un tableau ; celle-ci est statique et libère les secondes valeurs de tous les
`zero_any::Array<T>` et `pattern::Array<T>` du programme, qui les partagent, quel que soit leur
type d'index. Pendant qu'elle s'exécute, **aucun thread ne doit écrire dans un
`zero_any::Array<T>` ou un `pattern::Array<T>` ni le compresser**, pas seulement dans les tableaux
de l'appelant : dans un code où plusieurs modules ont leurs propres `zero_any::Array<double>`, le
point séquentiel doit valoir pour tous.

- *Hors contrat, l'erreur est silencieuse* : un chunk compressé pendant la libération peut
  garder un identifiant qu'elle libère puis attribue à une autre valeur ; ce chunk lit alors
  l'autre valeur, sans plantage ni message.
- *Ce qui est refusé, dans tous les builds* : un appel dans une région parallèle du thread
  appelant, pendant un re-chunk, ou quand l'index des secondes valeurs est dégradé (elle renvoie
  0). Les threads que l'appel ne voit pas ne sont pas détectés : un pool `std::thread` ou TBB
  hors du contrat de phase, ou une équipe OpenMP lancée par un autre thread hôte. Sous le
  backend std, les threads de l'application sont vus entre `begin_parallel_phase()` et
  `finalize_parallel_phase()` : l'appel y est refusé.
- *Ce qui le détecte* : les builds de contrôle (Debug, `CHUNK_CHECK_OPTIM`) s'arrêtent sur toute
  recherche ou tout enregistrement de seconde valeur qui chevauche une libération. Faites
  tourner l'application une fois dans un build de contrôle avec ses appels de libération ; les
  builds release ne paient rien et ne vérifient rien.
- *Surveiller les identifiants* : `zero_any::Array<T>::second_value_stats()` (statique, à tout
  moment, depuis tout thread) renvoie les identifiants en usage face à la capacité -- au-delà,
  les chunks à une nouvelle constante restent matérialisés, comptés dans `exhausted` --, les libres, les libérations faites et ce qu'elles ont libéré, les libérations
  refusées par cause (un appel refusé renvoie 0 comme un appel qui n'a rien à libérer) et si
  l'index est dégradé (toute libération est alors refusée et les identifiants ne font que
  croître). Relevé aux points de contrôle de l'application, le rapport `in_use()` / `capacity` sert
  d'alerte précoce.

Absents : `data()`, les itérateurs mutables, `insert` / `erase` au milieu, un tri en place.

**Erreurs.** `at()` hors bornes, `front()` et `back()` sur un tableau vide lèvent
`std::out_of_range`, une taille négative `std::length_error` ; le tableau est inchangé. **Manquer
de mémoire est fatal** : une écriture dans un chunk compressé peut demander un buffer, et quand le
système le refuse le programme s'arrête avec un message, quel que soit le thread, sans exception à
attraper. Cela vaut aussi à la fin d'une phase, où les écritures différées sont rejouées et peuvent
aussi avoir besoin de buffers. Une compression qui manque de mémoire l'arrête aussi, sauf là où `compress()` lève
`std::bad_alloc` : les éléments sont alors inchangés. `reclaim_second_values()` la lève, sans avoir
rien libéré. `resize()`, `reserve()`, `push_back()` et les constructeurs lèvent `std::bad_alloc` quand
les tables par chunk du tableau ne peuvent pas être allouées ; il garde alors ses éléments, sa taille
et sa capacité. Réduire un tableau ne lève pas d'exception. `rechunk_to()` la lève aussi, le tableau
gardant ses éléments, sa taille et sa taille de chunk (un tableau vide peut perdre la capacité
réservée) ; un rechunk décidé par `RechunkDecider` est abandonné, avec un avertissement. **Une
exception ne doit pas sortir du corps d'une région parallèle**, `parallel_phase()` comprise : le
programme s'arrête, quel que soit le nombre de threads, un seul compris, comme avec OpenMP ; il faut
l'attraper dans le corps. Dans un build série elle arrive à l'appelant. Le corps de
`shrink_array::tbb::parallel_for()` peut lever une exception : oneTBB la transmet à l'appelant.

## 4. Le proxy d'écriture

`operator[](i)` sur un tableau non const renvoie un proxy, pas un `T&` :

| usage | effet |
|---|---|
| `T v = a[i];` | lit la valeur |
| `a[i] = v;` | l'écrit (peut matérialiser le chunk, ou être différée tant qu'un compresseur le détient) |
| `a[i] = b[j];` | copie la valeur : lit `b[j]`, puis écrit `a[i]` comme ci-dessus |
| `a[i] = {x, y, z};` | une liste entre accolades initialise l'élément, pour un type classe (un agrégat, `std::array`, `std::complex`) |
| `a[i] += v;` `-=` `*=` `/=` `%=` `&=` `|=` `^=` `<<=` `>>=` | opérations composées, pour les types qui les ont ; renvoient un proxy |
| `++a[i]`, `--a[i]` | renvoient un proxy ; `a[i]++` renvoie l'ancienne valeur sous forme de `T` |
| `a[i] == v`, `a[i] != v` | comparent la valeur courante ; les autres comparaisons passent par la conversion en `T` |
| `std::printf("%f", a[i])` | `...` recevrait le proxy, pas la valeur : clang le refuse ; GCC l'accepte et affiche n'importe quoi, sauf si le programme ajoute `-Werror=conditionally-supported` (les builds de la bibliothèque le font ; il n'est pas exporté, car il refuse aussi un transtypage de `dlsym`). Écrire `double(a[i])` |

`auto x = a[i];` garde le proxy, qui suit l'élément. Un proxy ne doit pas survivre au
stockage du tableau : toute opération **(S)** l'invalide. Dans tous les builds,
`operator[]`, `at()`, `front()` et `back()` rendent le proxy enveloppé
dans un `ElementRef` (`internal/element_ref.h`) que seul un temporaire peut utiliser :
`auto x = a[i];` puis tout usage de `x` ne compile pas, avec un message. Un proxy gardé
volontairement : `std::move(x) = v;`, ou `a.element_proxy(i)`. L'enveloppe ne coûte rien à
l'exécution (inlinée de force). `-DCHUNK_LOOSE_ELEMENT_REF` désactive la vérification. `ElementRef` et cette macro
sont la mécanique de la bibliothèque, hors de l'interface versionnée : un programme ne nomme ni l'un ni
l'autre.

Un opérande d'un autre type que l'élément : un `T` nu calcule dans le type commun, et le proxy aussi
pour les opérandes *propres* -- le même type, un entier dans un `T` flottant ou complexe, le
scalaire d'un `T` complexe, un `int` dans `short`, `char` ou `unsigned char`. Tout autre opérande
est d'abord converti en `T`, avec un `HPC WARNING` (`[[deprecated]]`), de la même façon dans toutes
les variantes et tous les builds, différé ou non : un élément `int` `*= 1.5` est multiplié par 1,
`/= 0.5` divisé par 0.

## 5. Opérations sur des plages

`chunk/range_ops.h`. Une décision par chunk au lieu d'une par élément.

Ce que coûte une écriture par `a[i] = v`, c'est son chemin, pas la mémoire : la garde de phase,
l'état du chunk, l'emplacement, et dans `zero_any` la règle qui repère les chunks à compresser.
Sur un cœur Turin (gcc 16.1, un thread, décembre 2026), une écriture dans un chunk matérialisé
fait 166 instructions en `zero` (environ 9 ns), 202 en `zero_or_value` (10 ns) et 276 en
`zero_any` (12 ns), à 5 à 6 instructions par cycle ; une lecture en fait 25 à 30 (1,1 ns).
`copy_range` écrit à 0,26 ns par élément, `transform_ranges_mt` à 0,5 à 0,8 ns, la vitesse d'un
`std::vector`. Une boucle qui écrit beaucoup d'éléments voisins a sa place ici : 2000 tableaux de
65536 éléments, un tiers de chacun écrit, prenaient 0,42 à 0,60 s élément par élément et 0,018 à
0,022 s par `copy_range` (0,03 s dans des `std::vector`). `a[i] = v` reste pour les écritures
éparses.

| appel | contexte |
|---|---|
| `fill_range(a, first, last, v)` | séquentiel : `[first, last)` mis à `v` ; un dernier argument `assume_drained` (pour `copy_range` aussi) saute le vidage des écritures différées du tableau, quand l'appelant l'a déjà fait |
| `copy_range(a, first, last, src_first)` | séquentiel : `[first, last)` copié depuis un itérateur, qui ne doit pas lire `a` (aucune gestion du recouvrement : un itérateur sur `a` lit des éléments déjà écrasés) |
| `fill_range_mt(a, first, last, v)` | appelable par plusieurs threads à la fois, sur des plages disjointes (un chunk peut être partagé) |
| `copy_range_mt(a, first, last, src_first)` | `copy_range`, appelable comme `fill_range_mt` ; la source ne doit pas lire `a` non plus |
| `transform_range_mt(a, first, last, src_first, op)` | l'élément `i` reçoit `op(*(src_first + (i - first)))`, appelable comme `fill_range_mt` ; ni la source ni `op` ne doivent toucher `a` |
| `transform_ranges_mt(a, first, last, op, b, c, ...)` | l'élément `i` reçoit `op(b[i], c[i], ...)`, calculé chunk par chunk : les sources (tableaux compressés ou conteneurs contigus) sont lues par blocs, `op` tourne dans une boucle que le compilateur peut vectoriser, et sur un intervalle où toutes les sources sont compressées `op` n'est appelé qu'une fois et son résultat remplit l'intervalle comme le ferait `fill_range_mt` : aucune écriture si le chunk cible tient déjà cette constante, sinon le chunk prend un tampon et la passe de compression suivante le replie ; appelable comme `fill_range_mt`. Aucune source ne doit être `a`, ni être écrite pendant l'appel |
| `for_each_value(a, first, last, f)` | lecture : `f(v)` sur chaque élément, une section de lecture par bloc |
| `for_each_span(a, first, last, f)` | lecture : `f(std::span<const T>)` par bloc (une boucle vectorisable) ; un chunk compressé en `f(v, count)` quand `f` l'accepte. Un `std::vector` est un seul span |
| `read_range(a, first, last, out)` | lecture : `[first, last)` copié vers `out` |

### 5.1 États des chunks : export et import

`chunk/chunk_exchange.h`. Un tableau lu et reconstruit chunk par chunk sans le décompresser --
la base d'un transfert (hôte vers GPU) ou d'un checkpoint compressé. Un `ChunkState<T>` dit ce
que contient un chunk, par son `kind` (un `ChunkKind`) : `first_value` ou `second_value` (`value`, sans tampon), `motif`
(pattern : l'élément `k` vaut `data[k] + value`), ou `materialised` (`data`, ses
`chunk_size()` éléments). Il ne dépend pas de la façon dont la bibliothèque code le chunk en
interne.

| appel | contexte |
|---|---|
| `export_chunk(a, c)` | séquentiel : l'état du chunk `c` ; `data` pointe dans `a`, valable jusqu'à la prochaine écriture de `a` |
| `import_chunk(a, c, state)` | séquentiel : le chunk `c` prend `state`, une constante sans tampon ; `false` si le chunk a été écrit |
| `export_array(a)` | séquentiel : un `ArrayState<T>` : la taille, `chunk_size()`, la seconde valeur de zero_or_value, l'état de chaque chunk |
| `import_array(a, state)` | séquentiel : `a` devient le tableau que décrit `state`, quoi qu'il contînt ; `false` (et `a` inchangé) à une autre taille de chunk ; les chunks au-delà de la taille de `state` (un `reserve()`) ne sont pas importés |

Toutes les variantes et tous les types d'élément. `Bit` (BitArray) : le `data` d'un chunk
matérialisé est son tampon, `chunk_size() / 8` octets de mots de 64 bits (l'élément `k` au bit
`k % 64` du mot `k / 64`), les octets que prend et rend un `DeviceBitArray`. À appeler après la
phase, comme `fill_range`.

## 6. Phases parallèles

`chunk/phases.h`. Nécessaires quand `build_config::needs_explicit_phases` (pas d'outil OMPT : libgomp de
GCC, backend std, backend séquentiel) ; sans effet avec l'outil OMPT, et inutiles avec la libgomp de
GCC si la bibliothèque est construite avec `CHUNK_PHASES=auto`, qui les fait, ou `between`, qui ne
compresse que hors des régions (`needs_explicit_phases` y reste vrai : les appels sont permis, pas
nécessaires). Dans un build séquentiel, `begin_parallel_phase()` ne fait rien, mais
`finalize_parallel_phase()` vide la file de compression de `zero_any` et `pattern` : l'appeler
après les écritures, sinon des chunks devenus constants restent matérialisés.

| appel | où |
|---|---|
| `begin_parallel_phase()` | dans une région parallèle, par chaque thread, avant son premier accès |
| `finalize_parallel_phase()` | après la région, une fois |
| `compress_all()` | hors de toute région, sans thread qui écrit : compresse les chunks en attente de tous les tableaux. Le seul appel utile dans un build `CHUNK_PHASES=between`, là où la bibliothèque ne voit pas la fin des régions ; identique à `finalize_parallel_phase()` |
| `replay_deferred_writes()` | hors de toute région, sans thread qui écrit : rejoue les écritures encore différées dans la file de chaque thread, soit la seule vidange de `finalize_parallel_phase()` (pas de fin de phase, pas de passe de compression). `compress()` de `zero_any::Array` et `pattern::Array` l'appelle avant sa passe ; sans effet dans une région |
| `finalize_parallel_phase_only_flush()` + `finalize_parallel_phase_after_flush()` | la même chose, en deux : la première dans la région (elle émet une barrière), la seconde après. Backend OpenMP seulement : avec le backend std, `finalize_parallel_phase()` |
| `finalize_barrier_phase()` | dans une région, après un `omp barrier` explicite : rend les écritures d'avant visibles après. Backend OpenMP seulement |
| `parallel_phase([n,] body)` | à la place des deux premiers : une région parallèle (`n` threads, ou ceux du runtime) qui exécute `body` sur chaque thread, avec `begin_parallel_phase()` avant et `finalize_parallel_phase()` après la région ; le partage du travail va dans `body` : `pmp::current_team().for_static(first, last, f)`, ou `for_static_chunks(first, last, chunk, f)` pour des blocs distribués à tour de rôle, avec tous les backends, ou un `omp for` dans un build OpenMP seulement (le backend std exécute `body` sur chaque rang, pragma disparu) |
| `tbb::parallel_for(...)` | un programme TBB, backend std ou série (`chunk/tbb_adaptor.h`) : les arguments de `oneapi::tbb::parallel_for`, avec `begin_parallel_phase()` avant chaque morceau et `finalize_parallel_phase()` après l'appel ; `tbb::phase_body(body)` (un `tbb::PhaseBody`) est l'enveloppe des morceaux seule, pour un `oneapi::tbb::parallel_for` imbriqué dans le corps |

Un `begin_parallel_phase()` sans `finalize_parallel_phase()` depuis la région précédente arrête
le programme, dans tous les builds où le programme fait ces appels, de même qu'une écriture
différée dans une région par un thread qui n'a pas appelé `begin_parallel_phase()` (un
`#pragma omp parallel` nu) : les valeurs ne sont jamais fausses sans message.

Les threads créés par l'application (`std::thread`, TBB) demandent le backend std
(`CHUNK_THREADS=std`) : chaque thread qui écrit appelle `begin_parallel_phase()` avant sa
première écriture, et un seul thread appelle `finalize_parallel_phase()` une fois qu'ils se sont
arrêtés. Hors d'une phase, un seul thread écrit à la fois : un second, avant une fin de phase ou la
fin du premier, arrête le programme, dans tous les builds. `shrink_array::tbb::parallel_for` fait les deux appels pour une boucle TBB ; l'en-tête
est installé avec les autres, et le programme lie TBB lui-même (la bibliothèque, non). Son premier
appel confie aussi les équipes de la bibliothèque (le vidage et la passe de compression de
`finalize_parallel_phase()`, un rechunk, une initialisation parallèle) aux threads de TBB plutôt
qu'au pool du backend std, pour que les deux ne se disputent pas les cœurs ; un programme TBB qui
écrit les tableaux sans l'adaptateur appelle lui-même `shrink_array::tbb::use_tbb_for_library_teams()`,
une fois. Ces équipes tournent dans l'arène du thread qui les ouvre, celle où tournent ses
algorithmes TBB ; un programme dont les régions tournent dans une `task_arena` à lui alors qu'il
appelle `finalize_parallel_phase()` en dehors passe cette arène :
`use_tbb_for_library_teams(arena)`. Sinon les threads de TBB changent d'arène deux fois par région.

Dans un build OpenMP, hors de toute région parallèle, tous les threads sont le rang 0 et la
bibliothèque est séquentielle : un seul thread hôte à la fois peut y utiliser les tableaux. Un
autre thread qui y prend un rang avant une frontière de phase (`begin_parallel_phase()`,
`finalize_parallel_phase()`, une région parallèle du premier) ou la fin du premier thread arrête
le programme, dans tous les builds : un `std::thread` de l'application dans un build OpenMP est
refusé, il demande le backend std.

Les threads, quel que soit le backend (`chunk/threads.h`) : dimensionner les données par thread et
numéroter les threads avec eux plutôt qu'avec `omp_get_*`, pour que le programme compile avec
tous les backends.

| appel | OpenMP | backend std | série |
|---|---|---|---|
| `shrink_array::max_threads()` | `omp_get_max_threads()` | la taille d'équipe de la prochaine région | 1 |
| `shrink_array::team_size()` | `omp_get_num_threads()` | la taille de l'équipe la plus interne | 1 |
| `shrink_array::thread_rank()` | `omp_get_thread_num()` | le rang dans l'équipe la plus interne (le rang enregistré hors équipe) | 0 |

## 7. Taille de chunk adaptative (bibliothèques `_dyn`)

| appel | en-tête | ce qu'il fait |
|---|---|---|
| `ChunkSizeAdvisor<T>::analyze(a)` | `chunk/chunk_size_advisor.h` | estime la mémoire du tableau à chaque taille candidate : un `ChunkSizeReport`, dont `table` a un `ChunkSizeEstimate` par taille, `best` et `cur` étant les lignes de la meilleure taille et de l'actuelle ; en lecture seule, à un point de repos |
| `RechunkDecider` avec `RechunkPolicy` | `chunk/rechunk_decider.h` | décide, tick après tick, si un rechunk en vaut la peine |
| `decider.consider<T>(a, tick, iter, "name")` | | analyse le tableau et applique le rechunk si la politique est d'accord **(S)**, hors de toute région ; `RechunkPolicy::dry_run` vaut `true` par défaut : seul le verdict est journalisé tant que le programme ne le met pas à `false` |
| `decider.print_rechunk_log()` | | la table des rechunks effectués |
| `a.rechunk_to(n)` **(S)** | | rechunke un tableau à `n` éléments par chunk, hors de toute région |
| `a.set_chunk_size(n)` | | la géométrie d'un tableau VIDE, avant son premier `resize()` ; refusé (avertissement) sur un tableau qui a des chunks -- `rechunk_to()` déplace les éléments ; une taille qu'aucun tableau n'a encore utilisée est refusée (avertissement) dans une région parallèle ; ce tableau seulement : ceux construits ensuite naissent à `set_active_chunk_size()` ; sans effet dans un build statique |
| `set_active_chunk_size(n)` | `chunk/chunk_size_advisor.h` | la taille de chunk du processus, avant `Runtime::init()` : la première géométrie |
| `set_thread_chunk_size(n)` | `chunk/chunk_size_advisor.h` | la taille vers laquelle sont aiguillées les prochaines allocations de chunk du thread appelant ; la bibliothèque la fixe avant chaque allocation. Pas la géométrie d'un nouveau tableau : les tableaux naissent à `set_active_chunk_size()`, `a.set_chunk_size(n)` fixe celle d'un tableau vide |
| `sizeof(zero_any::Chunk<T>)` | `chunk/zero_any_array.h` | les métadonnées d'un chunk, pour les options du conseiller |

Les membres de `RechunkPolicy` (leurs valeurs par défaut sont à la déclaration, `chunk/rechunk_decider.h`) :

| membres | ce qu'ils règlent |
|---|---|
| `dry_run` | `true` : journaliser le verdict, ne rien changer |
| `stability_ticks`, `cooldown_ticks`, `anti_reversal_ticks` | le nombre de ticks où la meilleure taille doit se maintenir, l'attente entre deux rechunks d'un tableau, et celle avant qu'il revienne à une taille quittée |
| `min_gain_bytes`, `min_gain_frac` | le plus petit gain qui vaut un rechunk, en octets et en fraction de la mémoire actuelle |
| `max_coarsen_factor`, `coarsen_gain_multiple`, `coarsen_min_meta_gain_bytes`, `coarsen_min_meta_rate`, `coarsen_trust_ratio` | chunks plus grands seulement : le plus grand pas, le gain exigé par rapport à celui de chunks plus petits, les métadonnées à économiser (en octets, et par seconde de reconstruction), et la part mesurée du gain prévu sous laquelle les chunks du tableau ne grossissent plus |
| `max_backoff_ticks` | un tableau qui n'a rien à gagner est analysé de moins en moins souvent, tous les tant de ticks au plus |
| `advisor_grid_bits` | les tailles candidates entre les puissances de deux |
| `trace_array` | le seul tableau dont les analyses sont tracées (vide : tous) |
| `force_size`, `force_at`, `force_toggle`, `force_alt` | tests : des rechunks quoi que dise l'analyse, ignorés sous `dry_run` |

La politique, ses valeurs par défaut et les résultats mesurés : [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md).

## 8. Configuration à la compilation

| nom | signification |
|---|---|
| `build_config::use_openmp` | construit avec OpenMP |
| `build_config::threaded` | la bibliothèque fait tourner des threads (`CHUNK_THREADS` `openmp` ou `std`) |
| `build_config::has_ompt` | construit avec l'outil OMPT |
| `build_config::automatic_phases` | la bibliothèque fait les appels de phase depuis les régions et barrières de la libgomp (`CHUNK_PHASES=auto`) |
| `build_config::needs_explicit_phases` | le programme fait les appels de phase : aucun des deux ci-dessus (vrai aussi avec `CHUNK_PHASES=between`, où un programme OpenMP peut s'en passer) |
| `build_config::chunk_dynamic` | géométrie dynamique (bibliothèque `_dyn`) |
| `chunk_config::use_zero`, `chunk_config::use_zero_or_value`, `chunk_config::use_zero_any` | la variante |
| `chunk_config::use_second_value` | `zero_or_value` ou `zero_any` : les tableaux ont une seconde valeur |
| `chunk_config::embedded_compression` | les chunks sont compressés pendant les régions parallèles ; faux avec `CHUNK_PHASES=between` (build séquentiel : toujours vrai) |
| `chunk_config::compress_at_region_end` | `CHUNK_PHASES=between` avec la libgomp de GCC : la bibliothèque compresse à la fin des régions |
| `chunk_config::stats` | build `CHUNK_STATS` |

Variables d'environnement et options de build : [variables_environnement_fr.md](variables_environnement_fr.md).

## 9. Le journal

Tous les messages des deux bibliothèques passent par un seul journal (`chunk/log.h`, espace de
noms `shrink_array::logging`) : un niveau (`error`, `warn`, `info`, `debug`, `trace`) et un canal
(`general`, `env`, `alloc`, `arena`, `pool`, `rechunk`, `drain`, `compress`, `recycle`, `ledger`,
`ompt`, `affinity`, `advisor`, `memory`). Par défaut (`warn,rechunk=info`), les avertissements et les
erreurs sont écrits, une ligne chacun, sur stderr, et le canal `rechunk` ajoute une ligne par
re-chunk que l'advisor applique :

```
[shrink_array][rechunk][W][12345] rechunk_to(48) refused: a chunk size must be a power of two or a multiple of 64
```

| appel ou variable | effet |
|---|---|
| `CHUNK_LOG=warn,rechunk=info` | les niveaux : un niveau seul pour tous les canaux, `canal=niveau` pour un seul, de gauche à droite ; `off` n'écrit que les échecs fatals |
| `CHUNK_LOG_FILE=chemin` | le fichier où les lignes sont ajoutées au lieu de stderr (`%p` : le numéro du processus) |
| `logging::configure("warn,rechunk=debug")` | la même spécification depuis le code, par-dessus `CHUNK_LOG` ; renvoie le nombre d'éléments non reconnus |
| `logging::set_sink(fn, user)` | confie chaque enregistrement (niveau, canal, message, emplacement dans le source) à `fn` -- le logger du programme -- au lieu de stderr ; `nullptr` revient au défaut. Un enregistrement peut arriver pendant la sortie du programme : le sink doit lui survivre, ou être retiré avant |

Ce qu'un programme demande explicitement -- les diagnostics `print_all_reuse_pool_breakdown()` et
`gc_mark_report()`, hors de l'interface versionnée (leur sortie et leurs noms peuvent changer) -- est écrit quel que soit `CHUNK_LOG`, par le même sink. Les rapports de la
bibliothèque sont des niveaux de leur canal : `arena=info` (l'arène des tampons), `ledger=info` (le
registre des blocs, à la sortie), `ompt=info` (les régions de synchronisation, à la sortie). Une violation d'invariant ou un échec fatal de l'allocateur arrête
toujours le programme : un bloc sur stderr commençant par `[CRITICAL_FAILURE]`
(`[DEBUG_INVARIANT_FAILURE]` dans un build debug), la backtrace, puis l'enregistrement (niveau
fatal) vers le sink ou `CHUNK_LOG_FILE`. Le contenu des canaux :
[reglages_developpeur_fr.md](reglages_developpeur_fr.md), section 2.

## 10. Affichage

`chunk/print.h` : `shrink_array::print` et `println`, les `std::print` / `std::println` de C++23
dans tous les builds -- ceux de la bibliothèque standard quand elle les a, les mêmes signatures
au-dessus de `std::format` sinon. `println("{} chunks", n)` vers stdout, `println(stderr, ...)`
vers un flux. Les exemples affichent par eux.

## 11. Tableaux GPU (`chunk/device/`, expérimental)

Une seule implémentation device, `device::Array<T, S, Variant>` (`chunk/device/array.h`), sous
les noms des variantes de l'hôte. En-têtes seuls, compilés par le compilateur CUDA ou HIP du
programme ; la cible CMake `shrink_array::device` donne le chemin d'inclusion et C++20, le
programme active son langage device et lie son runtime (`CUDA::cudart`, `hip::host`). Conception
et mesures : [conception_gpu_fr.md](conception_gpu_fr.md), [gpu_assign_fr.md](gpu_assign_fr.md).

| en-tête | noms | replie un chunk vers |
|---|---|---|
| `chunk/device/zero_array.h` | `zero::DeviceArray<T, S = 1024>`, `zero::DeviceView`, `zero::DeviceWriter` | `T{}` |
| `chunk/device/zero_any_array.h` | `zero_any::DeviceArray`, `DeviceView`, `DeviceWriter` | toute valeur |
| `chunk/device/zero_or_value_array.h` | `zero_or_value::DeviceArray`, `DeviceView`, `DeviceWriter` | `T{}` ou `set_second_value(v)` |
| `chunk/device/pattern_array.h` | `pattern::DeviceArray`, `DeviceView`, `DeviceWriter` (entiers) | toute valeur, ou un motif partagé plus un décalage (expérimental) |
| `chunk/device/kokkos_adaptor.h` | `zero::KokkosArray`, `zero_any::KokkosArray`, `zero_or_value::KokkosArray`, `pattern::KokkosArray` | comme ci-dessus, pour les codes Kokkos |
| `chunk/device/arcane_adaptor.h` | `zero::ArcaneArray`, `zero_any::ArcaneArray`, `zero_or_value::ArcaneArray`, `pattern::ArcaneArray` | comme ci-dessus, pour les codes Arcane (expérimental) |

S = 1024 est la géométrie GPU (section 13 de conception_gpu_fr.md). Ce que les tableaux de l'hôte
partagent avec ceux du device : `DeviceArray(n)` (une première arène d'un tampon par chunk : aucune
phase ne peut l'épuiser, aucune écriture n'est perdue ; elle réserve la mémoire du tableau plat,
`DeviceArray(n, arena_buffers, ...)` part plus petit), `size()`, `chunk_size()`, `stats()` et `written_chunk_count()` (les
chunks qui ont un tampon), `compress()`. Les phases : un kernel d'écriture prend `writer()`
(`w.assign(i, v)`), puis `finish()` ; `parallel_for_chunks(lo, hi, f)` est la boucle d'écriture de
la bibliothèque, une phase à elle seule ; un kernel de lecture prend `view()` (`v(i)`), entre deux
phases d'écriture. Vers et depuis un tableau de l'hôte, sans décompresser :
`DeviceArray(export_array(hôte))` ou `assign(state)`, et `image()`, dont `import_array()` prend le
`state` (`chunk/chunk_exchange.h`, dans une unité de traduction de l'hôte : les en-têtes device
n'incluent pas ceux des tableaux de l'hôte). Le dimensionnement des tableaux de l'hôte, depuis
l'hôte entre deux phases : `resize(n, v)` (les nouveaux éléments lisent `v`, comme `std::vector` ;
au-delà de `n` les chunks rendent leur tampon), `reserve(n)`, `clear()`, `shrink_to_fit()`
(`compress()`, les buffers utilisés regroupés et la mémoire libre rendue au device, les tables de
chunks ajustées), `capacity()`,
`empty()` ; chacun invalide les vues et writers pris avant, et un tableau construit par
`DeviceArray(n)` garde son arène d'un tampon par chunk en grandissant. Pas sur le device :
`push_back` (un `resize` par élément : une phase chacun), les itérateurs, l'accès à un élément
depuis l'hôte (`to_host()` copie tous les éléments). `KokkosArray` a les mêmes
membres en plus de ses phases (`write()` ... `end_write()`, `read()`, `parallel_for_chunks`,
`compress()`), conversion et `to_host()` compris ; ceux qui tournent sur le device font d'abord
un fence Kokkos. `bytes()` est ce qu'utilisent les chunks, `footprint()` ce que le device garde
pour le tableau, buffers libres de l'arène compris. Un tableau créé par `DeviceArray(n)` garde à peu
près la taille du tableau plat après `compress()`, qui lui laisse son tampon par chunk.
`shrink_to_fit()` déplace les buffers utilisés au début de la plage virtuelle de
l'arène et rend le reste, moins un huitième d'entre eux ; sans plage virtuelle (petit tableau, ou
device sans mémoire virtuelle), seulement les arènes sans buffer utilisé. Le
`writer()` suivant d'un tel tableau ramène l'arène à un tampon par chunk, comme après un
`rechunk_to()` : aucune phase ne perd d'écriture (`fill_range` et les autres opérations sur des
plages s'en passent). `DeviceArray(n, arena_buffers, ...)` avec une petite
première arène part de celle-ci. Un programme Kokkos de la création aux lectures : [examples/kokkos/kokkos_getting_started.cu](../examples/kokkos/kokkos_getting_started.cu).
`ArcaneArray` est la même façade pour l'API accélérateur d'Arcane : `write(queue)` et `read(queue)`
donnent les accès que capture un `RUNCOMMAND_LOOP1`, `end_write(queue)`, `compress(queue)`,
`resize(queue, n, v)`, `reserve(queue, n)`, `clear(queue)`, `shrink_to_fit(queue)`,
`parallel_for_chunks(queue, ...)` et la conversion attendent d'abord la `RunQueue`, puis leurs
propres kernels ; la queue doit être CUDA ou HIP (`-A,AcceleratorRuntime=cuda`). Exemple :
[examples/arcane/arcane_getting_started.cc](../examples/arcane/arcane_getting_started.cc)
(`-DCHUNK_DEVICE_ARCANE=ON -DArcane_ROOT=...`).

**Un coût fixe par tableau.** En plus de ses chunks, un tableau device garde ses tables de
descripteurs et de bitmaps, une première arène avec ses 128 shards et sa comptabilité,
l'append-buffer (1024 à 4096 entrées pour un petit tableau, 1 % des éléments de la première
arène pour un grand), les emplacements de réserve (deux fois les chunks, 64 à 16384) et un bloc
hôte verrouillé pour ses compteurs ; sa construction lance deux kernels et attend le device, sa destruction libère
une quinzaine d'allocations. Sur une T1000 (CUDA 13.1), `zero_any::DeviceArray<double>` : 49 Kio
de mémoire device et 70 à 100 µs (50 à 80 pour la création, 22 pour la destruction) par tableau
jusqu'à un chunk, 220 Kio et 105 µs à 16384 éléments (128 Kio à plat). Des milliers de petits
tableaux de quelques Kio, créés et détruits dans une boucle, coûtent plus qu'ils n'économisent :
la bibliothèque vise des tableaux de quelques centaines de Kio à plat et plus, créés une fois.
Les petits ou les éphémères restent à plat (une `Kokkos::View`, un tampon device).

Les opérations sur plages de `chunk/range_ops.h` existent sur le device (`chunk/device/range_ops.h`),
pour toutes les variantes, chacune une phase à elle seule qui attend :

| appel | ce qu'il fait |
|---|---|
| `fill_range(a, first, last, v)` | `[first, last)` mis à `v` ; un chunk couvert en entier se replie sur `v` sans tampon là où la variante peut porter `v` |
| `copy_range(a, first, last, src)` | l'élément `i` reçoit `src[i - first]` : un pointeur device, ou un conteneur contigu d'éléments accessibles au device (`data()`, `size()` : une `Kokkos::View`, un `Span` Arcane, sa taille vérifiée) |
| `copy_range(a, first, last, b.view(), b_first)` | depuis un autre tableau device, de toute variante et taille de chunk (la copie entre géométries) ; la vue de `a` elle-même seulement au même décalage |
| `transform_range(a, first, last, src, op)` | l'élément `i` reçoit `op(src[i - first])`, `op` un foncteur device |
| `transform_ranges(a, first, last, op, b, c, ...)` | l'élément `i` reçoit `op(b(i), c(i), ...)` : les sources des vues de tableaux device (celle de `a` permise : l'élément `i` lit l'élément `i`), des pointeurs ou des conteneurs |
| `read_range(a, first, last, out)` | `[first, last)` copié dans `out`, accessible au device |

Pas de forme `_mt` (elles sont parallèles) ni d'argument de vidage (pas de file différée sur le
device). Les façades les ont en fonctions libres : `fill_range(a, ...)` sur un `KokkosArray` (un
fence Kokkos d'abord), `fill_range(queue, a, ...)` sur un `ArcaneArray` (la queue attendue
d'abord) ; un tableau de façade est une source tel quel.

Une taille de chunk choisie à l'exécution (`chunk/device/dyn_array.h`, la géométrie des tableaux
`_dyn`) : `zero::DeviceDynArray<T>` (et `zero_any::`, `zero_or_value::`, `pattern::` ;
`KokkosDynArray`, `ArcaneDynArray` pour les façades) prend une taille de chunk parmi 256, 512,
1024, 2048 (`device::DynArray<T, V, Sizes...>` pour d'autres ensembles). `DynArray(n, s)`,
`DynArray(state)` (la taille de chunk de l'état), `chunk_size()`, `set_chunk_size(s)` (un tableau
vide ; `false` s'il a des éléments), `rechunk_to(s)` (les éléments copiés en chunks de `s` : le pic
est les deux tableaux), `analyze()` (`ChunkSizeAdvisor::analyze`, `chunk/device/rechunk.h` : les
fenêtres matérialisées et la mémoire modèle de S/4 à 4S, exactes), `adapt(min_gain_frac,
min_gain_bytes)` (rechunke vers la moindre mémoire au-delà des deux seuils), le
dimensionnement, `compress()`, la conversion et les opérations sur plages. Un kernel de
l'appelant prend le tableau du moment par `visit(f)`, `f` appelé avec l'`Array<T, S, V>&` (l'Array
de la façade dans `KokkosDynArray`, `ArcaneDynArray`) ; un `KOKKOS_LAMBDA` ou un lambda de
`RUNCOMMAND_LOOP` va dans l'`operator()` template d'un foncteur nommé, pas dans un lambda (nvcc
refuse un lambda étendu dans un autre).

Le mode hybride (conception_gpu_fr.md 11, étape 6) : `DeviceArray(n, Memory::shared)` (et celui des
façades, `DynArray(n, s, Memory::shared)`) garde descripteurs et tampons en mémoire managée, que
l'hôte lit et écrit en place entre deux phases -- sans copie, sur le GH200 et le MI300A sans
migration : `host_view()` (une `View` lue sur l'hôte), `host_writer()` (`w.assign(i, v)` depuis
n'importe quel thread hôte, éléments distincts ; `w.load(i)`), puis `end_host_write()` avant le
kernel suivant. Jamais l'hôte et un kernel sur un même tableau à la fois. `memory()` dit où est le
tableau ; un tableau en mémoire device refuse les accès hôte (`std::logic_error`).

`pattern::DeviceArray` (et ses façades) trouve ses motifs dans `compress()` : une forme que deux
chunks entiers partagent est admise (64 motifs au plus), et chaque chunk de cette forme lit alors
`motif[j] + décalage`, sans buffer à lui ; `motif_count()` et `motif_bytes()` donnent la table.
L'export d'un `pattern::Array` de l'hôte garde ses chunks motif dans les deux sens :
`DeviceArray(state)` met leurs motifs dans la table, `image()` les exporte en chunks motif. Une
écriture dans un chunk motif lui donne un buffer, rempli depuis son motif (conception_gpu_fr.md 8.4).

Vues multidimensionnelles (`chunk/device/kokkos_mdspan.h`, `chunk/device/kokkos_mdspan_tile_ops.h`,
Kokkos seulement, expérimental) : le pendant GPU des vues host de la branche cpp23 (son mdspan.h), en C++20 sur
`Kokkos::mdspan`. `md::view(acc, nx, ny)` (par lignes) et `md::tiled_view<32, 32>(acc, nx, ny)`
(`md::layout_tiled` : la tuile k est le chunk k quand la tuile a S cellules, 32 x 32 à 1024,
8 x 8 x 16 en 3D) sur `a.read()` (l'élément est une valeur) ou `a.write()` (l'élément est un
`Ref` : `f(i, j) = v`, `f(i, j) += v`), capturées par valeur dans un `KOKKOS_LAMBDA` ; `f(i, j)`,
pas `f[i, j]` (nvcc n'a pas le C++23). `md::tiled_size<32, 32>(nx, ny)` donne la taille du
tableau (dernières tuiles complétées). Les tuiles, une phase chacune (une barrière Kokkos
d'abord), sur une vue par tuiles `g` de `a` dont la tuile a S cellules :

| appel | ce qu'il fait |
|---|---|
| `md::fill_box(a, g, {lo...}, {hi...}, v)` | la boîte `[lo, hi)`, rognée, mise à `v` : une tuile qu'elle couvre devient uniforme (une constante, sans buffer, là où la variante sait tenir `v`), une tuile qu'elle traverse garde ses autres cellules, les autres ne sont pas touchées |
| `md::update_tiles(a, g, op)` | `v = op(v, i, j, ...)` sur chaque cellule dans les extents ; une tuile devenue uniforme se replie |
| `md::update_tiles(a, g, op, on_uniform)` | une tuile compressée d'abord : `on_uniform(v)` vrai, elle reste uniforme à la nouvelle `v`, sans appel de `op` ni buffer |
| `md::reduce_tiles(r, on_elem, on_uniform)` | une somme, une équipe Kokkos par tuile : `on_uniform(v, cellules)` une fois pour une tuile compressée, `on_elem(v, i, j, ...)` sur les cellules d'une tuile matérialisée |

Les fonctions sont des foncteurs device, types nommés ou `KOKKOS_LAMBDA` définis hors d'une
fonction qui lance des lambdas étendues (nvcc y refuse un type de lambda local). Sous-vues :
`md::submdspan(f, tranches...)` (`Kokkos::submdspan`) : une vue par lignes prend toutes les
tranches, une vue par tuiles `md::full_extent` ou des paires `(début, fin)` qui commencent sur une
tuile et finissent sur une tuile ou au bord (sinon `Kokkos::abort`), et reste tuilée dans la
grille de son parent -- les opérations par tuile la prennent et ne touchent rien hors d'elle. La
taille de chunk d'un `DynArray` est choisie à l'exécution, et ses noyaux prennent le tableau du
moment dans `visit()`, où S est une constante : `md::chunk_tiled_view(acc, nx, ny)` le découpe en
une tuile par chunk (`md::tile_shape<Rank>(S)` : 16 x 16 à 256, 16 x 32 à 512, 32 x 32 à 1024,
32 x 64 à 2048, 8 x 8 x 16 à 1024 en 3D), `md::chunk_tiled_size(s, nx, ny)` dimensionne le
tableau à l'exécution. Après `rechunk_to()`, les données restent disposées pour l'ancienne tuile.


## Noms changés en 0.3

Les anciens noms compilaient jusqu'à 0.3, obsolètes ; 0.4 les a retirés. Un programme écrit
pour 0.2 les remplace ainsi (les graphies `pmp::` des trois fonctions des threads restent).

| ancien nom | nom |
|---|---|
| `chunk/manage_ompt.h` | `chunk/phases.h` |
| `chunk/param_chunk.h` | `chunk/runtime.h` |
| `chunk/array_chunk_bits.h` | `chunk/bit_array.h` |
| `chunk/array_chunk_range_ops.h` | `chunk/range_ops.h` |
| `ParamChunk` | `Runtime` |
| `ParamChunk::init_indexes()` | `Runtime::init()` |
| `destroy_block_chunk()` | `Runtime::shutdown()` |
| `build_config::has_not_ompt` | `build_config::needs_explicit_phases` |
| `ArrayChunkBits<>` | `BitArray<>` |
| `get_second_value()` | `second_value()` |
| `get_nb_chunk_written()` | `written_chunk_count()` |
| `pmp::max_threads()`, `pmp::team_size()`, `pmp::thread_rank()` | `max_threads()`, `team_size()`, `thread_rank()` |
| `zero_one_value::Array`, `chunk/zero_one_value_array.h` | `zero_or_value::Array`, `chunk/zero_or_value_array.h` |
| `chunk_config::use_zero_one_value`, `CHUNK_VARIANT_ZERO_ONE_VALUE` | `chunk_config::use_zero_or_value`, `CHUNK_VARIANT_ZERO_OR_VALUE` |
