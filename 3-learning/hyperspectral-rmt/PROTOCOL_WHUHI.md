# Protocole WHU-Hi : moyenne de Fréchet corrigée (RMT) en classification hyperspectrale

Rédigé la nuit du 2026-12-09, avant les runs, puis amendé après l'examen des données.

## Données

WHU-Hi (RSIDEA, Wuhan University). Trois scènes acquises par drone avec un capteur Headwall Nano-Hyperspec, de 400 à 1000 nm.

| scène | date | taille | bandes | résolution | classes | pixels étiquetés |
|---|---|---|---|---|---|---|
| LongKou | 17/07/2018 | 550 × 400 | 270 | ≈ 0,463 m | 9 | 204 542 |
| HanChuan | 17/06/2016 | 1217 × 303 | 274 | ≈ 0,109 m | 16 | 257 530 |
| HongHu | 20/11/2017 | 940 × 475 | 270 | ≈ 0,043 m | 22 | 386 693 |

Ce que dit le `README.docx` de l'archive :
- les noms des classes et leurs effectifs (par exemple pour LongKou : maïs, coton, sésame, soja à feuilles larges, soja à feuilles étroites, riz, eau, routes et maisons, adventices mêlées) ;
- HanChuan a été acquise en fin d'après-midi, soleil bas, avec beaucoup d'ombres ;
- HongHu contient des cultivars voisins d'une même culture (chou chinois et chou, brassica chinensis et petit brassica chinensis) ;
- les données sont réservées à un **usage académique**, tout usage commercial est interdit ;
- deux articles **doivent être cités** :
  - Y. Zhong, X. Hu, C. Luo, X. Wang, J. Zhao, L. Zhang, « WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H2) benchmark datasets and classifier for precise crop identification based on deep convolutional neural network with CRF », *Remote Sens. Environ.*, vol. 250, 112012, 2020 ;
  - Y. Zhong, X. Wang, Y. Xu, S. Wang, T. Jia, X. Hu, J. Zhao, L. Wei, L. Zhang, « Mini-UAV-borne hyperspectral remote sensing: From observation and processing to applications », *IEEE Geosci. Remote Sens. Mag.*, vol. 6, n° 4, p. 46-62, 2018.

Les données ne sont pas redistribuables : on ne les publie ni dans le dépôt ni sur le site, on n'y met que des scores et des cartes de prédiction.

**Découpages officiels** (vérifiés sur les trois scènes et pour toutes les valeurs de n) :
- `Train{n}.tif` et `Test{n}.tif` sont des **cartes de classes**, pas des masques binaires ;
- un pixel non nul porte le numéro de sa classe, numéroté comme dans `_gt.tif` ;
- `Train{n}` contient exactement n pixels par classe ;
- `Train{n}` et `Test{n}` sont disjoints, et leur union couvre exactement les pixels étiquetés de `_gt.tif`.

Le lecteur correspondant est `hdrlib.learning.hyperspectral.read_split`.

## Chaîne commune

On reprend sans changement la chaîne de l'article ICML24, factorisée dans `prepare_scene` :
- on retire le spectre moyen de la scène et on normalise par l'écart type global ;
- on réduit par ACP à `n_features` = 5 composantes, apprises sur **toute la scène sans les étiquettes** ;
- on prend une fenêtre glissante 5 × 5, soit 25 échantillons pour 5 variables (c = 0,2), et une covariance par pixel.

### Nombre de composantes, revu le 10/12 sur le spectre des valeurs propres

Le choix de 5 vient de la table publiée sur Indian Pines et Salinas. Pour les WHU-Hi, `spectrum.py` (expérience `learning_hyperspectral_spectrum`, run 70) calcule deux spectres :
- le spectre de la covariance globale, celle que diagonalise l'ACP ;
- le spectre de la covariance intra-fenêtre moyenne, calculée exactement sur toutes les fenêtres pour w = 3, 5, 7, 9 et 11. C'est la population qu'estiment les SCM locales, centrées sur la moyenne de leur fenêtre.

Constats :
- les d premières directions de l'ACP globale captent presque autant de variance intra-fenêtre que les d meilleures directions locales (écart inférieur à 0,02). L'ACP globale convient donc ;
- les rapports λ_k / λ_{k+1} du spectre intra-fenêtre changent peu avec w. La structure dépend de la scène, pas de la fenêtre ;
- il n'y a pas de palier de bruit blanc : le spectre décroît lentement jusqu'au rang 270. Une règle « pic au-dessus du seuil BBP σ²(1 + √c) » avec σ² pris sur la queue retient presque tout (d jusqu'à n − 2) et ne tranche pas ;
- on prend donc d au dernier saut net du spectre intra-fenêtre, avant la partie plate (rapports de 1,0 à 1,1).

| scène | sauts λ_k/λ_{k+1} (fenêtre 5 × 5) | d retenu | variance intra 5 × 5 captée, d = 5 puis d retenu |
|---|---|---|---|
| LongKou | ×21 après 2, ×5 après 3, ×2,2 après 6, ×2,3 après 8, plat ensuite | 8 | 0,990 → 0,992 |
| HanChuan | ×13, ×5, ×6 après 1, 2, 3 ; ×1,5 après 6 ; plat ensuite | 6 | 0,967 → 0,969 |
| HongHu | ×6,5, ×3,3, ×2,2 après 1, 2, 3 ; puis ×1,2 par rang jusqu'à 12 ; plat ensuite | 12 | 0,879 → 0,925 |
| Salinas | ×16 après 2, ×4 après 3, ×3,8 après 5 | 5 (inchangé) | 0,992 |

HongHu est la scène où le choix compte le plus : à 4 cm de résolution, la variance locale s'étale sur une douzaine de directions, et 5 composantes en laissent 12 %. Pour HongHu, d = 3 serait aussi défendable (dernier saut franc), mais il laisserait 15 % de la variance locale.

Le d retenu borne la fenêtre : il faut n − 1 = w² − 1 > d. On ne garde donc que w ≥ 5 (c = d/(w² − 1) va de 0,075 à 0,5).

### Grille du 10/12

K-means avec le d retenu, fenêtres 5, 7 et 9, dix graines (42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021), `n_init` 5 au lieu de 10 pour tenir en une matinée, strides inchangés. Les SCM ont n − 1 degrés de liberté, puisqu'elles sont centrées sur la moyenne de la fenêtre.

Les pixels situés à moins d'une demi-fenêtre du bord n'ont pas de fenêtre complète. Ils sortent du calcul et des scores, et le run consigne combien de pixels d'apprentissage et de test cela retire.

## 1. Non supervisé : K-means riemannien (`main.py`, expérience `learning_hyperspectral_rmt`)

On utilise l'expérience existante telle quelle :
- K = nombre de classes ;
- quatre moyennes de Fréchet (SCM, LW, LW-NL, RMT) ;
- `n_init` 10, `max_iter` 30 ;
- appariement hongrois, puis OA et mIoU.

Plan des runs :
- **scènes** : LongKou, HanChuan, HongHu et Salinas. **Indian Pines est retirée** : le miroir prévu par le code renvoie une page HTML au lieu du `.mat` et ame n'en a pas de copie ; on n'est pas allé chercher un autre miroir ;
- **graines** : 42, 123 et 456 ;
- **stride**, choisi d'après un essai chronométré (`n_init` 1, une graine, sur ame, avec d'autres calculs en parallèle) pour finir avant le matin :

  | scène | stride | fenêtres |
  |---|---|---|
  | LongKou | 3 | ≈ 24 000 |
  | HanChuan | 4 | ≈ 23 000 |
  | HongHu | 5 | ≈ 18 000 |
  | Salinas | 3 | ≈ 12 000 |

  La légende de toute carte issue de ces runs doit indiquer le stride.
- **exécution** : une scène par processus, les quatre en parallèle sur ame.

## 2. Supervisé : minimum de distance à la moyenne (`mdm.py`, expérience `learning_hyperspectral_mdm`)

Le principe :
- pour chaque scène WHU-Hi et chaque n ∈ {25, 50, 100, 150, 200, 250, 300}, on calcule une moyenne de Fréchet par classe sur les pixels de `Train{n}` ;
- chaque pixel de `Test{n}` reçoit la classe de la moyenne la plus proche ;
- on mesure l'OA, l'AA (moyenne des précisions par classe) et le kappa de Cohen ;
- on obtient une courbe par méthode en fonction de n.

Il n'y a ni restart ni graine : le découpage officiel est unique et le classifieur est déterministe.

### La question de la distance, tranchée après lecture du code

Le brief supposait que le K-means garde la SCM du pixel pour toutes les méthodes. Ce n'est vrai qu'en partie. Dans `clustering.METHODS`, chaque méthode est un triplet (estimateur appliqué à chaque pixel, moyenne, distance) :
- **SCM** : SCM du pixel, moyenne de Fréchet ordinaire, distance affine-invariante δ² ;
- **LW**, **LW-NL** : la covariance de **chaque pixel** est rétrécie, puis on prend la moyenne ordinaire et δ² ;
- **RMT** : SCM du pixel, moyenne corrigée, et **distance corrigée** δ̂² (`rmt_corrected_squared_distance`), pas δ².

On calcule donc deux protocoles, qui ne coûtent presque rien de plus :
- **`method`** reprend le triplet du K-means tel quel. Le supervisé et le non supervisé mesurent alors la même chose ;
- **`mean`** ne fait varier **que la moyenne**. Chaque pixel de test garde sa SCM et on le compare aux moyennes par δ², quelle que soit la méthode. C'est la lecture « seule la moyenne varie » que demandait le brief.

Pour SCM, les deux protocoles coïncident, ce qui sert de contrôle.

Le code de l'expérience :
- elle réutilise les fabriques de `hdrlib.learning.clustering` et la distance de `hdrlib.learning.rmt` ;
- le code propre au MDM est dans `hdrlib.learning.classification` (ajustement, distances par lots, OA/AA/kappa), avec ses tests dans `tests/test_classification.py`.

## Ce qu'on attend, à vérifier et non à présumer

La correction vise le cas où l'on a peu de matrices, chacune mal estimée. On s'attend donc à ce que l'écart entre RMT et SCM soit le plus grand à n = 25 et se réduise quand n croît. Un essai sur LongKou (n = 25 et 300) montre déjà que RMT et LW-NL sont proches et devant SCM en AA, et que LW est nettement en retrait.
