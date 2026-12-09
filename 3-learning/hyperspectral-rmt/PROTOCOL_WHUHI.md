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
