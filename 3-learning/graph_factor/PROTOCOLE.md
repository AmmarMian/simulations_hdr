# Protocole : intérêt du modèle factoriel et de la vraisemblance elliptique

Rédigé le 2026-12-11, **avant** les calculs. Tout écart au protocole sera
signalé comme tel dans les résultats.

## Questions

1. La vraisemblance elliptique (loi t) décrit-elle mieux les données que la
   gaussienne ? Est-ce qu'elle retrouve mieux le graphe ?
2. La contrainte factorielle (Σ = U S Uᵀ + diag(d), rang k) apporte-t-elle
   quelque chose une fois que λ est choisi correctement ?

Quatre méthodes : GGM (gaussien, Σ SPD quelconque), EGM (t, SPD), GGFM
(gaussien, factoriel), EGFM (t, factoriel). Elles sont toutes estimées par
`hdrlib.learning.graphs.learn_graph` (géométrie corrigée, ε = 1e-3), avec un
chemin en λ croissant démarré à chaud.

## Règles communes

- **Une seule grille pour toutes les méthodes d'un même jeu.**
  - λ ∈ {0} ∪ geomspace(1e-3, 0.3, 7) ;
  - ν = ∞ pour les méthodes gaussiennes ; pour les méthodes t, ν ∈ {30, 10, 5, 3} sur GNSS et {10, 3} sur les données synthétiques, grille réduite pour des raisons de coût ;
  - k ∈ {1, 2, 3, 4, 6, 8, 12, 16} sur GNSS (12 et 16 ajoutés le 2026-12-11, voir « Écarts »), {5, 10, 20} sur les données synthétiques (p = 50).
- **Sélection par validation croisée imbriquée.** Pour chaque méthode, chaque
  bloc externe choisit les hyperparamètres qui maximisent la log-vraisemblance
  moyenne de validation dans les blocs internes. L'ajustement est ensuite
  refait sur tout l'apprentissage externe, puis évalué sur le test. Le test ne
  sert jamais au choix.
- **Score : densités normalisées complètes.** Gaussienne N(0, Σ) ou t_ν(0, Σ),
  constantes comprises, sinon les deux familles ne sont pas comparables.
- **Convergence.** 20 000 itérations au plus par λ, grad_tol = 1e-6. Le
  plafond a été relevé de 5000 à 20 000 après un essai de temps de calcul,
  avant tout résultat : à 5000 itérations, les ajustements synthétiques avec
  k = 20 gardaient un gradient de l'ordre de 0,1. La norme du
  gradient finale est enregistrée, et les runs au-dessus de 1e-3 sont comptés
  et signalés.
- **Incertitude.** La moyenne ± l'écart-type porte sur les blocs externes (ou
  sur les tirages), pas sur les échantillons. Les comparaisons sont des
  différences **appariées** par bloc ou par tirage. Les valeurs brutes sont
  conservées.

## Exécution

`protocol.py` (une tâche = un chemin en λ), sur ame, 24 processus. Modèles factoriels : voir « Écarts ». La
projection horizontale est calculée dans la base propre de S, en O(k³), et
coïncide avec le code publié (tests/test_graphs.py).

## GNSS (Piton de la Fournaise)

- **Variable.** Incrément journalier d'altitude, x_t − x_{t−1}, défini seulement si
  les deux jours sont observés. Les positions cumulées (autocorrélation
  0,997) ne sont pas des tirages.
- **Stations.** Celles qui ont plus de 20 % d'incréments manquants sont
  exclues (règle fixée avant d'avoir regardé les résultats). Pas
  d'imputation.
- **Découpage.**
  - 5 blocs externes contigus dans le temps.
  - 10 jours retirés de l'apprentissage de chaque côté du bloc de test, car l'incrément a une autocorrélation de −0,29 à un jour.
  - Les blocs internes suivent la même règle : 4 blocs, même marge.
- **Ajustement.** Sur les jours complets de l'apprentissage. Centrage et échelle
  par station sont calculés sur ces mêmes jours, puis appliqués au test.
- **Score de test.** Densité marginale sur les stations observées chaque jour
  (Σ_OO, exacte pour les deux familles).
- **Analyse de sensibilité (secondaire).** Le score est recalculé en séparant
  les jours calmes des jours dont la norme d'incrément dépasse le quantile
  99 % de l'apprentissage.
- **Stabilité du graphe.** Aux hyperparamètres choisis, comparer les 2p arêtes
  de plus forte |corrélation partielle| entre blocs externes (indice de
  Jaccard moyen).

## Données synthétiques (cadre du supplément ECML23)

- **Vérité.** Θ = L + 0,1 I, avec L le laplacien pondéré (poids U(2, 5)) d'un graphe
  BA, ER(0,1), WS(5, 0,1) ou RG(0,2) sur p = 50 nœuds.
- **Données.** Gaussiennes ou t3, de matrice d'échelle Θ⁻¹ ; n ∈ {105, 500} ;
  10 tirages par configuration.
- **Sélection.** Validation croisée à 4 blocs aléatoires (les tirages sont
  i.i.d.), même grille, sur l'échantillon seul.
- **Scores, calculés contre la vérité.**
  - L'AUC du classement des |corrélations partielles|.
  - Le F1 des |E| plus fortes.
  - Les deux sont rapportés au λ choisi par les données (résultat principal) et au meilleur λ connaissant la vérité (borne optimiste, secondaire).

## Données animals

Elles sont binaires et leurs observations ne sont pas i.i.d. : aucun critère
de vraisemblance n'y est valable. Elles ne servent qu'à une description
(modularité à nombre d'arêtes fixé, comparée à un graphe aléatoire de même
taille), sans conclusion sur l'intérêt des modèles.

## Écarts au protocole

**2026-12-11, après le premier passage (gradient conjugué, départ ACP unique).**
Le passage synthétique a été arrêté à 1 343 tâches sur 9 600 et archivé dans
`results/graph_protocol_cg_20261211`. Le passage GNSS était complet. Deux
écarts, puis tout est relancé :

1. **Solveur et départs multiples des modèles factoriels.** Avec k ≥ 10, le coût
   a plusieurs minima locaux. Sur RG, t3, n = 105, 16 départs donnent 6 à 8
   minima distincts, avec un F1 de 0,71 à 0,85, et le départ ACP n'est pas le
   meilleur. Le gradient conjugué sur la variété quotient (U, S, d) ne converge
   pas en 20 000 itérations : les facteurs faibles y laissent des directions
   presque plates. Le modèle est désormais écrit Σ = L Lᵀ + diag(e^s), avec le
   même coût, et résolu par L-BFGS (`hdrlib`, géométrie `lowrank`). Pour
   k ≥ 10, le chemin en λ part de 5 points (ACP et 4 tirages, graine fixe) ;
   pour chaque λ, on garde le point de plus faible coût **d'apprentissage**.
   Le choix ne regarde donc ni la validation ni le test.
2. **Grille de rang GNSS étendue à 12 et 16.** Au premier passage, EGFM
   choisissait k = 8, le bord de la grille, dans les 5 blocs. Cet ajout est
   décidé après avoir vu ce choix, et le signaler est la seule façon de le
   rendre honnête. Les résultats du premier passage sont conservés pour
   comparaison.
