# Protocole : apport du modèle factoriel et de la vraisemblance elliptique

Ce protocole a été fixé le 11 décembre 2026, avant les calculs. Les
modifications apportées ensuite sont décrites et datées dans la dernière
section.

## Questions

1. La vraisemblance elliptique (loi t) décrit-elle mieux les données que la
   vraisemblance gaussienne, et retrouve-t-elle mieux le graphe ?
2. La contrainte factorielle Σ = U S Uᵀ + diag(d), de rang k, apporte-t-elle un
   gain lorsque la pénalité λ est choisie par validation croisée ?

## Méthodes comparées

| Méthode | Vraisemblance | Contrainte sur Σ |
|---|---|---|
| GGM | gaussienne | aucune |
| EGM | loi t | aucune |
| GGFM | gaussienne | factorielle, rang k |
| EGFM | loi t | factorielle, rang k |

Les quatre méthodes minimisent la log-vraisemblance négative pénalisée de
l'article ECML 2023, avec un lissage ε = 10⁻³ de la valeur absolue. Les solutions sont
calculées le long d'un chemin en λ croissant, chaque problème étant initialisé
par la solution du précédent.

## Règles communes

**Grilles d'hyperparamètres.** Pour un jeu de données, toutes les méthodes
partagent les mêmes grilles.

| Hyperparamètre | Données GNSS | Données synthétiques |
|---|---|---|
| λ | 0 et 7 valeurs géométriques de 10⁻³ à 0,3 | identique |
| ν (EGM, EGFM) | 30, 10, 5, 3 | 10, 3 |
| k (GGFM, EGFM) | 1, 2, 3, 4, 6, 8, 12, 16 | 5, 10, 20 |

Les grilles des données synthétiques sont réduites pour limiter le coût de
calcul. Les rangs 12 et 16 des données GNSS ont été ajoutés après un premier
passage (voir « Modifications du protocole »).

**Sélection.** La validation croisée est imbriquée. Pour chaque méthode et
chaque bloc externe, on retient les hyperparamètres qui maximisent la
log-vraisemblance moyenne de validation sur les blocs internes. Le modèle est
ensuite réestimé sur tout l'ensemble d'apprentissage externe, puis évalué sur le
bloc de test, qui n'intervient jamais dans le choix.

**Score.** Les densités sont normalisées, constantes comprises : N(0, Σ) dans le
cas gaussien, t_ν(0, Σ) dans le cas elliptique. Les deux familles sont ainsi
comparables.

**Convergence.** Chaque problème est résolu jusqu'à une norme de gradient de
10⁻⁶, avec au plus 20 000 itérations. Cette limite a été fixée après un essai de
temps de calcul, avant tout résultat. La norme finale est enregistrée, et les
ajustements qui restent au-dessus de 10⁻³ sont comptés et signalés.

**Incertitude.** On donne la moyenne et l'écart type sur les blocs externes, ou
sur les tirages pour les données synthétiques. Les méthodes sont comparées par
différences appariées, bloc par bloc ou tirage par tirage. Les valeurs
individuelles sont conservées.

## Données GNSS du Piton de la Fournaise

- **Variable.** Incrément journalier d'altitude x_t − x_{t−1}, défini lorsque les
  deux jours sont observés. Les positions elles-mêmes ont une autocorrélation de
  0,997 à un jour et ne peuvent pas être traitées comme des tirages indépendants.
- **Stations.** Les stations auxquelles il manque plus de 20 % des incréments sont
  exclues. Les valeurs manquantes ne sont pas imputées.
- **Découpage.** Cinq blocs externes contigus dans le temps, et quatre blocs
  internes construits de la même façon. Dix jours sont retirés de l'apprentissage
  de part et d'autre de chaque bloc évalué, car les incréments ont une
  autocorrélation de −0,29 à un jour.
- **Estimation.** Elle porte sur les jours complets de l'apprentissage. Le centrage
  et l'échelle de chaque station sont calculés sur ces jours, puis appliqués au
  test.
- **Score de test.** Densité marginale des stations observées chaque jour, obtenue
  en restreignant Σ à ces stations, ce qui est exact pour les deux familles.
- **Analyse secondaire.** Le score est recalculé en séparant les jours dont la
  norme de l'incrément dépasse le quantile à 99 % de l'apprentissage.
- **Stabilité du graphe.** Indice de Jaccard moyen, entre blocs externes, des 2p
  arêtes de plus forte corrélation partielle en valeur absolue.

## Données synthétiques

- **Graphes.** Barabási-Albert (BA), Erdős-Rényi (ER, probabilité 0,1),
  Watts-Strogatz (WS, 5 voisins, probabilité 0,1) et géométrique aléatoire (RG,
  rayon 0,2), sur p = 50 nœuds, comme dans le supplément de l'article.
- **Matrice de précision.** Θ = L + 0,1 I, où L est le laplacien du graphe, avec des
  poids uniformes entre 2 et 5.
- **Tirages.** Loi gaussienne ou loi t à 3 degrés de liberté, de matrice d'échelle
  Θ⁻¹, avec n = 105 ou 500 observations et dix tirages par configuration.
- **Sélection.** Validation croisée à quatre blocs aléatoires, les observations
  étant indépendantes.
- **Scores.** Aire sous la courbe ROC du classement des corrélations partielles en
  valeur absolue, et F1 des |E| plus fortes, par rapport au graphe vrai. Le résultat
  principal est donné au λ choisi par validation croisée. Le score au meilleur λ
  connaissant le graphe vrai est donné à titre de borne optimiste.

## Données animals

Ces données sont binaires et leurs observations ne sont pas des tirages
indépendants, si bien qu'aucun critère de vraisemblance ne s'y applique. Elles ne
font l'objet que d'une description des graphes obtenus, sans conclusion sur
l'intérêt des modèles.

## Modifications du protocole

Les deux modifications suivantes datent du 11 décembre 2026. Elles font suite à un
premier passage, complet sur les données GNSS et interrompu après 1 343 des 9 600
ajustements synthétiques. Tous les calculs ont ensuite été repris avec le protocole
modifié.

1. **Résolution des modèles factoriels.** Pour k ≥ 10, le coût a plusieurs minima
   locaux : sur un graphe RG avec la loi t et n = 105, seize points de départ
   conduisent à six à huit minima distincts, de F1 compris entre 0,71 et 0,85. Le
   gradient conjugué sur la variété quotient n'atteignait pas non plus la tolérance
   en 20 000 itérations. Le même coût est désormais minimisé par L-BFGS avec la
   paramétrisation Σ = L Lᵀ + diag(eˢ). Pour k ≥ 10, le chemin en λ est calculé
   depuis cinq points de départ (une analyse en composantes principales et quatre
   tirages aléatoires), et on garde pour chaque λ la solution de plus faible coût
   d'apprentissage. Ce choix n'utilise ni la validation ni le test.
2. **Rangs 12 et 16 sur les données GNSS.** Lors du premier passage, EGFM retenait
   k = 8, la plus grande valeur de la grille, dans les cinq blocs. La grille a donc
   été étendue après l'observation de ce choix.
