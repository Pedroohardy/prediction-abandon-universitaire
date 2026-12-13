
# Prédiction de l'abandon universitaire

Projet de Machine Learning réalisé dans le cadre du Master 2 Économie à l'Université de Tours (2026-2027).

## Objectif

Étudier les facteurs associés à l'abandon universitaire et prédire le risque d'abandon à partir des caractéristiques individuelles, socio-économiques et académiques des étudiants.

## Données

Predict Students' Dropout and Academic Success — UCI Machine Learning Repository.

## Outils

Python, pandas, scikit-learn, matplotlib et seaborn.

## Analyse exploratoire des données

Notebook : `01_analyse_exploratoire.ipynb`

- Présentation de la base de données (4 424 étudiants et 37 variables).
- Identification des variables qualitatives et quantitatives.
- Analyse des statistiques descriptives.
- Vérification des valeurs manquantes, des doublons, des valeurs atypiques et des variables constantes.
- Identification des informations inconnues et des modalités rares.
- Analyse de la répartition de la variable cible et du déséquilibre des classes.
- Analyse de 33 variables explicatives, hors variables macroéconomiques.
- Regroupement de certaines modalités qualitatives pour faciliter la visualisation.
- Analyse graphique des relations entre les caractéristiques des étudiants et l'abandon universitaire.
- Réalisation d'une matrice de corrélation de Pearson sur les 15 variables quantitatives.

Les premières observations mettent en évidence des associations entre l'abandon universitaire, les caractéristiques individuelles, la situation financière et les résultats académiques des étudiants.

Cette analyse permet d'orienter les choix de prétraitement et de sélection des variables en fonction de notre objectif de prédiction dès l'inscription.

## Prétraitement des données

Notebook : `02_pretraitement.ipynb`

- Définition de la variable cible binaire : abandon (1) et réussite universitaire (0).
- Exclusion des étudiants encore inscrits, soit un échantillon final de 3 630 étudiants.
- Choix d'une prédiction du risque d'abandon dès l'inscription à l'université.
- Exclusion des variables non pertinentes ou non disponibles au moment de la prédiction.
- Sélection de 19 variables explicatives : 16 qualitatives et 3 quantitatives.
- Nettoyage des noms de colonnes.
- Regroupement des modalités qualitatives afin de simplifier leur encodage, avec une réduction de 213 à 78 modalités (63,4 %).
- Conservation des catégories inconnues et vérification de l'absence de nouvelles valeurs manquantes.
- Séparation de la variable cible et des variables explicatives.
- Séparation stratifiée des données : 80 % pour l'entraînement (2 904 étudiants) et 20 % pour le test (726 étudiants).
- Vérification de la répartition des classes dans les deux échantillons.
- Standardisation des variables quantitatives avec StandardScaler.
- Encodage des variables qualitatives avec OneHotEncoder.
- Construction du pipeline de prétraitement avec ColumnTransformer.
- Vérification du fonctionnement du prétraitement sur les données d'entraînement, avec un passage de 19 à 81 colonnes après transformation.

Cette étape permet de préparer les données tout en conservant les principales informations sur les étudiants.

Le pipeline de prétraitement sera directement intégré aux modèles de classification afin d'appliquer les transformations lors de la validation croisée et d'éviter les fuites de données liées au prétraitement.

Les données sont désormais prêtes pour l'entraînement, la comparaison et l'optimisation des modèles de Machine Learning.

## Centralisation du prétraitement

Fichier : `pretraitement.py`

- Centralisation des fonctions de chargement et de sélection des données.
- Regroupement des modalités qualitatives.
- Séparation stratifiée des données d'entraînement et de test.
- Construction du pipeline de prétraitement.
- Réutilisation des fonctions dans les notebooks de modélisation et d'évaluation.

Ce fichier permet d'éviter la répétition du code, de faciliter la maintenance du projet et de garantir un prétraitement identique dans les différents notebooks.

## Modélisation du risque d'abandon universitaire

Notebook : `03_modelisation.ipynb`

- Mise en place d'une validation croisée stratifiée à cinq plis.
- Choix des métriques d'évaluation : accuracy, précision, rappel, F1-score et ROC-AUC.
- Sélection du F1-score comme principal critère de comparaison.
- Construction d'un modèle de référence et de sept modèles de classification : régression logistique, KNN, SVM, arbre de décision, Random Forest, Gradient Boosting et réseau de neurones.
- Comparaison des performances initiales des modèles.
- Optimisation des hyperparamètres avec GridSearchCV.
- Prise en compte du déséquilibre des classes par la pondération.
- Analyse du surapprentissage et de la stabilité des modèles.
- Comparaison des performances avant et après optimisation.
- Sélection des caractéristiques par pénalisation L1, avec 21 coefficients sur 81 ramenés à zéro.
- Comparaison des régressions logistiques avec pénalisation L1 et L2.
- Sélection de quatre modèles prédictifs : SVM, régression logistique L2, régression logistique L1 et Random Forest.
- Sauvegarde des modèles retenus et du modèle de référence avec Joblib.

Après optimisation, le SVM présente le meilleur F1-score moyen (0,7052), tandis que le Random Forest obtient le meilleur rappel (0,7441).

La pénalisation L1 permet de ramener 25,93 % des coefficients à zéro tout en conservant des performances proches de celles de la régression logistique L2.

Les modèles retenus seront évalués sur les données de test dans le prochain notebook, puis interprétés afin de mieux comprendre les caractéristiques associées au risque d'abandon universitaire.

## Évaluation et interprétation des modèles

Notebook : `04_evaluation_interpretation.ipynb`

- Chargement des modèles retenus lors de la modélisation.
- Évaluation des performances sur les données de test.
- Comparaison des résultats obtenus en validation croisée et sur les données de test.
- Analyse des erreurs de prédiction à l'aide des matrices de confusion.
- Comparaison des courbes ROC et des scores AUC-ROC.
- Interprétation des coefficients de la régression logistique L2.
- Analyse économétrique complémentaire avec Statsmodels.
- Étude de la significativité individuelle et conjointe des coefficients.
- Analyse de l'importance des variables avec la Random Forest.
- Analyse de l'importance des variables par permutation.
- Interprétation globale et individuelle des prédictions avec la méthode SHAP.
- Présentation des limites et des pistes d'amélioration.
- Conclusion générale et réponse à la problématique.

Sur les données de test, la régression logistique L2 obtient le meilleur F1-score (0,6806), tandis que le SVM présente la meilleure AUC-ROC (0,8104).

La régression logistique L2 permet d'identifier 212 des 284 étudiants ayant réellement abandonné leurs études, soit 74,65 %.

Les différentes méthodes d'interprétation mettent notamment en évidence l'importance de la bourse, de l'endettement, de l'âge, du genre et de la filière universitaire. L'analyse économétrique complète ces résultats en identifiant 10 variables statistiquement significatives parmi les 18 étudiées.

Notre étude montre qu'il est possible d'identifier une partie importante des étudiants à risque dès l'inscription. Après des vérifications supplémentaires, ces résultats pourraient aider les établissements universitaires à mettre en place un accompagnement adapté.

## Installation et exécution du projet

Le projet a été réalisé avec Python dans un environnement virtuel.

Pour reproduire notre travail, il est nécessaire de créer un environnement virtuel et d'installer les bibliothèques indiquées dans le fichier `requirements.txt`.

Création de l'environnement virtuel :

```bash
python -m venv .venv
```

Activation de l'environnement sous Windows :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installation des bibliothèques :

```bash
python -m pip install -r requirements.txt
```

Les notebooks doivent ensuite être exécutés dans l'ordre suivant :

1. `01_analyse_exploratoire.ipynb`
2. `02_pretraitement.ipynb`
3. `03_modelisation.ipynb`
4. `04_evaluation_interpretation.ipynb`

Le fichier `pretraitement.py` contient les fonctions utilisées pour préparer les données et garantir la cohérence du prétraitement entre les notebooks.

Les modèles entraînés sont sauvegardés dans le dossier `modeles/` afin de pouvoir les réutiliser lors de l'évaluation finale.

## Utilisation de l'intelligence artificielle

Dans le cadre de ce projet, nous avons utilisé ChatGPT comme outil d'accompagnement pour :

- Comprendre les méthodes statistiques et les modèles de Machine Learning.
- Aider à la rédaction, à la correction et à l'amélioration du code Python.
- Identifier et résoudre certaines erreurs rencontrées lors de la programmation.
- Comprendre et interpréter les résultats obtenus.
- Améliorer la rédaction des commentaires, des analyses et de la documentation.

Les réponses et les propositions de l'intelligence artificielle ont été discutées, adaptées et vérifiées au cours du projet.

Les choix méthodologiques, l'exécution du code et la validation des résultats restent sous notre responsabilité.