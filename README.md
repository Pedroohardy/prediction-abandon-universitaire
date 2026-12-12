
# Prédiction de l'abandon universitaire

Projet de Machine Learning réalisé dans le cadre du Master 2 Économie à l'Université de Tours (2026-2027).

## Objectif

Étudier les facteurs associés à l'abandon universitaire et prédire le risque d'abandon à partir des caractéristiques individuelles, socio-économiques et académiques des étudiants.

## Données

Predict Students' Dropout and Academic Success — UCI Machine Learning Repository.

## Outils

Python, pandas, scikit-learn, matplotlib et seaborn.

### Analyse exploratoire des données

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

### Prétraitement des données
- Séparation stratifiée des données : 80 % entraînement et 20 % test.
- Standardisation des variables quantitatives et encodage des variables qualitatives.
- Construction et vérification du pipeline de prétraitement (19 à 81 colonnes).