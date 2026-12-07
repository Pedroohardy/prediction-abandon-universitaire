import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Chargement et sélection des données
def charger_donnees():
    df = pd.read_csv("data/data.csv", sep=";")

    # Sélection des étudiants
    df_binary = df[df["Target"] != "Enrolled"].copy()

    # Encodage de la variable cible
    df_binary["Target"] = df_binary["Target"].map({
        "Graduate": 0,
        "Dropout": 1
    })

    # Nettoyage des noms de colonnes
    df_binary.columns = df_binary.columns.str.strip()

    # Variables non retenues
    variables_a_exclure = [
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
        "Nacionality",
        "Tuition fees up to date"
    ]

    df_entree = df_binary.drop(columns=variables_a_exclure)

    return df_entree

# Regroupement des modalités
def regrouper_modalites(df_entree):
    df_prepare = df_entree.copy()

    # Niveau d'études des parents
    groupes_qualification = {
        "Inférieur au secondaire": [9, 10, 11, 12, 14, 19, 26, 29, 30, 35, 36, 37, 38],
        "Secondaire terminé": [1],
        "Enseignement supérieur": [2, 3, 4, 5, 6, 40, 41, 42, 43, 44],
        "Autres formations": [13, 18, 20, 22, 25, 27, 31, 33, 39],
        "Inconnu": [34]
    }

    correspondance = {
        code: groupe
        for groupe, codes in groupes_qualification.items()
        for code in codes
    }

    for col in ["Mother's qualification", "Father's qualification"]:
        df_prepare[col] = df_entree[col].map(correspondance)

    # Professions des parents
    groupes_professions = {
        "Cadres et professions intellectuelles": [1, 2, 112, 114, 121, 122, 123, 124, 125],
        "Professions intermédiaires": [3, 131, 132, 134, 135],
        "Employés administratifs, services et vente": [4, 5, 141, 143, 144, 151, 152, 153, 154],
        "Agriculteurs, artisans et ouvriers qualifiés": [6, 7, 8, 161, 163, 171, 172, 173, 174, 175, 181, 182, 183],
        "Travailleurs non qualifiés": [9, 191, 192, 193, 194, 195],
        "Professions militaires": [10, 101, 102, 103],
        "Étudiants": [0],
        "Autres situations": [90],
        "Situation inconnue": [99]
    }

    correspondance_professions = {
        code: groupe
        for groupe, codes in groupes_professions.items()
        for code in codes
    }

    for col in ["Mother's occupation", "Father's occupation"]:
        df_prepare[col] = df_entree[col].map(correspondance_professions)

    # Mode de candidature
    groupes_candidature = {
        "Admission générale": [1, 17, 18],
        "Admission des plus de 23 ans": [39],
        "Transfert ou réorientation": [42, 43, 51, 57],
        "Formation technique ou cycle court": [44, 53],
        "Autre diplôme supérieur": [7],
        "Autres voies d'admission": [2, 5, 10, 15, 16, 26, 27]
    }

    correspondance_candidature = {
        code: groupe
        for groupe, codes in groupes_candidature.items()
        for code in codes
    }

    df_prepare["Application mode"] = df_entree["Application mode"].map(
        correspondance_candidature
    )

    # Ordre de candidature
    correspondance_ordre = {
        0: "Premier choix",
        1: "Premier choix",
        2: "Deuxième choix",
        3: "Troisième choix",
        4: "Quatrième choix",
        5: "Cinquième choix",
        6: "Sixième choix",
        7: "Septième choix",
        8: "Huitième choix",
        9: "Neuvième choix"
    }

    df_prepare["Application order"] = df_entree["Application order"].map(
        correspondance_ordre
    )

    # Diplôme précédent
    groupes_qualification_precedente = {
        "Secondaire terminé": [1],
        "Inférieur au secondaire terminé": [9, 10, 12, 14, 15, 19, 38],
        "Enseignement supérieur": [2, 3, 4, 5, 6, 40, 43],
        "Formation technique ou professionnelle": [39, 42]
    }

    correspondance_qualification_precedente = {
        code: groupe
        for groupe, codes in groupes_qualification_precedente.items()
        for code in codes
    }

    df_prepare["Previous qualification"] = df_entree["Previous qualification"].map(
        correspondance_qualification_precedente
    )

    # Situation matrimoniale
    correspondance_situation = {
        1: "Célibataire",
        2: "Marié",
        3: "Autres",
        4: "Autres",
        5: "Autres",
        6: "Autres"
    }

    df_prepare["Marital status"] = df_entree["Marital status"].map(
        correspondance_situation
    )

    return df_prepare

# Séparation des données
def separer_donnees(df_prepare):
    X = df_prepare.drop(columns=["Target"])
    y = df_prepare["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

# Construction du pipeline de prétraitement
def construire_pretraitement(X):

    # Identification des variables
    variables_quantitatives = [
        "Age at enrollment",
        "Previous qualification (grade)",
        "Admission grade"
    ]

    variables_qualitatives = [
        col for col in X.columns
        if col not in variables_quantitatives
    ]

    # Préparation des variables quantitatives
    preparation_numerique = Pipeline([
        ("normalisation", StandardScaler())
    ])

    # Préparation des variables qualitatives
    preparation_categorielle = Pipeline([
        ("encodage", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Regroupement des transformations
    preparation = ColumnTransformer([
        ("numerique", preparation_numerique, variables_quantitatives),
        ("categorielle", preparation_categorielle, variables_qualitatives)
    ])

    return preparation