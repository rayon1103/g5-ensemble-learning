"""Les 5 datasets de la démo : lecture, variables créées (comme dans le notebook) et cible."""
from pathlib import Path
import pandas as pd
from g5_commun import basic_clean, dedup, prepare, ratio

DATA = Path(__file__).parent / "data"

def lire(cle):
    return dedup(basic_clean(pd.read_csv(DATA / f"{cle}.csv")))

def creer_variables(cle, df):
    """Feature engineering du notebook, appliqué aussi au patient saisi dans le site."""
    df = df.copy()
    if cle == "D2":
        df["fc_reserve"] = (220 - df["age"]) - df["thalach"]
        df["hypertension"] = (df["trestbps"] >= 140).astype(int)
        df["chol_eleve"] = (df["chol"] >= 240).astype(int)
    elif cle == "D6":
        df["bili_ratio"] = ratio(df["db"], df["tb"])
        df["ast_alt"] = ratio(df["sgot"], df["sgpt"])
    elif cle == "D9":
        for c in ["glucose", "bloodpressure", "skinthickness", "insulin", "bmi"]:
            df[c] = df[c].replace(0, float("nan"))
        df["obesite"] = (df["bmi"] >= 30).astype(int)
        df["glucose_x_bmi"] = df["glucose"] * df["bmi"]
        df["homa_approx"] = df["glucose"] * df["insulin"] / 405
    elif cle == "D12":
        df["bu_sc"] = ratio(df["bu"], df["sc"])
        df["anemie_hb"] = (df["hemo"] < 12).astype(int).where(df["hemo"].notna())
    elif cle == "D16":
        df["score_clinique"] = df[list(df.columns[:11])].sum(axis=1)
    return df

CIBLE = {"D2": "target", "D6": "selector", "D9": "outcome", "D12": "classification", "D16": "class"}
MODELE = {"D2": "Classical Stacking", "D6": "CatBoost", "D9": "CatBoost", "D12": "Extra Trees", "D16": "Extra Trees"}

def brut(cle):
    """Variables saisies par l'utilisateur (sans variables créées) et cible codée comme dans le notebook."""
    df = lire(cle); c = CIBLE[cle]
    y = df[c]
    if cle == "D6": y = (y == 1).astype(int)
    if cle == "D12": y = (y == "ckd").astype(int)
    return df.drop(columns=c), y

def decouper(cle):
    X, y = brut(cle)
    return prepare(creer_variables(cle, X), y)
