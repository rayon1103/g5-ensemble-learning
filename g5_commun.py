"""Code commun au notebook et au site : nettoyage, prétraitement et classes maison.
Repris du notebook G5 sans changement de logique."""
import re
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

SEED = 42
REPLICATE_ARTICLE = False


def snake(df):
    df = df.copy()
    df.columns = [re.sub(r"[^0-9a-z]+", "_", str(c).lower()).strip("_") for c in df.columns]
    return df

def basic_clean(df):
    """Noms de colonnes, espaces/casse, '?' -> NaN, conversion numérique."""
    df = snake(df)
    for c in df.select_dtypes(exclude="number").columns:
        s = df[c].astype(object).map(lambda v: str(v).strip().lower() if pd.notna(v) else np.nan)
        s = s.replace({"?": np.nan, "": np.nan, "nan": np.nan, "na": np.nan})
        n = pd.to_numeric(s, errors="coerce")
        df[c] = n if n.notna().sum() == s.notna().sum() else s
    return df

def dedup(df):
    if REPLICATE_ARTICLE: return df
    return df.drop_duplicates().reset_index(drop=True)

def drop_leaks(df, cols):
    cols = [c for c in cols if c in df.columns]
    if REPLICATE_ARTICLE: return df
    return df.drop(columns=cols)

def has(df, *cols): return all(c in df.columns for c in cols)

def ratio(a, b): return a / b.replace(0, np.nan)

class IQRClipper(BaseEstimator, TransformerMixin):
    """Écrête les valeurs extrêmes ; bornes apprises sur le train seulement."""
    def __init__(self, factor=3.0): self.factor = factor
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        q1, q3 = np.percentile(X, [25, 75], axis=0); iqr = q3 - q1
        skip = np.array([len(np.unique(col)) <= 10 for col in X.T]) | (iqr == 0)
        self.low_ = np.where(skip, -np.inf, q1 - self.factor*iqr)
        self.high_ = np.where(skip, np.inf, q3 + self.factor*iqr)
        self.n_features_in_ = X.shape[1]
        return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.low_, self.high_)
    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)

def make_preprocessor(X):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("clip", IQRClipper()), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"))]), cat),
    ], verbose_feature_names_out=False)

def prepare(X, y, groups=None):
    """Encodage de la cible et découpage stratifié 80/20 (par groupe si fourni)."""
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.nunique() > 1]
    le = LabelEncoder(); y = le.fit_transform(y)
    if groups is None:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED); gtr = None
    else:
        groups = np.asarray(groups)
        tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, groups))
        Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, gtr=gtr, classes=[str(c) for c in le.classes_])
