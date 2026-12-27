"""Les 15 variantes du notebook G5 (mêmes réglages, grille rapide FAST=True)."""
import warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, StackingClassifier, BaggingClassifier,
                              GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
warnings.filterwarnings("ignore")
SEED, FAST, MODELS_TO_RUN = 42, True, None


class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Dagging (Ting & Witten, 1997) : le train est découpé en k sous-ensembles DISJOINTS et
    stratifiés ; un modèle de base est appris sur chacun, puis les probabilités sont moyennées.
    (Contrairement au bagging, il n'y a pas de tirage avec remise.)"""
    def __init__(self, estimator=None, n_estimators=10, random_state=None):
        self.estimator, self.n_estimators, self.random_state = estimator, n_estimators, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y); self.n_features_in_ = X.shape[1]
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier(random_state=self.random_state)
        k = int(max(2, min(self.n_estimators, np.unique(y, return_counts=True)[1].min())))
        skf = StratifiedKFold(k, shuffle=True, random_state=self.random_state)
        self.estimators_ = [clone(base).fit(X[idx], y[idx]) for _, idx in skf.split(X, y)]
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float); P = np.zeros((len(X), len(self.classes_)))
        for est in self.estimators_:
            P[:, np.searchsorted(self.classes_, est.classes_)] += est.predict_proba(X)
        return P / len(self.estimators_)

    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    """LogitBoost (Friedman, Hastie & Tibshirani, 2000) : boosting par méthode de Newton sur la
    log-vraisemblance logistique, avec des arbres de régression comme apprenants faibles.
    Multiclasse : un LogitBoost binaire par classe (un-contre-tous), probabilités renormalisées."""
    def __init__(self, n_estimators=100, learning_rate=0.5, max_depth=1, random_state=None):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.random_state = max_depth, random_state

    def _fit_binary(self, X, y01):
        F, trees = np.zeros(len(X)), []
        for _ in range(self.n_estimators):
            p = 1 / (1 + np.exp(-2 * F))
            w = np.clip(p * (1 - p), 1e-6, None)          # poids de Newton
            z = np.clip((y01 - p) / w, -4, 4)             # réponse de travail (bornée)
            t = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            t.fit(X, z, sample_weight=w)
            F += 0.5 * self.learning_rate * t.predict(X); trees.append(t)
        return trees

    def _margin(self, trees, X):
        return 0.5 * self.learning_rate * np.sum([t.predict(X) for t in trees], axis=0)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y); self.n_features_in_ = X.shape[1]
        targets = [self.classes_[1]] if len(self.classes_) == 2 else list(self.classes_)
        self.trees_ = [self._fit_binary(X, (y == c).astype(float)) for c in targets]
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        P = np.column_stack([1 / (1 + np.exp(-2 * self._margin(t, X))) for t in self.trees_])
        if len(self.classes_) == 2: return np.column_stack([1 - P[:, 0], P[:, 0]])
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# Famille de chaque variante (pour les synthèses « Bagging / Boosting / Stacking » de l'article)
APPROCHE = {**{m: "Bagging" for m in ["Classical Bagging", "Decision Tree", "Dagging", "Random Forest",
                                       "Extra Trees", "Random Subspace"]},
            **{m: "Boosting" for m in ["Classical Boosting", "AdaBoost", "CatBoost", "XGBoost",
                                        "LightGBM", "LogitBoost"]},
            **{m: "Stacking" for m in ["Classical Stacking", "Two-Level Stacking", "Multi-Level Stacking"]}}
MODEL_NAMES = list(APPROCHE)


def get_models():
    dt = lambda **kw: DecisionTreeClassifier(random_state=SEED, **kw)
    xgb_ = lambda **kw: XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1, **kw)
    lgbm_ = lambda **kw: LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1, **kw)
    lr = lambda: LogisticRegression(max_iter=2000)

    # --- Bagging (6) -----------------------------------------------------------
    bagging = BaggingClassifier(dt(), n_estimators=100, random_state=SEED, n_jobs=-1)
    tree = dt()
    dagging = DaggingClassifier(dt(), n_estimators=10, random_state=SEED)
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    et = ExtraTreesClassifier(random_state=SEED, n_jobs=-1)
    subspace = BaggingClassifier(dt(), n_estimators=100, bootstrap=False, max_samples=1.0,
                                 max_features=0.5, random_state=SEED, n_jobs=-1)   # Ho (1998)
    # --- Boosting (6) ----------------------------------------------------------
    gboost = GradientBoostingClassifier(random_state=SEED)                       # boosting « classique » (Friedman, 2001)
    ada = AdaBoostClassifier(random_state=SEED)                                  # souches de décision par défaut
    cat = CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1, allow_writing_files=False)
    xgb = xgb_()
    lgbm = lgbm_(learning_rate=0.05)
    logit = LogitBoostClassifier(random_state=SEED)
    # --- Stacking (3) ----------------------------------------------------------
    # Classique (Wolpert, 1992) : apprenants de base SIMPLES et hétérogènes -> méta-modèle LR
    classical = StackingClassifier(
        estimators=[("dt", dt(max_depth=5)), ("knn", KNeighborsClassifier(15)),
                    ("svm", SVC(probability=True, random_state=SEED)), ("nb", GaussianNB())],
        final_estimator=lr(), cv=5, stack_method="predict_proba", n_jobs=-1)
    # Deux niveaux : niveau 0 = ENSEMBLES (RF, ET, XGB, SVM), niveau 1 = LR (= « Stacking » de la v1)
    two_level = StackingClassifier(
        estimators=[("rf", RandomForestClassifier(n_estimators=200, random_state=SEED)),
                    ("et", ExtraTreesClassifier(n_estimators=200, random_state=SEED)),
                    ("xgb", xgb_(n_estimators=150, max_depth=3)),
                    ("svm", SVC(probability=True, random_state=SEED))],
        final_estimator=lr(), cv=5, stack_method="predict_proba", n_jobs=-1)
    # Multi-niveaux : deux sous-stacks (arbres / modèles diversifiés) -> méta-modèle final
    stack_arbres = StackingClassifier(
        estimators=[("rf", RandomForestClassifier(n_estimators=200, random_state=SEED)),
                    ("et", ExtraTreesClassifier(n_estimators=200, random_state=SEED)),
                    ("xgb", xgb_(n_estimators=150, max_depth=3)),
                    ("lgbm", lgbm_(n_estimators=150, learning_rate=0.05))],
        final_estimator=lr(), cv=3, stack_method="predict_proba")
    stack_divers = StackingClassifier(
        estimators=[("knn", KNeighborsClassifier(15)), ("nb", GaussianNB()),
                    ("lr", lr()), ("dt", dt(max_depth=5))],
        final_estimator=lr(), cv=3, stack_method="predict_proba")
    multi_level = StackingClassifier(
        estimators=[("stack_arbres", stack_arbres), ("stack_divers", stack_divers)],
        final_estimator=lr(), cv=3, stack_method="predict_proba", n_jobs=-1)

    if FAST:   # 1 à 2 combinaisons par modèle
        g = {"Classical Bagging": {"model__n_estimators": [100]},
             "Decision Tree": {"model__max_depth": [None, 5]},
             "Dagging": {"model__n_estimators": [5, 10]},
             "Random Forest": {"model__n_estimators": [200], "model__max_depth": [None, 6]},
             "Extra Trees": {"model__n_estimators": [200], "model__max_depth": [None, 6]},
             "Random Subspace": {"model__max_features": [0.5, 0.7]},
             "Classical Boosting": {"model__n_estimators": [100], "model__max_depth": [3]},
             "AdaBoost": {"model__n_estimators": [100], "model__learning_rate": [0.5, 1.0]},
             "CatBoost": {"model__iterations": [300], "model__depth": [4, 6]},
             "XGBoost": {"model__n_estimators": [150], "model__max_depth": [3, 5], "model__learning_rate": [0.1]},
             "LightGBM": {"model__n_estimators": [200], "model__num_leaves": [15, 31]},
             "LogitBoost": {"model__n_estimators": [100], "model__max_depth": [1, 3]},
             "Classical Stacking": {"model__final_estimator__C": [1.0]},
             "Two-Level Stacking": {"model__final_estimator__C": [1.0]},
             "Multi-Level Stacking": {"model__final_estimator__C": [1.0]}}
    else:      # grilles complètes pour le rapport
        g = {"Classical Bagging": {"model__n_estimators": [50, 100, 200], "model__max_samples": [0.7, 1.0]},
             "Decision Tree": {"model__max_depth": [None, 3, 5, 10], "model__min_samples_leaf": [1, 5, 10],
                               "model__criterion": ["gini", "entropy"]},
             "Dagging": {"model__n_estimators": [3, 5, 10], "model__estimator__max_depth": [None, 5]},
             "Random Forest": {"model__n_estimators": [200, 500], "model__max_depth": [None, 5, 10],
                               "model__min_samples_leaf": [1, 3, 5], "model__class_weight": [None, "balanced"]},
             "Extra Trees": {"model__n_estimators": [200, 500], "model__max_depth": [None, 5, 10],
                             "model__min_samples_leaf": [1, 3, 5]},
             "Random Subspace": {"model__n_estimators": [50, 100, 200], "model__max_features": [0.3, 0.5, 0.7]},
             "Classical Boosting": {"model__n_estimators": [100, 300], "model__learning_rate": [0.05, 0.1],
                                    "model__max_depth": [2, 3, 5]},
             "AdaBoost": {"model__n_estimators": [50, 100, 300], "model__learning_rate": [0.1, 0.5, 1.0]},
             "CatBoost": {"model__iterations": [300, 600], "model__depth": [4, 6, 8],
                          "model__learning_rate": [0.03, 0.1]},
             "XGBoost": {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 7],
                         "model__learning_rate": [0.01, 0.05, 0.1], "model__subsample": [0.8, 1.0]},
             "LightGBM": {"model__n_estimators": [100, 300], "model__num_leaves": [7, 15, 31],
                          "model__learning_rate": [0.03, 0.1], "model__min_child_samples": [5, 20]},
             "LogitBoost": {"model__n_estimators": [50, 100, 200], "model__max_depth": [1, 2, 3],
                            "model__learning_rate": [0.1, 0.5]},
             "Classical Stacking": {"model__final_estimator__C": [0.1, 1.0, 10.0]},
             "Two-Level Stacking": {"model__final_estimator__C": [0.1, 1.0, 10.0]},
             "Multi-Level Stacking": {"model__final_estimator__C": [0.1, 1.0, 10.0]}}

    est = dict(zip(MODEL_NAMES, [bagging, tree, dagging, rf, et, subspace, gboost, ada, cat, xgb, lgbm, logit,
                                  classical, two_level, multi_level]))
    keep = MODEL_NAMES if MODELS_TO_RUN is None else [m for m in MODEL_NAMES if m in MODELS_TO_RUN]
    return {m: (est[m], g[m]) for m in keep}
