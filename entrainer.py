"""Réentraîne les 5 modèles du site : python entrainer.py
Même protocole que le notebook : 80/20 stratifié, GridSearchCV 5 plis, seed 42."""
import json, joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from g5_commun import SEED, make_preprocessor
from g5_modeles import get_models
from jeux import MODELE, decouper

ICI = Path(__file__).parent; (ICI / "modeles").mkdir(exist_ok=True)
scores = {}
for cle, nom in MODELE.items():
    d = decouper(cle); est, grille = get_models()[nom]
    pipe = Pipeline([("pre", make_preprocessor(d["Xtr"])), ("model", est)])
    gs = GridSearchCV(pipe, grille, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                      scoring="f1_weighted").fit(d["Xtr"], d["ytr"])
    m = gs.best_estimator_; p, pr = m.predict(d["Xte"]), m.predict_proba(d["Xte"])
    binaire = len(d["classes"]) == 2; moy = "binary" if binaire else "weighted"
    auc = roc_auc_score(d["yte"], pr[:, 1]) if binaire else roc_auc_score(d["yte"], pr, multi_class="ovr", average="weighted")
    scores[cle] = dict(modele=nom, accuracy=accuracy_score(d["yte"], p), f1=f1_score(d["yte"], p, average=moy),
                       recall=recall_score(d["yte"], p, average=moy), auc=auc, n_train=len(d["ytr"]), n_test=len(d["yte"]))
    joblib.dump(m, ICI / "modeles" / f"{cle}.joblib", compress=3)
    print(cle, nom, {k: round(v, 3) if isinstance(v, float) else v for k, v in scores[cle].items()}, gs.best_params_)
(ICI / "modeles" / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
