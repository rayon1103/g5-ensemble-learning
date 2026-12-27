# G5 – Ensemble Learning pour la prédiction de maladies

Projet 2 (Ensemble Learning – Classification), ESPRIT 2026-2027. Article de référence : Mahajan et al. (2024), https://doi.org/10.1007/s12553-024-00835-w

## Contenu

| Élément | Rôle |
|---|---|
| Notebook G5 (`.ipynb`, déposé à part) | Comparaison complète : 15 variantes × 16 datasets, démarche CRISP-DM |
| `app.py` | Site de démonstration (Streamlit) |
| `entrainer.py` | Réentraîne les 5 modèles du site |
| `g5_commun.py`, `g5_modeles.py` | Prétraitement et modèles repris du notebook |
| `jeux.py`, `formulaire.py` | Datasets de la démo et champs du formulaire |
| `modeles/`, `data/` | Modèles entraînés, 5 datasets et les 240 scores |

## Lancer le site

Python 3.11 ou plus récent (testé avec 3.13).

```
pip install -r requirements.txt
streamlit run app.py
```

Le site s'ouvre sur http://localhost:8501.

## Mettre le site en ligne (Streamlit Community Cloud)

1. Créer un dépôt GitHub et y déposer le contenu de ce dossier.
2. Sur https://share.streamlit.io, se connecter avec GitHub et créer une application.
3. Choisir le dépôt et le fichier `app.py`, sélectionner Python 3.13 dans les paramètres avancés, puis déployer.

## Réentraîner les modèles du site

```
pip install -r requirements-entrainement.txt
python entrainer.py
```

## Exécuter le notebook

1. Ouvrir le notebook dans Google Colab ou Jupyter.
2. Exécuter toutes les cellules. La première cellule de code (commentée) liste toutes les dépendances : la décommenter hors de Colab.
3. Les datasets sont téléchargés automatiquement depuis UCI et Kaggle. En cas d'échec, placer le fichier dans `data/D1.csv`, `data/D2.csv`, etc.
4. `FAST = True` utilise les petites grilles (résultats du rapport). `FAST = False` lance les grilles complètes, beaucoup plus longues.

## Scores des modèles du site

| Famille | Dataset | Modèle | F1 | AUC |
|---|---|---|---|---|
| Cœur | D2 | Classical Stacking | 0,865 | 0,899 |
| Foie | D6 | CatBoost | 0,854 | 0,811 |
| Diabète | D9 | CatBoost | 0,654 | 0,826 |
| Reins | D12 | Extra Trees | 1,000 | 1,000 |
| Peau | D16 | Extra Trees | 1,000 | 0,999 |

Ces scores sont ceux du notebook, sauf pour D6 (0,848 et 0,819 dans le notebook) : le réentraînement donne un écart d'environ 0,01.

**D2 et D3 :** dans ces fichiers Kaggle, `target = 1` signifie « pas de maladie ». Le site en tient compte.

## Datasets

| Code | Source |
|---|---|
| D1 | https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final |
| D2 | https://www.kaggle.com/datasets/nareshbhat/health-care-data-set-on-heart-attack-possibility |
| D3 | https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset |
| D4 | https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data |
| D5 | https://archive.ics.uci.edu/dataset/60 |
| D6 | https://archive.ics.uci.edu/dataset/225 |
| D7 | https://www.kaggle.com/datasets/fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset |
| D8 | https://archive.ics.uci.edu/dataset/529 |
| D9 | https://www.kaggle.com/datasets/abdallamahgoub/diabetes |
| D10 | https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019 |
| D11 | https://archive.ics.uci.edu/dataset/329 |
| D12 | https://www.kaggle.com/datasets/mansoordaku/ckdisease |
| D13 | https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease |
| D14 | https://www.kaggle.com/datasets/harshghadiya/kidneystone |
| D15 | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 |
| D16 | https://archive.ics.uci.edu/dataset/33 |

Les copies de D2, D6, D9, D12 et D16 fournies dans `data/` viennent de dépôts publics GitHub reprenant ces mêmes jeux.

Projet académique : ce site n'est pas un dispositif médical.
