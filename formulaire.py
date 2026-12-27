"""Libellés, unités et choix de chaque champ du site."""
O_N = {"Non": 0, "Oui": 1}
ON_TXT = {"Non": "no", "Oui": "yes"}
G03 = {"0 – absent": 0, "1 – léger": 1, "2 – modéré": 2, "3 – marqué": 3}
def num(l, mn, mx, pas=1.0, aide=None): return dict(type="num", label=l, min=mn, max=mx, pas=pas, aide=aide)
def cho(l, opts, aide=None): return dict(type="choix", label=l, opts=opts, aide=aide)

# risque : fonction qui donne la colonne de predict_proba correspondant à la maladie.
# D2 : dans ce fichier Kaggle, target = 1 signifie « pas de maladie » (165 cas, contre 164 sains dans la base UCI).
MALADIES = {
 "Cœur": dict(cle="D2", titre="Maladie coronarienne", col_malade=0, source="Heart Attack Possibility (Kaggle, base Cleveland)",
  groupes={"Patient": {
    "age": num("Âge (ans)", 18, 100), "sex": cho("Sexe", {"Femme": 0, "Homme": 1}),
    "cp": cho("Douleur thoracique", {"Asymptomatique": 0, "Angine atypique": 1, "Douleur non angineuse": 2, "Angine typique": 3}),
    "trestbps": num("Tension au repos (mm Hg)", 80, 220), "chol": num("Cholestérol (mg/dl)", 100, 600),
    "fbs": cho("Glycémie à jeun > 120 mg/dl", O_N)},
   "Examens cardiaques": {
    "restecg": cho("ECG au repos", {"Normal": 1, "Anomalie ST-T": 2, "Hypertrophie ventriculaire": 0}),
    "thalach": num("Fréquence cardiaque max", 60, 220), "exang": cho("Angine à l’effort", O_N),
    "oldpeak": num("Sous-décalage ST (oldpeak)", 0.0, 7.0, 0.1),
    "slope": cho("Pente du segment ST", {"Descendante": 0, "Plate": 1, "Ascendante": 2}),
    "ca": cho("Vaisseaux colorés (fluoroscopie)", {"0": 0, "1": 1, "2": 2, "3": 3}),
    "thal": cho("Test au thallium", {"Normal": 2, "Défaut fixe": 1, "Défaut réversible": 3})}}),
 "Foie": dict(cle="D6", titre="Maladie du foie", col_malade=1, source="Indian Liver Patient Dataset (UCI)",
  groupes={"Patient": {
    "age": num("Âge (ans)", 4, 90), "gender": cho("Sexe", {"Femme": "female", "Homme": "male"})},
   "Bilan sanguin": {
    "tb": num("Bilirubine totale (mg/dl)", 0.1, 75.0, 0.1), "db": num("Bilirubine directe (mg/dl)", 0.1, 20.0, 0.1),
    "alkphos": num("Phosphatases alcalines (UI/l)", 50, 2200), "sgpt": num("ALAT / SGPT (UI/l)", 5, 2000),
    "sgot": num("ASAT / SGOT (UI/l)", 5, 5000), "tp": num("Protéines totales (g/dl)", 2.0, 10.0, 0.1),
    "alb": num("Albumine (g/dl)", 0.5, 6.0, 0.1), "ag_ratio": num("Rapport albumine/globuline", 0.1, 3.0, 0.1)}}),
 "Diabète": dict(cle="D9", titre="Diabète", col_malade=1, source="Diabetes, type Pima (Kaggle)",
  groupes={"Patiente": {
    "age": num("Âge (ans)", 18, 90), "pregnancies": num("Nombre de grossesses", 0, 17),
    "bmi": num("IMC (kg/m²)", 15.0, 70.0, 0.1), "diabetespedigreefunction": num("Score d’antécédents familiaux", 0.05, 2.5, 0.01)},
   "Mesures": {
    "glucose": num("Glucose à 2 h (mg/dl)", 40, 200), "bloodpressure": num("Tension diastolique (mm Hg)", 20, 125),
    "skinthickness": num("Pli cutané (mm)", 5, 100, 1.0, "Laisser vide si inconnu"),
    "insulin": num("Insuline à 2 h (µU/ml)", 10, 850, 1.0, "Laisser vide si inconnue")}}),
 "Reins": dict(cle="D12", titre="Maladie rénale chronique", col_malade=1, source="Chronic Kidney Disease (UCI / Kaggle)",
  groupes={"Patient": {
    "age": num("Âge (ans)", 2, 95), "bp": num("Tension diastolique (mm Hg)", 40, 180),
    "htn": cho("Hypertension", ON_TXT), "dm": cho("Diabète", ON_TXT), "cad": cho("Maladie coronarienne", ON_TXT),
    "appet": cho("Appétit", {"Bon": "good", "Faible": "poor"}), "pe": cho("Œdème des pieds", ON_TXT), "ane": cho("Anémie", ON_TXT)},
   "Analyse d’urine": {
    "sg": cho("Densité urinaire", {"1,005": 1.005, "1,010": 1.01, "1,015": 1.015, "1,020": 1.02, "1,025": 1.025}),
    "al": cho("Albumine (0 à 5)", {str(i): float(i) for i in range(6)}), "su": cho("Sucre (0 à 5)", {str(i): float(i) for i in range(6)}),
    "rbc": cho("Globules rouges", {"Normaux": "normal", "Anormaux": "abnormal"}), "pc": cho("Cellules de pus", {"Normales": "normal", "Anormales": "abnormal"}),
    "pcc": cho("Amas de pus", {"Absents": "notpresent", "Présents": "present"}), "ba": cho("Bactéries", {"Absentes": "notpresent", "Présentes": "present"})},
   "Bilan sanguin": {
    "bgr": num("Glycémie (mg/dl)", 20, 500), "bu": num("Urée (mg/dl)", 1, 400), "sc": num("Créatinine (mg/dl)", 0.1, 80.0, 0.1),
    "sod": num("Sodium (mEq/l)", 4, 170), "pot": num("Potassium (mEq/l)", 2.0, 50.0, 0.1), "hemo": num("Hémoglobine (g/dl)", 3.0, 18.0, 0.1),
    "pcv": num("Hématocrite (%)", 9, 55), "wc": num("Globules blancs (/mm³)", 2000, 27000, 100.0), "rc": num("Globules rouges (millions/mm³)", 2.0, 8.0, 0.1)}}),
 "Peau": dict(cle="D16", titre="Maladies érythémato-squameuses", col_malade=None, source="Dermatology (UCI)",
  classes=["Psoriasis", "Dermatite séborrhéique", "Lichen plan", "Pityriasis rosé", "Dermatite chronique", "Pityriasis rubra pilaire"],
  groupes={"Examen clinique": {
    "age": num("Âge (ans)", 0, 90), "erythema": cho("Érythème", G03), "scaling": cho("Squames", G03),
    "definite_borders": cho("Bords nets", G03), "itching": cho("Démangeaisons", G03), "koebner_phenomenon": cho("Phénomène de Koebner", G03),
    "polygonal_papules": cho("Papules polygonales", G03), "follicular_papules": cho("Papules folliculaires", G03),
    "oral_mucosal_involvement": cho("Atteinte buccale", G03), "knee_elbow_involvement": cho("Atteinte genoux et coudes", G03),
    "scalp_involvement": cho("Atteinte du cuir chevelu", G03), "family_history": cho("Antécédents familiaux", O_N)},
   "Biopsie (22 critères)": {
    "melanin_incontinence": cho("Incontinence pigmentaire", G03), "eosinophils_in_the_infiltrate": cho("Éosinophiles", {k: v for k, v in G03.items() if v < 3}),
    "pnl_infiltrate": cho("Infiltrat de neutrophiles", G03), "fibrosis_of_the_papillary_dermis": cho("Fibrose du derme papillaire", G03),
    "exocytosis": cho("Exocytose", G03), "acanthosis": cho("Acanthose", G03), "hyperkeratosis": cho("Hyperkératose", G03), "parakeratosis": cho("Parakératose", G03),
    "clubbing_of_the_rete_ridges": cho("Crêtes en massue", G03), "elongation_of_the_rete_ridges": cho("Crêtes allongées", G03),
    "thinning_of_the_suprapapillary_epidermis": cho("Épiderme suprapapillaire aminci", G03), "spongiform_pustule": cho("Pustule spongiforme", G03),
    "munro_microabcess": cho("Micro-abcès de Munro", G03), "focal_hypergranulosis": cho("Hypergranulose focale", G03),
    "disappearance_of_the_granular_layer": cho("Perte de la couche granuleuse", G03),
    "vacuolisation_and_damage_of_the_basal_layer": cho("Vacuolisation de la couche basale", G03), "spongiosis": cho("Spongiose", G03),
    "saw_tooth_appearance_of_retes": cho("Crêtes en dents de scie", G03), "follicular_horn_plug": cho("Bouchon corné folliculaire", G03),
    "perifollicular_parakeratosis": cho("Parakératose périfolliculaire", G03),
    "inflammatory_monoluclear_infiltrate": cho("Infiltrat mononucléé", G03), "band_like_infiltrate": cho("Infiltrat en bande", G03)}}),
}

NOMS = {"D1": "Heart Disease", "D2": "Heart Attack", "D3": "Heart Disease (1025)", "D4": "Heart Failure", "D5": "BUPA", "D6": "ILPD",
        "D7": "COVID & cancer du foie", "D8": "Early Diabetes", "D9": "Diabetes (Pima)", "D10": "Diabetes 2019", "D11": "Rétinopathie",
        "D12": "Kidney Disease", "D13": "Kidney (réduit)", "D14": "Kidney Stone", "D15": "HAM10000", "D16": "Dermatology"}
