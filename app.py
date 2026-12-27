"""PREDIVA, site de démonstration du projet G5. Lancer : streamlit run app.py"""
import base64
from pathlib import Path
import altair as alt, joblib, numpy as np, pandas as pd, shap, streamlit as st
from formulaire import MALADIES
from jeux import brut, creer_variables, decouper

ICI = Path(__file__).parent
MARINE, TURQUOISE = "#052544", "#46B8BD"   # palette de l’affiche PREDIVA
THEME = {"base": "light", "primaryColor": "#106D75", "backgroundColor": "#FFFFFF", "secondaryBackgroundColor": "#EDF3F4",
         "textColor": MARINE, "linkColor": "#106D75"}
if any(st.get_option(f"theme.{k}") != v for k, v in THEME.items()):   # couleurs fixées ici : aucun dossier .streamlit nécessaire
    for k, v in THEME.items(): st._config.set_option(f"theme.{k}", v)
    st.rerun()
st.set_page_config(page_title="PREDIVA", page_icon=str(ICI / "logo.png"), layout="wide")
st.logo(str(ICI / "prediva.png"), size="large")
LOGO = "data:image/png;base64," + base64.b64encode((ICI / "logo.png").read_bytes()).decode()
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400..700&display=swap');
.stApp, [data-testid=stHeader] {background:#fff; color:#052544}
[data-testid=stHeader] {border-bottom:1px solid #D5E0E3}
.block-container {padding-top:6rem; padding-bottom:0; max-width:1120px}
.stApp h1, .stApp h2, .stApp h3, .verdict b, .nom {font-family:'Source Serif 4', Georgia, serif !important; color:#052544 !important; letter-spacing:-.01em}
.stApp h1 {font-weight:600; font-size:2.9rem; line-height:1.12}
.stApp h3 {font-weight:600; font-size:1.55rem}
.stApp p, .stApp label, .stApp li, .stApp td, .stApp th {color:#052544}
[data-testid=stCaptionContainer] {opacity:1} [data-testid=stCaptionContainer] p {color:#4A6274 !important; opacity:1}
[data-testid^=stBaseButton-primary] {background:#106D75; border-color:#106D75}
[data-testid^=stBaseButton-primary] p {color:#fff !important}
.nom {font-size:1.35rem; font-weight:600; line-height:1.2; margin:0}
.ligne {border-top:1px solid #C9D7DB; margin:0}
.verdict {padding:1.4rem 1.6rem; color:#fff; border-radius:4px}
.verdict span {display:block; font-size:1rem; line-height:1.4}
.verdict b {display:block; color:#fff !important; font-size:3rem; line-height:1.15; font-weight:600}
.verdict.long b {font-size:2.1rem}
.jauge {height:6px; background:rgba(255,255,255,.28); margin:.9rem 0 .5rem} .jauge i {display:block; height:6px; background:#fff}
.pied {background:#052544; margin:5rem calc(50% - 50vw) 0; padding:2.2rem calc(50vw - 50%) 2.4rem} .pied p {color:#D6E4EA; margin:0; line-height:1.6}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def modele(cle): return joblib.load(ICI / "modeles" / f"{cle}.joblib")
@st.cache_data
def patients(cle):
    """Patients du jeu de test, jamais vus à l'entraînement."""
    X, _ = brut(cle); d = decouper(cle)
    T = X.loc[d["Xte"].index].reset_index(drop=True)
    return T, d["yte"], X.loc[d["Xtr"].index].reset_index(drop=True)

def proba(cle, X):
    m = modele(cle); Z = creer_variables(cle, X)
    return m.predict_proba(Z[list(m.named_steps["pre"].feature_names_in_)])

def champs(info): return {k: v for g in info["groupes"].values() for k, v in g.items()}

@st.cache_data
def exemple(cle, veut):
    """Patient de test de la classe voulue : bien prédit, dossier complet, probabilité proche de 85 %."""
    info = next(i for i in MALADIES.values() if i["cle"] == cle); T, y, _ = patients(cle)
    p = proba(cle, T); meilleur = None
    for i in np.where((y == veut) & (p.argmax(axis=1) == veut))[0]:
        val = {}
        for k, c in champs(info).items():
            v = T.iloc[i][k]
            if pd.isna(v): v = None
            elif c["type"] == "num": v = float(v) if c["min"] <= v <= c["max"] else None   # 0 impossible = inconnu
            else: v = next((l for l, x in c["opts"].items() if x == v), None)
            val[f"{cle}_{k}"] = v
        note = (sum(v is None for v in val.values()), abs(p[i, veut] - .85))
        if meilleur is None or note < meilleur[0]: meilleur = (note, val)
    return meilleur[1]

def choix_exemples(info):
    """Deux exemples par organe. Pour la peau, le dataset ne contient aucun patient sain : on propose deux maladies."""
    m = info["col_malade"]
    return {"Exemple : psoriasis": 0, "Exemple : lichen plan": 2} if m is None else {"Exemple malade": m, "Exemple non malade": 1 - m}

def remplir(info, veut):
    cle = info["cle"]; val = exemple(cle, veut)
    for k, v in val.items(): st.session_state[k] = v
    st.session_state[f"saisie_{cle}"] = val; st.session_state.pop(f"ligne_{cle}", None)

def effacer(info):
    cle = info["cle"]
    for k in champs(info): st.session_state[f"{cle}_{k}"] = None
    st.session_state[f"saisie_{cle}"] = {}; st.session_state.pop(f"ligne_{cle}", None)

@st.cache_data(show_spinner="Calcul de l’explication…")
def expliquer(cle, ligne, col):
    """SHAP (algorithme par permutation) sur les champs saisis, pour la classe affichée."""
    x = pd.DataFrame([ligne]); T = patients(cle)[2].sample(40, random_state=42)
    cat = {c: sorted(T[c].dropna().unique().tolist() + [v for v in [x[c][0]] if isinstance(v, str) and v not in set(T[c])])
           for c in T if not pd.api.types.is_numeric_dtype(T[c])}
    def code(D):
        D = D.copy()
        for c, vs in cat.items(): D[c] = D[c].map({v: i for i, v in enumerate(vs)})
        return D.astype(float).to_numpy()
    def f(A):
        D = pd.DataFrame(A, columns=T.columns)
        for c, vs in cat.items(): D[c] = D[c].map(dict(enumerate(vs))).astype(object)
        return proba(cle, D)[:, col]
    ex = shap.explainers.Permutation(f, code(T), seed=42)
    return pd.Series(ex(code(x), max_evals=4 * (2 * T.shape[1] + 1), silent=True).values[0], index=T.columns)

DETAILS = {"Cœur": "Douleur, tension, cholestérol, ECG et test d’effort.",
           "Foie": "Un bilan sanguin : bilirubine, ALAT, ASAT, albumine.",
           "Diabète": "Glucose, insuline, IMC, âge et antécédents.",
           "Reins": "Sang, urine et antécédents.",
           "Peau": "Examen de la peau et biopsie, pour distinguer six maladies."}

# Résultats sur les patients de test, dits simplement
FIABILITE = {"D2": "Sur 28 malades testés, PREDIVA en a repéré 19. Il peut donc passer à côté d’une maladie.",
             "D6": "PREDIVA répond souvent « Malade » : lors des tests, il l’a dit à tort pour 25 patients sains sur 33.",
             "D9": "Sur 54 diabétiques testées, PREDIVA en a repéré 34. Il a appris uniquement sur des femmes de 21 ans et plus.",
             "D12": "PREDIVA ne s’est pas trompé sur les 80 patients testés, mais ils viennent tous de la même source.",
             "D16": "PREDIVA ne s’est pas trompé sur les 74 patients testés. Il suppose qu’une de ces six maladies est présente."}

def ouvrir(fam): st.session_state["fam"] = fam

def accueil():
    g, d = st.columns([3, 2], gap="large", vertical_alignment="center")
    with g:
        st.title("Le patient est-il à\u00a0risque\u00a0?")
        st.markdown("Entrez ses résultats d’examens. PREDIVA les compare à des patients déjà diagnostiqués, "
                    "donne un avis et montre les valeurs qui ont pesé dans la réponse.")
    d.html(f'<img src="{LOGO}" alt="Logo PREDIVA" style="display:block; width:230px; margin:0 auto">')
    st.subheader("Choisissez une maladie")
    for fam, info in MALADIES.items():
        st.html('<hr class="ligne">')
        a, b, c = st.columns([2, 5, 1.3], vertical_alignment="center")
        a.html(f'<p class="nom">{fam}</p>'); b.markdown(f"{DETAILS[fam]} {len(champs(info))} valeurs.")
        if c.button("Commencer", key=f"go_{fam}", on_click=ouvrir, args=(fam,), width="stretch"): st.switch_page(P_PRED)

def verdict(sujet, mot, part, detail, fond):
    st.html(f'<div class="verdict{" long" if len(mot) > 10 else ""}" style="background:{fond}"><span>{sujet}</span><b>{mot}</b>'
            f'<div class="jauge"><i style="width:{part*100:.0f}%"></i></div><span>{detail}</span></div>')

def prediction():
    st.title("Prédiction")
    st.session_state["fam"] = st.session_state.get("fam") or "Cœur"
    fam = st.segmented_control("Maladie", list(MALADIES), key="fam", required=True) or "Cœur"
    info = MALADIES[fam]; cle = info["cle"]; col = info["col_malade"]
    st.caption("Choisissez un exemple ou tapez vos valeurs, puis cliquez sur « Prédire ». Un champ inconnu peut rester vide.")
    with st.container(horizontal=True):
        for nom, veut in choix_exemples(info).items(): st.button(nom, key=f"ex_{cle}_{veut}", on_click=remplir, args=(info, veut))
    g, r = st.columns([3, 2], gap="large"); ligne = {}; memo = st.session_state.setdefault(f"saisie_{cle}", exemple(cle, next(iter(choix_exemples(info).values()))))
    with g, st.form(f"form_{cle}", border=False, enter_to_submit=False):
        for nom, ch in info["groupes"].items():
            with st.expander(nom, expanded=not nom.startswith("Biopsie")):
                cs = st.columns(2)
                for i, (k, c) in enumerate(ch.items()):
                    key = f"{cle}_{k}"; st.session_state.setdefault(key, memo.get(key))
                    if c["type"] == "num":
                        ent = c["pas"] == int(c["pas"]); f = "%.0f" if ent else ("%.2f" if c["pas"] < .1 else "%.1f")
                        v = cs[i % 2].number_input(c["label"], float(c["min"]), float(c["max"]), step=float(c["pas"]), format=f, key=key,
                                help=c["aide"], placeholder=f"{f % c['min']} à {f % c['max']}".replace(".", ","))
                    else:
                        v = c["opts"].get(cs[i % 2].selectbox(c["label"], list(c["opts"]), key=key, index=None, placeholder="Choisir"))
                    ligne[k] = np.nan if v is None else v
        with st.container(horizontal=True):
            envoi = st.form_submit_button("Prédire", type="primary")
            st.form_submit_button("Tout effacer", on_click=effacer, args=(info,), type="tertiary")
    if envoi:
        st.session_state[f"ligne_{cle}"] = {k: ligne[k] for k in patients(cle)[0].columns}
        st.session_state[f"saisie_{cle}"] = {f"{cle}_{k}": st.session_state[f"{cle}_{k}"] for k in ligne}
    ligne = st.session_state.get(f"ligne_{cle}")
    with r:
        if ligne is None:
            st.markdown("Le résultat s’affiche ici après avoir cliqué sur **Prédire**."); return
        vides = sum(isinstance(v, float) and np.isnan(v) for v in ligne.values())
        if vides > len(ligne) / 2:
            st.warning("Renseignez au moins la moitié des champs pour obtenir une prédiction."); return
        p = proba(cle, pd.DataFrame([ligne]))[0]
        if col is not None:
            pm = p[col]; mal = pm >= .5
            verdict(info["titre"], "Malade" if mal else "Sain", pm, f"{pm*100:.0f} % de probabilité de maladie", MARINE if mal else "#106D75")
            cible = col; quoi = "la probabilité de maladie"
        else:
            cible = int(p.argmax()); suite = [i for i in np.argsort(-p)[1:3] if p[i] >= .005]
            verdict("Maladie la plus probable", info["classes"][cible], p[cible], f"{p[cible]*100:.0f} % de probabilité", MARINE)
            if suite: st.caption("Ensuite : " + ", ".join(f"{info['classes'][i]} ({p[i]*100:.0f} %)" for i in suite))
            quoi = f"la probabilité de « {info['classes'][cible]} »"
        if vides: st.caption(f"{vides} champ(s) inconnu(s), remplacé(s) par une valeur courante.")
        st.subheader("Ce qui a pesé")
        v = expliquer(cle, ligne, cible); v = v.reindex(v.abs().sort_values(ascending=False).index)[:7]
        lab = {k: c["label"] for k, c in champs(info).items()}
        D = pd.DataFrame({"Variable": [lab[k] for k in v.index], "Effet": v.values * 100, "Sens": np.where(v.values > 0, "Augmente", "Diminue")})
        st.altair_chart(alt.Chart(D).mark_bar(height=16).encode(
            x=alt.X("Effet:Q", title="Effet en points de probabilité"), y=alt.Y("Variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
            color=alt.Color("Sens:N", scale=alt.Scale(domain=["Augmente", "Diminue"], range=[MARINE, TURQUOISE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Variable", alt.Tooltip("Effet:Q", format="+.1f")]).properties(height=290), width="stretch")
        st.caption(f"Chaque barre montre combien la valeur fait monter ou baisser {quoi}.")
        st.markdown(f"**À savoir.** {FIABILITE[cle]}")

P_PRED = st.Page(prediction, title="Prédiction", url_path="prediction")
st.navigation([st.Page(accueil, title="Accueil", default=True), P_PRED], position="top").run()
st.html('<div class="pied"><p>Projet du groupe G5, ESPRIT 2026-2027.</p>'
        '<p>Démonstration étudiante : PREDIVA ne pose pas de diagnostic et ne remplace pas un médecin. Les valeurs saisies ne sont pas enregistrées.</p></div>')
