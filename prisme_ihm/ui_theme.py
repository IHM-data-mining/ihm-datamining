"""Identité visuelle « Prisme » : CSS, icônes SVG et composants HTML.

Uniquement de l'affichage, aucune logique métier.
Principe : les couleurs vives sont réservées aux CLASSES (SPECTRUM), le reste est
sobre (encre, papier, filets). Une seule animation « mise en scène » (le prisme de
l'accueil) ; les autres animations répondent à une action de l'utilisateur.
"""
import html as _html

import streamlit as st

# ------------------------------------------------------------------ Couleurs
INK, PAPER, RULE, MUTED, BRAND = "#0D1B2A", "#EDF1F4", "#C9D3DC", "#5B6B7B", "#1F4FFF"
# Une couleur par classe, réutilisée dans les barres, les graphiques et les probabilités
SPECTRUM = ["#1F4FFF", "#00A896", "#FFB000", "#FF4F6D", "#7A5CFA", "#FF7A00", "#14B8A6", "#94A3B8"]


def class_colors(names):
    """Associe une couleur stable à chaque classe (ordre alphabétique)."""
    return {n: SPECTRUM[i % len(SPECTRUM)] for i, n in enumerate(sorted(map(str, names)))}


def esc(value) -> str:
    return _html.escape(str(value), quote=True)


def fr_int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def fr_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}".replace(".", ",") + " %"


# ------------------------------------------------------------------ Étapes
STEPS = [
    {"name": "Importation", "icon": "upload", "mi": ":material/upload_file:",
     "title": "Importez vos données",
     "sub": "Chargez un fichier CSV, Excel ou ARFF, puis choisissez la colonne à prédire."},
    {"name": "Visualisation", "icon": "chart", "mi": ":material/bar_chart:",
     "title": "Explorez le dataset",
     "sub": "Dimensions, types, valeurs manquantes, statistiques et graphiques pour comprendre vos données."},
    {"name": "Prétraitement", "icon": "sliders", "mi": ":material/tune:",
     "title": "Préparez les données",
     "sub": "Activez les techniques du TP1, appliquez-les et comparez l'avant et l'après."},
    {"name": "Classification", "icon": "tree", "mi": ":material/account_tree:",
     "title": "Entraînez un modèle",
     "sub": "Choisissez l'algorithme, ses hyperparamètres et le ratio Train / Test."},
    {"name": "Évaluation", "icon": "target", "mi": ":material/analytics:",
     "title": "Mesurez la performance",
     "sub": "Métriques, matrice de confusion et lecture de l'arbre de décision."},
    {"name": "Prédiction", "icon": "spark", "mi": ":material/auto_awesome:",
     "title": "Prédisez une nouvelle observation",
     "sub": "Saisissez les valeurs : le modèle renvoie la classe et ses probabilités."},
]
STEP_NAMES = [s["name"] for s in STEPS]

# ------------------------------------------------------------------ Icônes (traits 24×24)
_ICONS = {
    "upload": '<path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "chart": '<path d="M4 20h16"/><path d="M7 20v-7"/><path d="M12 20V5"/><path d="M17 20v-10"/>',
    "sliders": '<path d="M4 7h9"/><path d="M17 7h3"/><circle cx="15" cy="7" r="2"/><path d="M4 17h3"/><path d="M11 17h9"/><circle cx="9" cy="17" r="2"/>',
    "tree": '<circle cx="12" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="19" r="2"/><path d="M12 7v4"/><path d="M12 11 6 17"/><path d="m12 11 6 6"/>',
    "split": '<rect x="9" y="3" width="6" height="5" rx="1.5"/><rect x="3" y="16" width="6" height="5" rx="1.5"/><rect x="15" y="16" width="6" height="5" rx="1.5"/><path d="M12 8v4"/><path d="M6 16v-4h12v4"/>',
    "knn": '<circle cx="12" cy="12" r="2.6"/><circle cx="5" cy="7" r="1.6"/><circle cx="19" cy="8" r="1.6"/><circle cx="17" cy="18" r="1.6"/><circle cx="6" cy="17" r="1.6"/><path d="M10 10.5 6.2 8"/><path d="m14 10.8 3.6-1.8"/><path d="m13.4 14 2.6 2.8"/><path d="m10.2 13.8-2.6 2"/>',
    "bell": '<path d="M3 19c3 0 4-14 9-14s6 14 9 14"/><path d="M3 19h18"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/>',
    "spark": '<path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="m19 16 .7 1.8 1.8.7-1.8.7L19 21l-.7-1.8-1.8-.7 1.8-.7z"/>',
    "rows": '<path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h16"/>',
    "cols": '<path d="M6 4v16"/><path d="M12 4v16"/><path d="M18 4v16"/>',
    "alert": '<path d="M12 3 2.5 20h19z"/><path d="M12 10v4"/><path d="M12 17.5v.01"/>',
    "copy": '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8v.01"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="7" ry="2.5"/><path d="M5 5.5v13c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5v-13"/><path d="M5 12c0 1.4 3.1 2.5 7 2.5s7-1.1 7-2.5"/>',
}


def icon(name: str, size: int = 22) -> str:
    return (f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>')


def logo(size: int = 44) -> str:
    """Prisme : un faisceau blanc entre, trois rayons de classes sortent."""
    return (f'<svg class="pr-logo" width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" aria-hidden="true">'
            f'<path d="M32 8 56 52H8z" fill="#fff" fill-opacity=".08" stroke="#fff" stroke-width="3" stroke-linejoin="round"/>'
            f'<path d="M2 37h19" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/>'
            f'<path d="m44 36 17-9" stroke="{SPECTRUM[2]}" stroke-width="3.5" stroke-linecap="round"/>'
            f'<path d="m45 41 17 1" stroke="{SPECTRUM[3]}" stroke-width="3.5" stroke-linecap="round"/>'
            f'<path d="m44 46 15 9" stroke="{SPECTRUM[1]}" stroke-width="3.5" stroke-linecap="round"/></svg>')


# ------------------------------------------------------------------ Injection HTML
def html(markup: str):
    """Injecte du HTML via Markdown. Mis sur une seule ligne : une ligne vide ou une
    indentation de 4 espaces casserait le rendu (Markdown y verrait du code)."""
    one_line = " ".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(one_line, unsafe_allow_html=True)


def card(name: str):
    """Panneau stylé par le CSS (la clé produit la classe st-key-card_<name>)."""
    return st.container(key=f"card_{name}")


# ------------------------------------------------------------------ CSS
_NAV_CSS = "".join(
    f'.st-key-nav_{i}_todo button::before,.st-key-nav_{i}_now button::before{{content:"{i}"}}'
    f'.st-key-nav_{i}_done button::before{{content:"\\2713"}}'
    for i in range(1, len(STEPS) + 1))

_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600;700&display=swap');
:root{--ink:#0D1B2A;--paper:#EDF1F4;--panel:#fff;--rule:#C9D3DC;--muted:#5B6B7B;--brand:#1F4FFF;--brand-d:#1639C4;
--amber:#FFB000;--teal:#00A896;--coral:#FF4F6D;--bad:#D6324A;
--display:'Bricolage Grotesque','Segoe UI',system-ui,sans-serif;--text:'Instrument Sans','Segoe UI',system-ui,sans-serif;
--ease:cubic-bezier(.2,.8,.2,1)}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes grow{from{transform:scaleX(0)}}
@keyframes ring{from{stroke-dashoffset:251.33}}
@keyframes drawray{from{stroke-dashoffset:var(--len)}}
@keyframes pop{from{opacity:0;transform:scale(.94)}to{opacity:1;transform:none}}
@keyframes dot{from{opacity:0;transform:scale(.4)}to{opacity:1;transform:none}}

/* ---- Base ---- */
html,body,[data-testid="stApp"]{font-family:var(--text);color:var(--ink)}
[data-testid="stApp"]{background-color:var(--paper);background-image:radial-gradient(#C3CED8 1px,transparent 1.2px);background-size:24px 24px}
[data-testid="stHeader"]{background:transparent}
[data-testid="stDecoration"],#MainMenu,footer{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1320px;padding:2rem 2.6rem 4rem}
h1,h2,h3,h4{font-family:var(--display);letter-spacing:-.015em;color:var(--ink)}
[data-testid="stMarkdownContainer"] p{font-size:1.04rem;line-height:1.55}
[data-testid="stWidgetLabel"] p{font-weight:600;font-size:1rem;color:var(--ink)}
.stElementContainer:has(> [data-testid="stMarkdownContainer"] > style){display:none}
[class*="st-key-page_"]{animation:fadeIn .3s ease both}
.ic{flex:0 0 auto}

/* ---- Panneaux : plats, filet net ---- */
[class*="st-key-card_"]{background:var(--panel);border:1.5px solid var(--rule);border-radius:12px;padding:1.5rem 1.6rem}
[class*="st-key-card_algo"]{transition:border-color .15s,box-shadow .15s,transform .15s}
[class*="st-key-card_algo"][class*="_off"]:hover{border-color:var(--ink)}
[class*="st-key-card_algo"][class*="_on"]{border-color:var(--ink);box-shadow:5px 5px 0 var(--brand)}

/* ---- Boutons « autocollant » : bordure nette, ombre dure qui s'enfonce ---- */
button[data-testid="stBaseButton-secondary"],button[data-testid="stBaseButton-secondaryFormSubmit"],
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"],
button[kind="secondary"],button[kind="primary"],button[kind="secondaryFormSubmit"],button[kind="primaryFormSubmit"]{
min-height:3.1rem;padding:.55rem 1.4rem;border-radius:10px;border:2px solid var(--ink);font-weight:700;font-size:1.02rem;
box-shadow:4px 4px 0 var(--ink);transition:transform .14s var(--ease),box-shadow .14s var(--ease),background-color .15s}
button[data-testid="stBaseButton-secondary"],button[data-testid="stBaseButton-secondaryFormSubmit"],button[kind="secondary"],button[kind="secondaryFormSubmit"]{background:#fff;color:var(--ink)}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"],button[kind="primary"],button[kind="primaryFormSubmit"]{background:var(--brand);color:#fff}
button[data-testid="stBaseButton-secondary"] p,button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-secondaryFormSubmit"] p,button[data-testid="stBaseButton-primaryFormSubmit"] p{color:inherit;font-weight:700;margin:0}
button[data-testid="stBaseButton-secondary"]:hover,button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[kind="secondary"]:hover,button[kind="primary"]:hover{transform:translate(-2px,-2px);box-shadow:6px 6px 0 var(--ink);border-color:var(--ink)}
button[data-testid="stBaseButton-secondary"]:hover,button[data-testid="stBaseButton-secondaryFormSubmit"]:hover{background:#FFF6D9;color:var(--ink)}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--brand-d);color:#fff}
button[data-testid="stBaseButton-secondary"]:active,button[data-testid="stBaseButton-secondaryFormSubmit"]:active,
button[data-testid="stBaseButton-primary"]:active,button[data-testid="stBaseButton-primaryFormSubmit"]:active,
button[kind="secondary"]:active,button[kind="primary"]:active{transform:translate(4px,4px);box-shadow:0 0 0 var(--ink)}
button:focus-visible{outline:3px solid var(--amber)!important;outline-offset:2px}
button:disabled{opacity:.4;box-shadow:none!important;transform:none!important;cursor:not-allowed}
.st-key-pager_next{display:flex;justify-content:flex-end}
[class*="st-key-demo_"],[class*="st-key-demo_"] [data-testid="stButton"],[class*="st-key-demo_"] button,
[class*="st-key-card_algo"] [data-testid="stButton"],[class*="st-key-card_algo"] button{width:100%}

/* ---- Contrôles ---- */
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],textarea{border-radius:10px!important;min-height:3rem}
[data-baseweb="select"]>div,[data-baseweb="input"]{border:1.5px solid var(--rule)!important;background:#fff!important}
[data-baseweb="select"]>div:focus-within,[data-baseweb="input"]:focus-within{border-color:var(--brand)!important;box-shadow:0 0 0 3px rgba(31,79,255,.18)}
input,[data-baseweb="select"] div{font-size:1.02rem}
button[data-testid^="stBaseButton-segmented_control"]{font-size:.98rem;font-weight:600;padding:.5rem 1rem;border-radius:8px;min-height:2.6rem}
button[data-testid="stBaseButton-segmented_controlActive"]{background:var(--ink)!important;color:#fff!important}
button[data-testid="stBaseButton-segmented_controlActive"] p{color:#fff!important}
button[data-baseweb="tab"]{font-size:1.02rem;font-weight:600;padding:.8rem 1.2rem;color:var(--muted)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--ink)}
[data-baseweb="tab-highlight"]{background:var(--brand)!important;height:3px!important}
[data-baseweb="tab-border"]{background:var(--rule)!important}
[data-testid="stExpander"] details{border:1.5px solid var(--rule);border-radius:10px;background:#fff}
[data-testid="stExpander"] summary{font-weight:600;font-size:1rem}
[data-testid="stAlert"]{border-radius:10px;font-size:1.02rem}
[data-testid="stDataFrame"]{border:1.5px solid var(--rule);border-radius:10px;overflow:hidden}
[data-testid="stForm"]{border:0;padding:0;background:transparent}
[data-testid="stMetric"]{background:#fff;border:1.5px solid var(--rule);border-radius:10px;padding:1rem 1.2rem}
[data-testid="stMetricValue"]{font-family:var(--display);font-weight:800}

/* ---- Zone de dépôt ---- */
[data-testid="stFileUploaderDropzone"]{min-height:200px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1rem;text-align:center;
border:2px dashed var(--ink);border-radius:12px;background:#fff;transition:background-color .15s,border-color .15s}
[data-testid="stFileUploaderDropzone"]:hover{background:#F2F6FF;border-color:var(--brand)}
[data-testid="stFileUploaderDropzoneInstructions"]{display:flex;flex-direction:column;align-items:center;gap:.3rem}
[data-testid="stFileUploaderDropzoneInstructions"] *{font-size:0!important;line-height:0}
[data-testid="stFileUploaderDropzoneInstructions"]::before{content:"Déposez votre fichier ici";font-family:var(--display);font-weight:700;font-size:1.35rem;color:var(--ink);line-height:1.3}
[data-testid="stFileUploaderDropzoneInstructions"]::after{content:"CSV, Excel (une feuille) ou ARFF · 200 Mo maximum";font-size:.95rem;color:var(--muted);line-height:1.4}
[data-testid="stFileUploaderDropzone"] button{font-size:0}
[data-testid="stFileUploaderDropzone"] button *{font-size:0!important}
[data-testid="stFileUploaderDropzone"] button::after{content:"Parcourir mes fichiers";font-size:1rem;font-weight:700}

/* ---- Barre latérale ---- */
section[data-testid="stSidebar"]{background:var(--ink);border-right:0}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:330px;max-width:330px}
[data-testid="stSidebarUserContent"]{padding:1.4rem 1.1rem 2rem}
[data-testid="stSidebarCollapseButton"] *{color:#9FB0C0!important}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#C9D6E2}
section[data-testid="stSidebar"] [class*="st-key-nav_"],section[data-testid="stSidebar"] [class*="st-key-nav_"] .stButton,
section[data-testid="stSidebar"] [class*="st-key-nav_"] [data-testid="stButton"]{width:100%!important}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button{width:100%;display:flex;justify-content:flex-start;align-items:center;gap:.9rem;
min-height:3.6rem;padding:.6rem .9rem;border-radius:10px;border:2px solid transparent!important;background:transparent!important;color:#B7C5D3!important;box-shadow:none!important;
font-size:1.08rem;font-weight:600;transform:none;text-align:left;transition:background-color .15s,color .15s}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button p{color:inherit!important;font-size:1.08rem;font-weight:600;text-align:left}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button>div{justify-content:flex-start;width:100%}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button::before{flex:0 0 2.1rem;width:2.1rem;height:2.1rem;border-radius:50%;display:grid;place-items:center;
border:2px solid #4A6076;font-family:var(--display);font-weight:800;font-size:1rem;color:#B7C5D3;background:transparent}
section[data-testid="stSidebar"] [class*="st-key-nav_"] [data-testid="stIconMaterial"]{order:3;margin-left:auto;font-size:1.5rem;opacity:.65}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover{background:rgba(255,255,255,.07)!important;color:#fff!important}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:active{transform:none}
section[data-testid="stSidebar"] [class*="st-key-nav_"][class*="_done"] button::before{background:var(--teal);border-color:var(--teal);color:var(--ink)}
section[data-testid="stSidebar"] [class*="st-key-nav_"][class*="_now"] button{background:#fff!important;color:var(--ink)!important;border-color:#fff!important;box-shadow:5px 5px 0 var(--amber)!important}
section[data-testid="stSidebar"] [class*="st-key-nav_"][class*="_now"] button::before{background:var(--ink);border-color:var(--ink);color:#fff}
section[data-testid="stSidebar"] [class*="st-key-nav_"][class*="_now"] [data-testid="stIconMaterial"]{opacity:1;color:var(--brand)}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:focus-visible{outline-color:var(--amber)!important}
section[data-testid="stSidebar"] .st-key-reset_btn,section[data-testid="stSidebar"] .st-key-reset_btn [data-testid="stButton"],section[data-testid="stSidebar"] .st-key-reset_btn button{width:100%}
section[data-testid="stSidebar"] .st-key-reset_btn button{background:transparent!important;color:#FF9AAB!important;border:2px dashed #7C4A56!important;box-shadow:none!important;min-height:2.8rem;font-size:1rem}
section[data-testid="stSidebar"] .st-key-reset_btn button p{color:#FF9AAB!important}
section[data-testid="stSidebar"] .st-key-reset_btn button:hover{background:rgba(255,79,109,.12)!important;transform:none;border-color:var(--coral)!important}
__NAV__

/* ---- Composants HTML ---- */
.pr-side-brand{display:flex;align-items:center;gap:.85rem;margin:.2rem 0 1.5rem}
.pr-side-brand b{font-family:var(--display);font-size:1.6rem;font-weight:800;color:#fff;letter-spacing:-.02em;line-height:1}
.pr-side-brand small{display:block;color:#8DA0B3;font-size:.85rem;margin-top:.3rem}
.pr-side-title{color:#8DA0B3;font-size:.92rem;font-weight:600;margin:1.6rem 0 .6rem}
.pr-side-sum{border:1.5px solid #2A3E52;border-radius:10px;padding:1rem 1.1rem;color:#DCE6EE;font-size:.98rem;line-height:1.5}
.pr-side-sum .file{font-family:var(--display);font-weight:700;color:#fff;font-size:1.05rem;word-break:break-all}
.pr-side-sum .dim{color:#8DA0B3;font-size:.9rem;margin-bottom:.7rem}
.pr-side-sum ul{list-style:none;margin:0;padding:0;display:grid;gap:.4rem}
.pr-side-sum li{display:flex;align-items:center;gap:.6rem}
.pr-side-sum li i{width:.7rem;height:.7rem;border-radius:50%;border:2px solid #4A6076;flex:0 0 auto}
.pr-side-sum li.ok i{background:var(--teal);border-color:var(--teal)}
.pr-side-empty{color:#8DA0B3;font-size:.98rem;line-height:1.5;border:1.5px dashed #2A3E52;border-radius:10px;padding:1rem 1.1rem}

.pr-hero{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:2rem;align-items:center;background:var(--ink);color:#fff;border-radius:14px;padding:2.4rem 2.8rem;overflow:hidden;margin-bottom:1.6rem}
.pr-hero .brand{display:flex;align-items:center;gap:.8rem;margin-bottom:1.4rem}
.pr-hero .brand b{font-family:var(--display);font-weight:800;font-size:1.5rem;letter-spacing:-.02em}
.pr-hero h1{font-family:var(--display);font-weight:800;font-size:2.7rem;line-height:1.04;letter-spacing:-.03em;margin:0 0 1rem;color:#fff;padding:0}
.pr-hero p{color:#B7C5D3;font-size:1.12rem;line-height:1.55;max-width:46ch;margin:0 0 1.4rem}
.pr-hero .fmt{display:flex;gap:.5rem;flex-wrap:wrap}
.pr-hero .fmt span{border:1.5px solid #3C5269;border-radius:99px;padding:.3rem .85rem;font-size:.95rem;font-weight:600;color:#DCE6EE}
.pr-hero svg.art{width:100%;height:auto;display:block}
.pr-hero .ray{stroke-dasharray:var(--len);animation:drawray 1.1s var(--d,0s) var(--ease) both}
.pr-hero .pt{animation:dot .4s var(--d,0s) both;transform-box:fill-box;transform-origin:center}
.pr-hero .endpt{animation:pop .4s var(--d,1.2s) both;transform-box:fill-box;transform-origin:center}
@media (max-width:980px){.pr-hero{grid-template-columns:1fr;padding:1.8rem}.pr-hero h1{font-size:2.1rem}}

.pr-head{display:flex;align-items:center;justify-content:space-between;gap:2rem;margin:.2rem 0 1.6rem;flex-wrap:wrap}
.pr-head-l{display:flex;align-items:center;gap:1.3rem;min-width:0}
.pr-num{font-family:var(--display);font-weight:800;font-size:4.2rem;line-height:.9;color:transparent;-webkit-text-stroke:2px var(--ink)}
.pr-head h1{font-family:var(--display);font-weight:800;font-size:2.3rem;line-height:1.1;letter-spacing:-.025em;margin:0;padding:0}
.pr-head p{margin:.35rem 0 0;color:var(--muted);font-size:1.08rem;max-width:62ch}
.pr-progress{min-width:250px}
.pr-progress div{display:flex;gap:5px}
.pr-progress i{flex:1;height:9px;border-radius:99px;background:#CBD5DF}
.pr-progress i.done{background:var(--teal)}
.pr-progress i.now{background:var(--ink)}
.pr-progress span{display:block;margin-top:.45rem;font-size:.95rem;color:var(--muted);font-weight:600;text-align:right}

.pr-sec{display:flex;align-items:center;gap:.9rem;margin-bottom:1.1rem}
.pr-sec>span{width:2.6rem;height:2.6rem;border-radius:10px;background:var(--ink);color:#fff;display:grid;place-items:center;flex:0 0 auto}
.pr-sec b{font-family:var(--display);font-size:1.28rem;font-weight:700;letter-spacing:-.01em;display:block;line-height:1.2}
.pr-sec small{color:var(--muted);font-size:.98rem;display:block;margin-top:.1rem}
.pr-hint{display:flex;gap:.7rem;align-items:flex-start;color:var(--muted);font-size:1rem;line-height:1.5;padding:.9rem 1rem;border:1.5px dashed var(--rule);border-radius:10px}
.pr-fmts{display:flex;gap:.5rem;flex-wrap:wrap;margin:.9rem 0 .4rem}
.pr-fmts span{display:inline-flex;align-items:center;gap:.4rem;border:1.5px solid var(--rule);border-radius:99px;padding:.3rem .8rem;font-size:.92rem;font-weight:600;color:var(--ink);background:#F7F9FB}
.pr-note{border-left:5px solid var(--teal);background:#F1FBF9;border-radius:0 10px 10px 0;padding:.9rem 1.1rem;font-size:1.02rem;line-height:1.5}
.pr-note.warn{border-left-color:var(--amber);background:#FFF8E5}
.pr-note b{font-family:var(--display)}

.pr-strip{display:grid;grid-template-columns:repeat(4,1fr);background:#fff;border:1.5px solid var(--rule);border-radius:12px;margin-bottom:1.1rem;overflow:hidden}
.pr-strip>div{padding:1.15rem 1.3rem;border-left:1.5px solid var(--rule);display:flex;flex-direction:column;gap:.35rem}
.pr-strip>div:first-child{border-left:0}
.pr-strip .lab{display:flex;align-items:center;gap:.5rem;color:var(--muted);font-size:.98rem;font-weight:600}
.pr-strip b{font-family:var(--display);font-weight:800;font-size:2.3rem;line-height:1;letter-spacing:-.03em}
.pr-strip .warn b{color:#B86E00}
@media (max-width:760px){.pr-strip{grid-template-columns:repeat(2,1fr)}}

.pr-empty{background:rgba(255,255,255,.65);border:2px dashed var(--rule);border-radius:12px;padding:2.2rem 2.4rem;min-height:780px;display:flex;flex-direction:column;justify-content:center}
.pr-empty svg{width:100%;max-width:340px;height:auto;margin-bottom:1.2rem}
.pr-empty h3{font-family:var(--display);font-size:1.7rem;font-weight:800;letter-spacing:-.02em;margin:0 0 .4rem;padding:0}
.pr-empty p{color:var(--muted);font-size:1.08rem;max-width:48ch;margin:0 0 1.4rem}
.pr-empty ol{margin:0;padding:0;list-style:none;display:grid;grid-template-columns:1fr 1fr;gap:.8rem 1.4rem;max-width:560px}
.pr-empty li{display:flex;gap:.75rem;align-items:center;font-weight:600;font-size:1.02rem}
.pr-empty li em{font-style:normal;font-family:var(--display);width:1.9rem;height:1.9rem;border-radius:50%;border:2px solid var(--ink);display:grid;place-items:center;font-weight:800;font-size:.9rem;flex:0 0 auto}

.pr-classbar{display:flex;height:16px;border-radius:99px;overflow:hidden;background:#E5EAF0;gap:2px}
.pr-classbar i{display:block;height:100%;transform-origin:left;animation:grow .7s var(--ease) both}
.pr-legend{display:flex;flex-wrap:wrap;gap:.35rem 1.1rem;margin-top:.7rem;font-size:.95rem}
.pr-legend span{display:inline-flex;align-items:center;gap:.4rem}
.pr-legend i{width:.8rem;height:.8rem;border-radius:3px;display:inline-block}
.pr-legend em{font-style:normal;color:var(--muted)}

.pr-algo .top{display:flex;align-items:center;justify-content:space-between;margin-bottom:.8rem}
.pr-algo .ico{width:2.8rem;height:2.8rem;border-radius:10px;background:var(--ink);color:#fff;display:grid;place-items:center}
.pr-algo .tag{font-size:.88rem;font-weight:600;color:var(--muted);border:1.5px solid var(--rule);border-radius:99px;padding:.15rem .65rem}
.pr-algo b{font-family:var(--display);font-size:1.25rem;font-weight:700;display:block;margin-bottom:.3rem}
.pr-algo p{color:var(--muted);font-size:.98rem;line-height:1.45;margin:0 0 .6rem;min-height:3.9rem}

.pr-split{display:flex;height:3.2rem;border-radius:10px;overflow:hidden;border:2px solid var(--ink);font-weight:700;font-size:.98rem;margin:.4rem 0 .5rem}
.pr-split div{display:flex;align-items:center;justify-content:center;transition:flex-basis .25s var(--ease);white-space:nowrap}
.pr-split .tr{background:var(--ink);color:#fff}
.pr-split .te{background:var(--amber);color:var(--ink)}
.pr-splitcap{color:var(--muted);font-size:.96rem}

.pr-log{list-style:none;margin:0;padding:0;display:grid;gap:.5rem}
.pr-log li{display:flex;gap:.7rem;align-items:flex-start;font-size:1.02rem}
.pr-log li span{width:1.5rem;height:1.5rem;border-radius:50%;background:var(--teal);color:var(--ink);display:grid;place-items:center;flex:0 0 auto;margin-top:.1rem}

.pr-rings{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.2rem}
.pr-ring{background:#fff;border:1.5px solid var(--rule);border-radius:12px;padding:1.2rem 1.3rem;display:flex;align-items:center;gap:1.1rem}
.pr-ring svg{width:92px;height:92px;flex:0 0 auto}
.pr-ring circle.tr{stroke:#E5EAF0}
.pr-ring circle.pg{stroke:var(--brand);stroke-linecap:round;stroke-dasharray:251.33;animation:ring 1s var(--ease) both}
.pr-ring b{font-family:var(--display);font-weight:800;font-size:1.9rem;letter-spacing:-.03em;line-height:1;display:block}
.pr-ring span{color:var(--muted);font-weight:600;font-size:1rem}
@media (max-width:1100px){.pr-rings{grid-template-columns:repeat(2,1fr)}}

.pr-result{background:var(--ink);color:#fff;border-radius:14px;padding:1.8rem 1.9rem;animation:pop .35s var(--ease) both}
.pr-result small{color:#9FB0C0;font-size:1rem;font-weight:600}
.pr-result .cls{font-family:var(--display);font-weight:800;font-size:3rem;line-height:1.05;letter-spacing:-.03em;margin:.3rem 0 1.4rem;word-break:break-word}
.pr-prob{display:grid;grid-template-columns:minmax(90px,150px) 1fr 4.2rem;gap:.8rem;align-items:center;margin:.55rem 0;font-size:1rem}
.pr-prob .bar{height:12px;border-radius:99px;background:#243649;overflow:hidden}
.pr-prob .bar i{display:block;height:100%;border-radius:99px;transform-origin:left;animation:grow .8s var(--ease) both}
.pr-prob b{text-align:right;font-variant-numeric:tabular-nums}
.pr-wait{border:2px dashed var(--rule);border-radius:14px;padding:2.2rem 1.9rem;color:var(--muted);font-size:1.08rem;line-height:1.5;min-height:300px;display:flex;flex-direction:column;justify-content:center;gap:.6rem}
.pr-wait b{font-family:var(--display);font-size:1.5rem;color:var(--ink)}

@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""


def inject_css():
    st.markdown(f"<style>{_CSS.replace('__NAV__', _NAV_CSS)}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ Composants
def hero():
    """Page d'accueil : le prisme sépare un faisceau de données en classes (seule animation mise en scène)."""
    rays = [(SPECTRUM[0], 84, "A", 0.55), (SPECTRUM[2], 138, "B", 0.7),
            (SPECTRUM[3], 192, "C", 0.85), (SPECTRUM[1], 246, "D", 1.0)]
    ray_svg = "".join(
        f'<path class="ray" style="--len:230;--d:{d}s" d="M302 168 L470 {y}" stroke="{c}" stroke-width="5" stroke-linecap="round"/>'
        f'<g class="endpt" style="--d:{d + 0.9}s"><circle cx="486" cy="{y}" r="15" fill="{c}"/>'
        f'<text x="486" y="{y + 5}" text-anchor="middle" font-size="15" font-weight="800" fill="#0D1B2A" font-family="sans-serif">{t}</text></g>'
        for c, y, t, d in rays)
    pts = [(14, 96), (40, 150), (22, 196), (66, 118), (78, 182), (104, 142), (120, 168), (58, 226), (96, 108), (132, 130), (150, 158), (110, 204)]
    pt_svg = "".join(f'<circle class="pt" style="--d:{0.04 * i:.2f}s" cx="{x}" cy="{y}" r="5" fill="#DCE6EE" fill-opacity="{0.45 + 0.04 * (i % 6):.2f}"/>'
                     for i, (x, y) in enumerate(pts))
    art = (f'<svg class="art" viewBox="0 0 520 300" fill="none" role="img" aria-label="Un faisceau de données traverse un prisme et se sépare en quatre classes">'
           f'{pt_svg}<path d="M160 152 L208 152" stroke="#fff" stroke-width="6" stroke-linecap="round"/>'
           f'<path d="M262 44 L174 244 H350 Z" fill="#fff" fill-opacity=".07" stroke="#fff" stroke-width="3.5" stroke-linejoin="round"/>'
           f'<path d="M208 152 L302 168" stroke="#fff" stroke-opacity=".55" stroke-width="4"/>{ray_svg}</svg>')
    html(f'''<div class="pr-hero"><div>
      <div class="brand">{logo(42)}<b>Prisme</b></div>
      <h1>Chargez un fichier, obtenez un modèle qui prédit.</h1>
      <p>Importez, nettoyez, entraînez et testez quatre algorithmes de classification, sans écrire une ligne de code.</p>
      <div class="fmt"><span>CSV</span><span>Excel .xlsx / .xls</span><span>ARFF</span></div></div>{art}</div>''')


def page_header(idx: int):
    step = STEPS[idx]
    segs = "".join(f'<i class="{"done" if k < idx else "now" if k == idx else ""}"></i>' for k in range(len(STEPS)))
    html(f'''<div class="pr-head"><div class="pr-head-l"><div class="pr-num">{idx + 1}</div>
      <div><h1>{esc(step["title"])}</h1><p>{esc(step["sub"])}</p></div></div>
      <div class="pr-progress"><div>{segs}</div><span>Étape {idx + 1} sur {len(STEPS)}</span></div></div>''')


def section_title(icon_name: str, title: str, sub: str = ""):
    small = f"<small>{esc(sub)}</small>" if sub else ""
    html(f'<div class="pr-sec"><span>{icon(icon_name, 22)}</span><div><b>{esc(title)}</b>{small}</div></div>')


def hint(text: str, icon_name: str = "info"):
    html(f'<div class="pr-hint">{icon(icon_name, 20)}<span>{esc(text)}</span></div>')


def note(text_html: str, warn: bool = False):
    """text_html : HTML déjà sûr (utiliser esc() sur les valeurs dynamiques)."""
    html(f'<div class="pr-note{" warn" if warn else ""}">{text_html}</div>')


def format_chips():
    items = "".join(f"<span>{icon('file', 16)}{e}</span>" for e in (".csv", ".xlsx", ".xls", ".arff"))
    html(f'<div class="pr-fmts">{items}</div>')


def kpi_strip(items):
    """items : liste de (icône, libellé, valeur, alerte?)."""
    cells = "".join(
        f'<div class="{"warn" if warn else ""}"><span class="lab">{icon(ic, 18)}{esc(label)}</span><b>{esc(value)}</b></div>'
        for ic, label, value, warn in items)
    html(f'<div class="pr-strip">{cells}</div>')


def empty_state():
    """Accueil de la zone de droite avant tout chargement : un nuage de points vide."""
    dots = [(70, 150, 0), (95, 120, 0), (84, 165, 0), (60, 130, 0), (190, 90, 2), (215, 70, 2), (200, 105, 2),
            (175, 75, 2), (150, 170, 1), (175, 150, 1), (130, 150, 1), (160, 185, 1)]
    pts = "".join(f'<circle cx="{x}" cy="{y}" r="7" fill="{SPECTRUM[[0, 1, 3][k]]}" fill-opacity=".85"/>' for x, y, k in dots)
    svg = (f'<svg viewBox="0 0 280 220" fill="none" aria-hidden="true"><path d="M30 20v170h230" stroke="#0D1B2A" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
           f'<path d="M30 190 260 30" stroke="#0D1B2A" stroke-width="2" stroke-dasharray="6 7" opacity=".5"/>{pts}</svg>')
    steps = ["Importez un fichier", "Explorez les données", "Appliquez le prétraitement", "Entraînez et évaluez"]
    li = "".join(f"<li><em>{i + 1}</em>{s}</li>" for i, s in enumerate(steps))
    html(f'''<div class="pr-empty">{svg}<h3>Aucun fichier pour l'instant</h3>
      <p>Déposez un fichier dans la zone de gauche, ou chargez un jeu de démonstration : les indicateurs et l'aperçu des données s'afficheront ici.</p>
      <ol>{li}</ol></div>''')


def class_bar(series):
    """Répartition des classes (couleurs identiques dans tous les écrans)."""
    counts = series.astype(str).value_counts()
    colors = class_colors(counts.index)
    total = int(counts.sum())
    shown = counts.head(8)
    segs = "".join(f'<i style="flex:{n};background:{colors[c]}" title="{esc(c)}"></i>' for c, n in shown.items())
    legend = "".join(f'<span><i style="background:{colors[c]}"></i>{esc(c)} <em>{fr_pct(n / total, 0)}</em></span>' for c, n in shown.items())
    if len(counts) > len(shown):
        legend += f'<span><em>+ {len(counts) - len(shown)} autres classes</em></span>'
    html(f'<div class="pr-classbar">{segs}</div><div class="pr-legend">{legend}</div>')


def algo_card(icon_name: str, name: str, tag: str, desc: str):
    html(f'<div class="pr-algo"><div class="top"><span class="ico">{icon(icon_name, 24)}</span><span class="tag">{esc(tag)}</span></div><b>{esc(name)}</b><p>{esc(desc)}</p></div>')


def split_bar(train_pct: int, n_rows: int):
    n_train = round(n_rows * train_pct / 100)
    html(f'''<div class="pr-split"><div class="tr" style="flex:{train_pct}">Train {train_pct} %</div><div class="te" style="flex:{100 - train_pct}">Test {100 - train_pct} %</div></div>
      <div class="pr-splitcap">Environ {fr_int(n_train)} observations pour apprendre et {fr_int(n_rows - n_train)} pour tester.</div>''')


def log_list(lines):
    items = "".join(f"<li><span>{icon('check', 14)}</span>{esc(t)}</li>" for t in lines)
    html(f'<div><ul class="pr-log">{items}</ul></div>')


def metric_rings(items):
    """items : (libellé, valeur entre 0 et 1)."""
    cards = ""
    for label, v in items:
        v = max(0.0, min(1.0, float(v)))
        cards += (f'<div class="pr-ring"><svg viewBox="0 0 100 100" aria-hidden="true"><circle class="tr" cx="50" cy="50" r="40" fill="none" stroke-width="11"/>'
                  f'<circle class="pg" cx="50" cy="50" r="40" fill="none" stroke-width="11" transform="rotate(-90 50 50)" style="stroke-dashoffset:{251.33 * (1 - v):.2f}"/></svg>'
                  f'<div><b>{fr_pct(v)}</b><span>{esc(label)}</span></div></div>')
    html(f'<div class="pr-rings">{cards}</div>')


def prediction_result(label, probas, target_col):
    rows = ""
    if probas:
        colors = class_colors(probas.keys())
        for name, p in sorted(probas.items(), key=lambda kv: -kv[1])[:8]:
            rows += (f'<div class="pr-prob"><span>{esc(name)}</span><div class="bar"><i style="width:{p * 100:.1f}%;background:{colors[str(name)]}"></i></div><b>{fr_pct(p)}</b></div>')
        rows = f'<small>Probabilités estimées</small>{rows}'
    html(f'<div class="pr-result"><small>Classe prédite pour « {esc(target_col)} »</small><div class="cls">{esc(label)}</div>{rows}</div>')


def prediction_wait():
    html('<div class="pr-wait"><b>Le résultat apparaîtra ici</b><span>Renseignez les valeurs du formulaire, puis cliquez sur « Prédire ».</span></div>')


# ------------------------------------------------------------------ Barre latérale
def sidebar_brand():
    html(f'<div class="pr-side-brand">{logo(46)}<div><b>Prisme</b><small>Prétraitement et classification</small></div></div>')


def sidebar_title(text: str):
    html(f'<div class="pr-side-title">{esc(text)}</div>')


def sidebar_nav(current: str, done_flags, on_select):
    """6 grandes cartes : badge numéroté (✓ si terminé), icône, état actif contrasté."""
    for i, step in enumerate(STEPS):
        state = "now" if step["name"] == current else ("done" if done_flags[i] else "todo")
        st.button(step["name"], key=f"nav_{i + 1}_{state}", type="primary" if state == "now" else "secondary",
                  icon=step["mi"], on_click=on_select, args=(step["name"],))


def sidebar_summary(info: dict):
    if not info.get("loaded"):
        html('<div class="pr-side-empty">Aucun fichier chargé. Commencez par l\'étape Importation.</div>')
        return
    rows = "".join(f'<li class="{"ok" if ok else ""}"><i></i>{esc(label)}</li>' for label, ok in info["status"])
    html(f'''<div class="pr-side-sum"><div class="file">{esc(info["file"])}</div>
      <div class="dim">{fr_int(info["rows"])} lignes · {fr_int(info["cols"])} colonnes</div><ul>{rows}</ul></div>''')
