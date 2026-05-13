import streamlit as st
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import io
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="ResumeIQ – ATS Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:      #07080f;
    --s1:      #0f1019;
    --s2:      #161724;
    --s3:      #1d1e2e;
    --accent:  #6c63ff;
    --green:   #34d399;
    --red:     #f87171;
    --pink:    #f472b6;
    --yellow:  #fbbf24;
    --blue:    #60a5fa;
    --text:    #eeeef5;
    --text2:   #b8b8cc;
    --muted:   #6b6b8a;
    --border:  rgba(255,255,255,0.07);
    --r:       16px;
    --r-lg:    22px;
}

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
        radial-gradient(ellipse 75% 55% at 0% 0%,   rgba(108,99,255,.13) 0%, transparent 58%),
        radial-gradient(ellipse 60% 45% at 100% 100%,rgba(255,101,132,.09) 0%, transparent 58%),
        radial-gradient(ellipse 45% 35% at 55% 50%,  rgba(67,233,123,.04)  0%, transparent 65%);
}

.block-container {
    position: relative; z-index: 1;
    padding: 0 2.5rem 4rem !important;
    max-width: 1200px !important;
}

/* ── Hide chrome ── */
#MainMenu, footer, header { visibility: hidden; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--s1); }
::-webkit-scrollbar-thumb { background: var(--s3); border-radius: 3px; }

/* ══════════════════════════════════════════
   HERO — FIX: subtitle was left-aligned,
   gap between badge/title/sub was too large
═══════════════════════════════════════════ */
.hero {
    text-align: center !important;
    padding: 3rem 1rem 1.5rem;
    display: flex;
    flex-direction: column;
    align-items: center;
}
.hero-badge {
    display: inline-block;
    background: rgba(108,99,255,.15);
    border: 1px solid rgba(108,99,255,.35);
    color: #b3aeff;
    font-size: .69rem; font-weight: 700;
    letter-spacing: .18em; text-transform: uppercase;
    padding: .3rem 1rem; border-radius: 100px;
    margin-bottom: .9rem;
}
.hero-title {
    font-family: 'Syne', sans-serif !important;
    font-size: clamp(2.8rem, 6vw, 4.2rem);
    font-weight: 800; line-height: 1.05;
    margin: 0 0 .55rem;
    background: linear-gradient(135deg, #a78bfa 0%, #f472b6 55%, #34d399 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    color: #a78bfa; /* fallback */
    display: block;
    text-align: center !important;
}
.hero-sub {
    /* FIX: was left-aligned; max-width + auto margin was not enough */
    color: var(--text2) !important;
    font-size: 1rem; line-height: 1.65;
    max-width: 500px;
    text-align: center !important;
    margin: 0 auto .2rem;
}

/* ── Steps ── */
.steps-row {
    display: flex; gap: 1.8rem;
    justify-content: center; flex-wrap: wrap;
    margin: 1.5rem auto 1.8rem;
    max-width: 700px;
}
.step-item {
    display: flex; flex-direction: column;
    align-items: center; gap: .4rem;
    max-width: 115px; text-align: center;
}
.step-num {
    width: 36px; height: 36px; border-radius: 50%;
    background: linear-gradient(135deg,#6c63ff,#f472b6);
    display: flex; align-items: center; justify-content: center;
    font-family: 'Syne',sans-serif; font-size: .82rem;
    font-weight: 700; color: #fff; flex-shrink: 0;
    box-shadow: 0 4px 16px rgba(108,99,255,.38);
}
.step-txt { font-size: .76rem; color: var(--text2); line-height: 1.4; }

.fancy-divider {
    height: 1px; border: none;
    background: linear-gradient(90deg,transparent,rgba(108,99,255,.45),transparent);
    margin: .3rem 0 2rem;
}

/* ── Section labels ── */
.card-title {
    font-family: 'Syne', sans-serif !important;
    font-size: .69rem; font-weight: 700;
    letter-spacing: .17em; text-transform: uppercase;
    color: var(--text2) !important;
    margin-bottom: .6rem; display: block;
}

/* ══════════════════════════════════════════
   METRIC BOXES — FIX: 4th box was wrapping
   to a new row. Use full inline-style grid
   instead of st.columns for metric row.
═══════════════════════════════════════════ */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: .9rem;
    margin-bottom: 1.5rem;
}
.metric-box {
    background: var(--s2);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 1.1rem .9rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.9rem; font-weight: 800;
    line-height: 1; display: block;
    margin-bottom: .28rem;
}
.metric-label {
    font-size: .7rem; color: var(--text2) !important;
    text-transform: uppercase; letter-spacing: .1em; display: block;
}

/* ══════════════════════════════════════════
   SCORE CONTAINER — FIX: ring was small,
   lots of dead space; container was not
   using full left-column width properly
═══════════════════════════════════════════ */
.score-container {
    display: flex; flex-direction: column;
    align-items: center; gap: .65rem;
    padding: 1.8rem 1.2rem;
    background: linear-gradient(160deg,rgba(108,99,255,.09),rgba(255,101,132,.06));
    border: 1px solid var(--border);
    border-radius: var(--r-lg);
    width: 100%; overflow: hidden;
}
.score-ring {
    width: 176px; height: 176px;
    border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
}
.ring-inner {
    width: 134px; height: 134px; border-radius: 50%;
    background: var(--bg);
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    box-shadow: inset 0 2px 12px rgba(0,0,0,.55);
}
.score-label {
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: .08em;
}
.score-desc {
    color: var(--text2); font-size: .82rem;
    text-align: center; max-width: 205px; line-height: 1.5;
}

/* ── Progress bars ── */
.prog-block { margin-bottom: .8rem; }
.prog-header {
    display: flex; justify-content: space-between;
    align-items: center; margin-bottom: .32rem;
    font-size: .79rem; color: var(--text2);
}
.prog-pct { font-weight: 700; font-size: .79rem; }
.prog-track {
    height: 5px; background: var(--s3);
    border-radius: 100px; overflow: hidden;
}
.prog-fill { height: 100%; border-radius: 100px; }

/* ══════════════════════════════════════════
   RADAR — FIX: was only half-width because
   matplotlib figure was not using container
   width. We set figure width wider + ensure
   use_container_width=True in st.pyplot.
   Also fix: right side was empty black void.
═══════════════════════════════════════════ */
.radar-wrap {
    width: 100%;
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: .5rem;
    overflow: hidden;
}

/* ── Keyword pills ── */
.pill-container {
    display: flex; flex-wrap: wrap;
    gap: .38rem; margin-top: .35rem; min-height: 2rem;
}
.pill {
    padding: .26rem .78rem; border-radius: 100px;
    font-size: .76rem; font-weight: 600;
    display: inline-flex; align-items: center;
    white-space: nowrap; line-height: 1.4;
}
.pill-found   { background:rgba(52,211,153,.13); color:#4ade80; border:1px solid rgba(52,211,153,.28); }
.pill-missing { background:rgba(248,113,113,.13); color:#fb7185; border:1px solid rgba(248,113,113,.28); }

/* ── Suggestion cards ── */
.suggestion {
    display: flex; gap: .65rem; align-items: flex-start;
    background: var(--s2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 0 var(--r) var(--r) 0;
    padding: .8rem 1rem; margin: .42rem 0;
    font-size: .86rem; line-height: 1.55;
    color: var(--text) !important;
}
.sug-icon { font-size: 1rem; flex-shrink: 0; margin-top: .05rem; }

/* ══════════════════════════════════════════
   STREAMLIT WIDGET OVERRIDES
═══════════════════════════════════════════ */

/* Tabs — kill red underline */
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"]   { display:none !important; background:transparent !important; }
.stTabs [role="tab"]::after           { display:none !important; }
.stTabs [data-baseweb="tab-list"] {
    background: var(--s2) !important;
    border-radius: 10px !important; padding: 4px !important;
    gap: 4px !important; border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important; border-radius: 7px !important;
    color: var(--muted) !important; font-weight: 600 !important;
    font-size: .82rem !important; padding: .38rem 1rem !important;
    border-bottom: none !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #fff !important; border-bottom: none !important;
}

/* ══════════════════════════════════════════
   FILE UPLOADER — FIX: "Browse files" button
   was white. Target every possible selector.
═══════════════════════════════════════════ */
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] > div,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: var(--s2) !important;
    border: 2px dashed rgba(108,99,255,.3) !important;
    border-radius: var(--r) !important;
    color: var(--text2) !important;
}
/* Kill the white Browse files button */
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button {
    background: var(--s3) !important;
    color: var(--text2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploader"] button:hover {
    background: var(--accent) !important;
    color: #fff !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p { color: var(--text2) !important; }
/* FIX: uploaded file name row was low-contrast — force bright text on all children */
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFile"] *,
[data-testid="stFileUploaderDeleteBtn"],
[data-testid="stFileUploader"] li,
[data-testid="stFileUploader"] li span,
[data-testid="stFileUploader"] li small { color: var(--text) !important; }
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    background: rgba(108,99,255,.06) !important;
}

/* Textarea */
[data-testid="stTextArea"] textarea {
    background: var(--s2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    color: var(--text) !important;
    font-family: 'DM Sans',sans-serif !important;
    font-size: .9rem !important; line-height: 1.6 !important;
    caret-color: var(--accent) !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(108,99,255,.15) !important;
    outline: none !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: var(--muted) !important; }

/* Analyze button */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg,#6c63ff 0%,#a855f7 55%,#f472b6 100%) !important;
    color: #fff !important; border: none !important;
    border-radius: var(--r) !important;
    font-family: 'Syne',sans-serif !important;
    font-weight: 700 !important; font-size: 1.05rem !important;
    padding: .85rem 2rem !important; letter-spacing: .05em !important;
    box-shadow: 0 4px 28px rgba(108,99,255,.38) !important;
    transition: all .22s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 38px rgba(108,99,255,.55) !important;
}

/* ══════════════════════════════════════════
   EXPANDER — FIX: was showing white bg
═══════════════════════════════════════════ */
[data-testid="stExpander"] {
    background: var(--s1) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
}
[data-testid="stExpander"] > div {
    background: var(--s1) !important;
}
[data-testid="stExpander"] summary {
    background: var(--s1) !important;
    color: var(--text2) !important;
}
[data-testid="stExpander"] summary:hover {
    background: var(--s2) !important;
}
/* The content area inside expander */
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background: var(--s1) !important;
}

/* st.metric */
[data-testid="stMetric"] {
    background: var(--s2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] { color: var(--accent) !important; }
[data-testid="stMetricLabel"] { color: var(--text2) !important; }

[data-testid="stAlert"] { border-radius: 10px !important; }
div[data-testid="stMarkdownContainer"] p { color: var(--text2) !important; line-height: 1.6; }
label,[data-testid="stWidgetLabel"] { color: var(--text2) !important; font-size: .83rem !important; }
.stProgress > div > div { background: linear-gradient(90deg,#6c63ff,#43e97b) !important; }
[data-testid="stHorizontalBlock"] { align-items: start !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────── Helpers ─────────────────────────────────────────────
# FIX: expanded stop words to eliminate noise like "05", "years", "world", "real"
STOP_WORDS = {
    "i","me","my","we","our","you","your","he","she","they","it","is","are","was",
    "were","be","been","being","have","has","had","do","does","did","will","would",
    "could","should","may","might","shall","can","need","dare","ought","used","the",
    "a","an","and","but","or","nor","for","yet","so","at","by","in","of","on","to",
    "up","as","into","through","during","before","after","above","below","between",
    "with","without","about","against","this","that","these","those","not","no",
    "more","most","other","some","such","than","too","very","just","both","each",
    "few","many","much","own","same","then","there","when","where","who","which",
    "while","how","all","any","because","if","though","although","since","until",
    "unless","however","therefore","thus","also","well","etc","eg","ie",
    # noise words commonly found in JDs that aren't skills
    "work","working","works","real","world","strong","good","great","years","year",
    "experience","role","roles","team","teams","company","join","looking","ideal",
    "candidate","motivated","willingness","learn","ability","able","day","days",
    "new","help","make","take","need","want","like","know","get","use","see",
    "come","give","go","keep","let","put","seem","think","try","turn","start",
    "environment","opportunity","bonus","nice","have","prefer","plus","including",
    "following","responsible","responsibilities","requirement","requirements",
    "application","applications","apply","position","job","candidate","hire","hiring",
    "05","01","02","03","04","06","07","08","09","10","least","minimum","preferred",
    "required","must","high","level","based","related","within","across","multiple",
    "various","different","including","developing","building","creating","writing",
    "understanding","knowledge","skills","skill","tools","tool","technologies",
    "technology","software","systems","system","solutions","solution","services",
    "service","products","product","business","businesses","data","information",
    "code","coding","develop","development","implement","implementation",
}

TECH_SKILLS = {
    "python","java","sql","javascript","typescript","react","node","django","flask",
    "fastapi","streamlit","html","css","git","github","docker","kubernetes","aws",
    "azure","gcp","linux","bash","rest","api","restful","pandas","numpy",
    "matplotlib","scikit-learn","sklearn","tensorflow","pytorch","keras","spark",
    "hadoop","tableau","powerbi","mongodb","postgresql","mysql","sqlite","redis",
    "machine learning","deep learning","nlp","data analysis","data science",
    "computer vision","mlops","devops","ci/cd","agile","scrum","oop",
    "data structures","algorithms","microservices","graphql","selenium",
    "kotlin","swift","rust","golang","scala","matlab","power bi","junit","pytest",
    "natural language processing","full stack","backend","frontend","cloud",
    "object oriented","version control","unit testing","flask","fastapi",
    "spring","angular","vue","jquery","redis","elasticsearch","kafka","airflow",
    "dbt","looker","bigquery","snowflake","terraform","ansible","jenkins","ci cd",
}

def extract_text_from_pdf(file) -> str:
    reader = PyPDF2.PdfReader(io.BytesIO(file.read()))
    return " ".join(page.extract_text() or "" for page in reader.pages)

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^\w\s+#.]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_keywords(text: str) -> list:
    words = clean_text(text).split()
    singles = [w for w in words if w not in STOP_WORDS and len(w) > 2 and not w.isdigit()]
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)
               if words[i] not in STOP_WORDS and words[i+1] not in STOP_WORDS
               and not words[i].isdigit() and not words[i+1].isdigit()]
    return singles + bigrams

def get_ats_score(resume_text: str, jd_text: str) -> float:
    vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english', max_features=5000)
    try:
        tfidf = vectorizer.fit_transform([clean_text(resume_text), clean_text(jd_text)])
        score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return round(float(score) * 100, 1)
    except:
        return 0.0

def find_keywords(resume_text: str, jd_text: str):
    jd_words     = set(extract_keywords(jd_text))
    resume_words = set(extract_keywords(resume_text))
    jd_tech      = {w for w in jd_words    if any(s in w for s in TECH_SKILLS)}
    resume_tech  = {w for w in resume_words if any(s in w for s in TECH_SKILLS)}
    found        = sorted(jd_tech & resume_tech)[:20]
    missing_tech = jd_tech - resume_tech
    # FIX: filter noise from "extra missing" — only include words ≥4 chars and not in stop words
    jd_clean_words = [
        w for w in clean_text(jd_text).split()
        if w not in STOP_WORDS and len(w) >= 4 and not w.isdigit()
        and any(s in w for s in TECH_SKILLS)  # only tech-related extras
    ]
    freq = Counter(jd_clean_words)
    extra_missing = {w for w, _ in freq.most_common(15)} - set(clean_text(resume_text).split())
    missing = sorted(missing_tech | extra_missing)[:18]
    return found, missing

def generate_suggestions(score: float, found: list, missing: list, resume_text: str) -> list:
    tips = []
    if score < 40:
        tips.append(("🔴", "Low alignment — heavily tailor your resume to this specific job description before applying."))
    elif score < 60:
        tips.append(("🟡", "Moderate match — adding missing keywords and rephrasing bullet points will significantly improve your score."))
    else:
        tips.append(("🟢", "Strong match! Fine-tune a few missing keywords to maximize your chances."))
    if missing:
        top5 = ", ".join(f"<b>{k}</b>" for k in missing[:5])
        tips.append(("📌", f"Add these missing keywords naturally in your experience: {top5}."))
    if not any(c.isdigit() for c in resume_text[:800]):
        tips.append(("📊", "Quantify achievements — e.g., 'Improved performance by 30%' or 'Processed 10K records/day'."))
    if len(resume_text.split()) < 300:
        tips.append(("📝", "Resume seems short. Aim for 400–600 words with detailed, impactful bullet points."))
    if "github" not in resume_text.lower():
        tips.append(("🔗", "Add your GitHub profile URL — recruiters actively look for it in developer roles."))
    if not any(w in resume_text.lower() for w in ["led","built","designed","developed","implemented","created","automated"]):
        tips.append(("💪", "Start bullet points with strong action verbs: Led, Built, Designed, Automated, Optimized."))
    tips.append(("🎯", "Mirror the exact phrasing from the job description — ATS matches exact terms, not synonyms."))
    tips.append(("📋", "Keep resume ATS-friendly: single column, no tables or graphics, standard headings."))
    return tips

def score_color(score: float):
    if score >= 70: return "#34d399", "Excellent"
    if score >= 50: return "#fbbf24", "Good"
    if score >= 30: return "#f97316", "Fair"
    return "#f87171", "Weak"

def make_radar(categories, values, color):
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    vp = values + [values[0]]
    ap = angles + angles[:1]
    fig = plt.figure(figsize=(5, 4.2))
    fig.patch.set_facecolor('#0f1019')
    # FIX: use add_axes to manually centre the polar subplot in the figure
    ax = fig.add_axes([0.12, 0.08, 0.76, 0.84], polar=True)
    ax.set_facecolor('#0f1019')
    ax.plot(ap, vp, color=color, linewidth=2.8, zorder=3)
    ax.fill(ap, vp, color=color, alpha=0.2, zorder=2)
    for a, v in zip(angles, values):
        ax.plot(a, v, 'o', color=color, markersize=7, zorder=4)
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, color='#9898b8', size=9, fontfamily='sans-serif')
    ax.set_yticklabels([])
    ax.set_ylim(0, 100)
    for r in [25, 50, 75, 100]:
        ax.plot(ap, [r]*len(ap), color='#1d1e2e', linewidth=0.8, zorder=1)
    ax.grid(color='#1d1e2e', linewidth=0.5)
    ax.spines['polar'].set_color('#1d1e2e')
    return fig


# ─────────────────────────── HERO ────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🎯 AI-Powered Resume Analyzer</div>
    <span class="hero-title">ResumeIQ</span>
    <p class="hero-sub">Beat the ATS. Know exactly which keywords you're missing and how to fix your resume — before recruiters see it.</p>
</div>

<div class="steps-row">
    <div class="step-item"><div class="step-num">1</div><div class="step-txt">Upload or paste your resume</div></div>
    <div class="step-item"><div class="step-num">2</div><div class="step-txt">Paste the job description</div></div>
    <div class="step-item"><div class="step-num">3</div><div class="step-txt">Get your ATS score instantly</div></div>
    <div class="step-item"><div class="step-num">4</div><div class="step-txt">Fix gaps &amp; apply with confidence</div></div>
</div>

<hr class="fancy-divider">
""", unsafe_allow_html=True)


# ─────────────────────────── INPUTS ──────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")
resume_text = ""

with col1:
    st.markdown('<span class="card-title">📄 Your Resume</span>', unsafe_allow_html=True)
    upload_tab, paste_tab = st.tabs(["📎 Upload PDF", "✏️ Paste Text"])
    with upload_tab:
        uploaded = st.file_uploader("pdf", type=["pdf"], label_visibility="collapsed")
        if uploaded:
            resume_text = extract_text_from_pdf(uploaded)
            st.success(f"✅ Extracted **{len(resume_text.split())}** words from your PDF")
    with paste_tab:
        pasted = st.text_area("resume_paste", height=230,
                              placeholder="Paste your full resume text here...",
                              label_visibility="collapsed")
        if pasted.strip():
            resume_text = pasted

with col2:
    st.markdown('<span class="card-title">📋 Job Description</span>', unsafe_allow_html=True)
    jd_text = st.text_area("jd", height=290,
                            placeholder="Paste the full job description you're applying for...",
                            label_visibility="collapsed")

st.markdown("<br>", unsafe_allow_html=True)
_, bc, _ = st.columns([1, 1.5, 1])
with bc:
    analyze = st.button("🎯  Analyze My Resume Now")


# ─────────────────────────── RESULTS ─────────────────────────────────────────
if analyze:
    if not resume_text.strip():
        st.error("⚠️ Please upload or paste your resume first.")
    elif not jd_text.strip():
        st.error("⚠️ Please paste the job description.")
    else:
        with st.spinner("Analyzing your resume…"):
            score            = get_ats_score(resume_text, jd_text)
            found, missing   = find_keywords(resume_text, jd_text)
            tips             = generate_suggestions(score, found, missing, resume_text)
            color, label     = score_color(score)
            resume_words     = len(resume_text.split())
            jd_words         = len(jd_text.split())
            kw_pct           = round(len(found) / max(len(found)+len(missing), 1) * 100)

        st.markdown('<hr class="fancy-divider" style="margin:1.5rem 0 1.8rem">', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-family:Syne,sans-serif;font-size:1.35rem;font-weight:700;'
            'text-align:center;color:#eeeef5;margin-bottom:1.4rem;">✦ Analysis Results ✦</p>',
            unsafe_allow_html=True
        )

        # ── 4 stat boxes — FIX: use raw HTML grid, not st.columns ────────────
        # st.columns was causing 4th box to wrap onto a new row at certain widths
        st.markdown(f"""
        <div class="metrics-grid">
            <div class="metric-box">
                <span class="metric-value" style="color:{color}">{score}%</span>
                <span class="metric-label">ATS Score</span>
            </div>
            <div class="metric-box">
                <span class="metric-value" style="color:#7c6fff">{kw_pct}%</span>
                <span class="metric-label">Keyword Match</span>
            </div>
            <div class="metric-box">
                <span class="metric-value" style="color:#34d399">{len(found)}</span>
                <span class="metric-label">Skills Found</span>
            </div>
            <div class="metric-box">
                <span class="metric-value" style="color:#f87171">{len(missing)}</span>
                <span class="metric-label">Skills Missing</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        left, right = st.columns([1, 1.55], gap="large")

        with left:
            # Score ring
            deg = score * 3.6
            score_desc = "Your resume is well-optimized for this role." if score >= 70 \
                         else "Tailor your resume using the tips on the right."
            st.markdown(f"""
            <div class="score-container">
                <span class="card-title">Overall ATS Match</span>
                <div class="score-ring" style="
                    background: conic-gradient({color} {deg}deg, #1d1e2e {deg}deg);
                    box-shadow: 0 0 50px {color}20;">
                    <div class="ring-inner">
                        <span style="font-family:Syne,sans-serif;font-size:2.3rem;
                            font-weight:800;color:{color};line-height:1;">{score}%</span>
                    </div>
                </div>
                <span class="score-label" style="color:{color}">{label} Match</span>
                <span class="score-desc">{score_desc}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Score breakdown
            st.markdown('<span class="card-title">Score Breakdown</span>', unsafe_allow_html=True)
            dims = [
                ("ATS Similarity",   score,                      "#7c6fff"),
                ("Keyword Coverage", kw_pct,                     "#f472b6"),
                ("Skills Matched",   min(len(found)*6, 100),     "#34d399"),
                ("Resume Length",    min(resume_words/6, 100),   "#fbbf24"),
                ("JD Coverage",      max(100-len(missing)*5, 0), "#60a5fa"),
            ]
            for lbl, val, clr in dims:
                v = round(val)
                st.markdown(f"""
                <div class="prog-block">
                    <div class="prog-header">
                        <span>{lbl}</span>
                        <span class="prog-pct" style="color:{clr}">{v}%</span>
                    </div>
                    <div class="prog-track">
                        <div class="prog-fill" style="width:{v}%;background:{clr}"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Radar — embed as base64 so we fully control centering via HTML
            import io as _io, base64 as _b64
            radar_vals = [
                min(score, 100),
                kw_pct,
                min(len(found)*6, 100),
                min(resume_words/6, 100),
                max(100-len(missing)*5, 0),
            ]
            fig = make_radar(["ATS","Keywords","Skills","Length","Coverage"], radar_vals, color)
            buf = _io.BytesIO()
            fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                        facecolor='#0f1019', edgecolor='none')
            plt.close()
            buf.seek(0)
            img_b64 = _b64.b64encode(buf.read()).decode()
            st.markdown(
                f'<div style="width:100%;display:flex;justify-content:center;'
                f'background:#0f1019;border:1px solid rgba(255,255,255,0.07);'
                f'border-radius:16px;padding:0.5rem;box-sizing:border-box;">'
                f'<img src="data:image/png;base64,{img_b64}" '
                f'style="width:100%;max-width:100%;height:auto;display:block;">'
                f'</div>',
                unsafe_allow_html=True
            )

        with right:
            # Found keywords
            st.markdown('<span class="card-title">✅ Matching Keywords in Your Resume</span>',
                        unsafe_allow_html=True)
            if found:
                pills = "".join(f'<span class="pill pill-found">{k}</span>' for k in found)
                st.markdown(f'<div class="pill-container">{pills}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<p style="color:#b8b8cc;font-size:.88rem;">No matching keywords found.</p>',
                            unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Missing keywords
            st.markdown('<span class="card-title">❌ Missing Keywords — Add These</span>',
                        unsafe_allow_html=True)
            if missing:
                pills = "".join(f'<span class="pill pill-missing">{k}</span>' for k in missing)
                st.markdown(f'<div class="pill-container">{pills}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<p style="color:#34d399;font-size:.88rem;">🎉 No critical keywords missing!</p>',
                            unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Tips
            st.markdown('<span class="card-title">💡 How to Improve Your Resume</span>',
                        unsafe_allow_html=True)
            for icon, tip in tips:
                st.markdown(
                    f'<div class="suggestion">'
                    f'<span class="sug-icon">{icon}</span>'
                    f'<span style="color:#eeeef5">{tip}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        # ── Expander ──────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("📊 Detailed Word Frequency Analysis"):
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Resume Words",    resume_words)
            with c2: st.metric("JD Words",        jd_words)
            with c3: st.metric("Resume / JD Ratio", f"{round(resume_words/max(jd_words,1),2)}x")

            st.markdown("<br>", unsafe_allow_html=True)

            # FIX: colour-coded bar chart; wider figure; better text contrast
            jd_clean = [w for w in clean_text(jd_text).split()
                        if w not in STOP_WORDS and len(w) > 3 and not w.isdigit()]
            freq = Counter(jd_clean).most_common(14)
            if freq:
                wf, counts = zip(*freq)
                bar_colors = ['#7c6fff' if w in clean_text(resume_text) else '#f87171' for w in wf]
                fig2, ax2 = plt.subplots(figsize=(10, 4))
                fig2.patch.set_facecolor('#0f1019')
                ax2.set_facecolor('#0f1019')
                ax2.barh(list(reversed(wf)), list(reversed(counts)),
                         color=list(reversed(bar_colors)), height=0.58, edgecolor='none')
                ax2.tick_params(colors='#9898b8', labelsize=9)
                ax2.set_title(
                    "Top Keywords in Job Description   "
                    "(purple = in your resume  ·  red = missing)",
                    color='#eeeef5', fontsize=10, pad=12, loc='left'
                )
                for sp in ax2.spines.values(): sp.set_color('#1d1e2e')
                plt.tight_layout()
                st.pyplot(fig2, use_container_width=True)
                plt.close()

        # ── Footer ────────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<p style="text-align:center;color:#3a3a58;font-size:.77rem;line-height:1.9;">'
            'ResumeIQ uses <b style="color:#5a5a7a">TF-IDF vectorization</b> &amp; '
            '<b style="color:#5a5a7a">cosine similarity</b> — the same core technique used by enterprise ATS systems.<br>'
            'Built by <b style="color:#7c6fff">Manoj Kumar Madiga</b> &nbsp;·&nbsp; '
            'Python &nbsp;·&nbsp; Streamlit &nbsp;·&nbsp; Scikit-Learn &nbsp;·&nbsp; Matplotlib'
            '</p>',
            unsafe_allow_html=True
        )