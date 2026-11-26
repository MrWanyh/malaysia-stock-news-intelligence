from __future__ import annotations

import html
import json
import sqlite3
import os
import subprocess
import sys
import time as pytime
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from watchlist_store_v11 import WatchlistStore

try:
    import yfinance as yf
except Exception:
    yf = None


# =============================================================================
# CONFIG
# =============================================================================
st.set_page_config(
    page_title="Malaysia Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
APP_VERSION = "11.4.6 · Ultra-Fast Navigation + Cached Runtime Bundle"

DB_CANDIDATES = [
    ROOT / "data" / "database" / "stock_intelligence.db",
    ROOT / "data" / "database" / "streamlit_dev.db",
    ROOT / "stock_intelligence.db",
]
USER_DB = ROOT / "data" / "database" / "streamlit_user_state.db"

FINAL_MODEL = (
    ROOT
    / "historical_workspaces"
    / "stage06_2025"
    / "model"
    / "stage06_2025_locked_model_v1_1.joblib"
)
FINAL_PREDICTIONS = (
    ROOT
    / "evaluation_2026"
    / "stage06_out_of_time"
    / "stage06_2026_one_shot_predictions_v1.csv"
)

AUDIT_06A = ROOT / "data" / "audit" / "stage06_2025_model_development_audit_v1_1.json"
AUDIT_06B = ROOT / "data" / "audit" / "stage06_2025_model_enhancement_audit_v1.json"
AUDIT_06C = ROOT / "data" / "audit" / "stage06_2025_direction_balanced_audit_v1.json"
AUDIT_06D = ROOT / "data" / "audit" / "stage06_2025_final_06d_audit_v1_1.json"
AUDIT_06T = ROOT / "data" / "audit" / "stage06_2026_one_shot_out_of_time_audit_v1.json"
DAILY_RUNNER = ROOT / "daily_intelligence_refresh_v11_4_4_fast_sentiment.py"
DAILY_STATUS = ROOT / "data" / "audit" / "daily_intelligence_refresh_v11_4_4_fast_sentiment_status.json"
DAILY_STATUS_FALLBACK = ROOT / "data" / "audit" / "daily_intelligence_refresh_v11_4_4_fast_sentiment_status_fallback.json"
DAILY_LOG = ROOT / "data" / "audit" / "daily_intelligence_refresh_v11_4_4_fast_sentiment.log"
WINDOWS_TASK_NAME = "MalaysiaStockIntelligenceDaily_v11_4_4"
REFRESH_LOCK = ROOT / "data" / ".daily_intelligence_refresh_v11_4_4_fast_sentiment.lock"
LEGACY_REFRESH_LOCK = ROOT / "data" / ".daily_intelligence_refresh_v11_4_3_verified_historical_reference_fix.lock"

PAGES = [
    "🏠 Dashboard",
    "📈 Company Intelligence",
    "📰 News Intelligence",
    "⭐ Watchlists",
    "🎯 Prediction Monitor",
    "📊 Model Evaluation",
    "⚙️ System & Pipeline",
]

LABELS = ["UP", "DOWN", "NEUTRAL"]

NUM_FEATURES = [
    "sentiment_score_v2",
    "sentiment_confidence_v2",
    "positive_prob",
    "negative_prob",
    "neutral_prob",
    "rule_positive_strength",
    "rule_negative_strength",
    "rule_score",
    "rule_mixed",
    "transaction_context",
    "manual_review_required_v2",
    "match_score",
    "direct_mention_count",
    "historical_ar_volatility",
    "estimation_observations",
    "title_char_count",
    "title_word_count",
    "context_word_count",
]
CAT_FEATURES = [
    "sentiment_label_v2",
    "decision_source",
    "target_classification",
    "match_tier",
    "article_context",
    "event_alignment",
    "relation_to_primary",
    "article_role",
    "collection_status",
]


# =============================================================================
# BASIC HELPERS
# =============================================================================
def txt(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def esc(x):
    return html.escape(txt(x), quote=True)


def num(x, default=np.nan):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def pct01(x, digits=0):
    v = num(x)
    return "—" if pd.isna(v) else f"{100*v:.{digits}f}%"


def dt_series(s):
    return pd.to_datetime(s, errors="coerce", utc=True)


def col(df, name, default=""):
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def load_json(path: Path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def chip(text, kind="blue"):
    return f'<span class="chip {kind}">{esc(text)}</span>'


def sentiment_kind(label):
    v = txt(label).upper()
    return "positive" if v == "POSITIVE" else "negative" if v == "NEGATIVE" else "neutral"


def signal_kind(label):
    v = txt(label).upper()
    return "positive" if v == "UP" else "negative" if v == "DOWN" else "neutral"


def find_db():
    return next((p for p in DB_CANDIDATES if p.exists()), None)


def filter_dates(df, date_col, start: date, end: date):
    if df.empty or date_col not in df.columns:
        return df.copy()
    s = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    return df[(s >= lo) & (s < hi)].copy()


def search_df(df, q):
    """Literal, case-insensitive search. Every whitespace-separated term must match.

    News Intelligence builds a dedicated _search_text column that includes article
    text plus matched-company metadata. Falling back to object columns keeps this
    helper safe for other DataFrames. regex=False prevents punctuation in ticker
    symbols or user queries from being interpreted as a regular expression.
    """
    query = " ".join(str(q or "").strip().split())
    if not query or df.empty:
        return df

    if "_search_text" in df.columns:
        haystack = df["_search_text"].fillna("").astype(str)
    else:
        object_cols = list(df.select_dtypes(include=["object"]).columns)
        if not object_cols:
            return df.iloc[0:0]
        haystack = (
            df[object_cols]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
        )

    mask = pd.Series(True, index=df.index)
    for term in query.split():
        mask &= haystack.str.contains(term, case=False, na=False, regex=False)
    return df[mask]


# =============================================================================
# THEME
# =============================================================================
def init_state():
    defaults = {
        "theme": "Dark",
        "page": PAGES[0],
        "selected_security": "",
        "story_news_id": "",
        "story_security_id": "",
        "watchlist_name": "",
        "date_start": None,
        "date_end": None,
        "expert_mode": False,
        "news_query": "",
        "news_source": "All",
        "news_sentiment": "All",
        "news_result_page": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def palette():
    dark = st.session_state.get("theme", "Dark") == "Dark"
    return {
        "bg": "#07101F" if dark else "#F4F7FB",
        "panel": "#0E1A2E" if dark else "#FFFFFF",
        "panel2": "#12213A" if dark else "#F7FAFD",
        "border": "#263B57" if dark else "#D7E0EA",
        "text": "#F8FAFC" if dark else "#102033",
        "soft": "#B6C5D9" if dark else "#4B6178",
        "muted": "#8FA4BE" if dark else "#6B7E92",
        "input": "#0A1628" if dark else "#FFFFFF",
        "sidebar": "#081426" if dark else "#EAF1F7",
        "positive": "#2DD4BF",
        "negative": "#FB7185",
        "neutral": "#FBBF24",
        "blue": "#60A5FA",
    }


def theme_css(theme):
    p = palette()
    st.markdown(
        f"""
        <style>
        :root{{--bg:{p['bg']};--panel:{p['panel']};--panel2:{p['panel2']};--border:{p['border']};--text:{p['text']};--soft:{p['soft']};--muted:{p['muted']};--blue:{p['blue']};--green:{p['positive']};--red:{p['negative']};--yellow:{p['neutral']};}}
        .stApp,[data-testid="stAppViewContainer"]{{background:var(--bg)!important;color:var(--text)!important;}}
        .block-container{{max-width:1500px!important;padding-top:1rem!important;padding-bottom:2.5rem!important;}}
        header[data-testid="stHeader"]{{background:transparent!important;}}
        section[data-testid="stSidebar"]{{background:{p['sidebar']}!important;border-right:1px solid var(--border)!important;}}
        section[data-testid="stSidebar"],section[data-testid="stSidebar"] *{{color:var(--text)!important;}}
        h1,h2,h3,h4,h5,h6,p,label,span,small,li,div{{color:var(--text);}}
        a{{color:var(--blue)!important;}}

        .hero{{background:linear-gradient(135deg,rgba(255,255,255,.035),rgba(255,255,255,.018));backdrop-filter:blur(2px);border:1px solid rgba(255,255,255,.07);border-radius:24px;padding:22px 24px;margin-bottom:20px;}}
        .hero-title{{font-size:1.6rem;font-weight:850;letter-spacing:-.03em;color:var(--text)!important;}}
        .hero-sub{{font-size:.93rem;color:var(--soft)!important;margin-top:7px;line-height:1.5;}}
        .card{{background:rgba(255,255,255,.028);backdrop-filter:blur(2px);border:1px solid rgba(255,255,255,.065);border-radius:18px;padding:20px 24px;margin-bottom:20px;}}
        .card-title{{font-size:1.03rem;font-weight:850;color:var(--text)!important;}}
        .card-sub{{font-size:.80rem;color:var(--muted)!important;margin-top:4px;line-height:1.5;}}
        .metric{{background:rgba(255,255,255,.028);border:1px solid rgba(255,255,255,.065);border-radius:18px;padding:15px 16px;min-height:112px;}}
        .metric-label{{font-size:.74rem;color:var(--muted)!important;font-weight:800;text-transform:uppercase;letter-spacing:.05em;}}
        .metric-value{{font-size:1.75rem;color:var(--text)!important;font-weight:600;font-family:'JetBrains Mono','SF Mono',Consolas,monospace;margin-top:8px;line-height:1;}}
        .metric-note{{font-size:.75rem;color:var(--soft)!important;margin-top:8px;}}
        .chip{{display:inline-block;border-radius:999px;padding:5px 9px;margin:2px 5px 2px 0;border:1px solid var(--border);font-size:.72rem;font-weight:800;background:var(--panel2);color:var(--text)!important;}}
        .chip.positive{{color:#2DD4BF!important;border-color:rgba(45,212,191,.55);}}
        .chip.negative{{color:#FB7185!important;border-color:rgba(251,113,133,.55);}}
        .chip.neutral{{color:#FBBF24!important;border-color:rgba(251,191,36,.55);}}
        .chip.blue{{color:#60A5FA!important;border-color:rgba(96,165,250,.55);}}
        .story-source{{font-size:.70rem;font-weight:900;text-transform:uppercase;color:#60A5FA!important;letter-spacing:.04em;}}
        .story-title{{font-size:1rem;font-weight:850;line-height:1.4;margin:7px 0;color:var(--text)!important;}}
        .story-meta{{font-size:.75rem;color:var(--muted)!important;margin-top:8px;}}
        .why{{background:var(--panel2);border-left:3px solid #60A5FA;padding:10px 12px;border-radius:0 9px 9px 0;margin:10px 0;font-size:.80rem;color:var(--soft)!important;line-height:1.5;}}
        .source-link{{display:inline-block;margin-top:8px;text-decoration:none!important;color:#60A5FA!important;border:1px solid var(--border);background:var(--panel2);padding:7px 10px;border-radius:10px;font-size:.76rem;font-weight:800;}}
        .priority-high{{border-left:4px solid #FB7185;}} .priority-medium{{border-left:4px solid #FBBF24;}} .priority-normal{{border-left:4px solid #60A5FA;}}
        .prob-row{{display:flex;align-items:center;gap:10px;margin:8px 0;}}
        .prob-label{{width:74px;font-size:.78rem;color:var(--soft)!important;font-weight:800;}}
        .prob-track{{height:9px;background:rgba(148,163,184,.16);border-radius:999px;flex:1;overflow:hidden;}}
        .prob-fill{{height:100%;border-radius:999px;}}
        .prob-value{{width:52px;text-align:right;font-family:'JetBrains Mono','SF Mono',Consolas,monospace;font-size:.76rem;color:var(--text)!important;}}

        /* Inputs/selectors: prevent black text in dark mode. */
        div[data-testid="stTextInput"] input,div[data-testid="stTextArea"] textarea,div[data-testid="stDateInput"] input,div[data-testid="stTimeInput"] input,div[data-baseweb="select"]>div{{background:{p['input']}!important;color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;border-color:var(--border)!important;}}
        div[data-baseweb="select"] span,div[data-baseweb="select"] input{{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;}}

        /* BaseWeb renders select/multiselect menus in a body-level portal.
           Target the portal itself as well as listbox/option nodes so dark mode
           never falls back to Streamlit's white menu with pale text. */
        body div[data-baseweb="popover"],
        body div[data-baseweb="popover"] > div,
        body div[data-baseweb="menu"],
        body ul[role="listbox"],
        body div[role="listbox"]{{
            background:var(--panel)!important;
            color:var(--text)!important;
            border-color:var(--border)!important;
        }}
        body li[role="option"],
        body div[role="option"],
        body ul[role="listbox"] li,
        body div[role="listbox"] > div{{
            background:var(--panel)!important;
            color:var(--text)!important;
            -webkit-text-fill-color:var(--text)!important;
        }}
        body li[role="option"] *,
        body div[role="option"] *,
        body ul[role="listbox"] li *{{
            color:var(--text)!important;
            -webkit-text-fill-color:var(--text)!important;
        }}
        body li[role="option"]:hover,
        body div[role="option"]:hover,
        body li[role="option"][aria-selected="true"],
        body div[role="option"][aria-selected="true"]{{
            background:var(--panel2)!important;
        }}
        [data-testid="stPopoverBody"]{{background:var(--panel)!important;color:var(--text)!important;border-color:var(--border)!important;}}
        [data-testid="stPopoverBody"] *{{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;}}

        /* Sidebar/normal expanders (including Quick Guide). */
        [data-testid="stExpander"] details{{background:transparent!important;border-color:var(--border)!important;}}
        [data-testid="stExpander"] details > summary{{background:var(--panel2)!important;color:var(--text)!important;border-radius:10px!important;}}
        [data-testid="stExpander"] details > summary *,
        [data-testid="stExpander"] summary svg{{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;fill:var(--text)!important;}}
        [data-testid="stExpander"] details > summary:hover{{background:rgba(96,165,250,.10)!important;}}
        [data-testid="stExpander"] details > div{{background:transparent!important;color:var(--text)!important;}}

        /* Buttons and popover triggers: fixes white-on-white Add to Watchlist. */
        div[data-testid="stButton"] button,[data-testid="stPopover"] button{{background:var(--panel2)!important;color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;border:1px solid var(--border)!important;border-radius:11px!important;font-weight:800!important;}}
        div[data-testid="stButton"] button *,[data-testid="stPopover"] button *{{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;}}
        div[data-testid="stButton"] button:hover,[data-testid="stPopover"] button:hover{{border-color:#60A5FA!important;background:rgba(96,165,250,.10)!important;}}
        button[kind="primary"]{{background:#2563EB!important;color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;border-color:#3B82F6!important;}}
        button[kind="primary"] *{{color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important;}}
        button:disabled,button:disabled *{{color:var(--muted)!important;-webkit-text-fill-color:var(--muted)!important;opacity:.88!important;}}

        /* Date input: keep the complete YYYY/MM/DD visible in narrow sidebar columns. */
        [data-testid="stSidebar"] div[data-testid="stDateInput"] input{{
            font-size:.72rem!important;
            padding-left:.42rem!important;
            padding-right:1.45rem!important;
            letter-spacing:-.015em!important;
        }}

        /* BaseWeb calendar dark-mode repair.
           Fixes: invisible light calendar header/weekday text and white blank cells. */
        body div[data-baseweb="calendar"]{{
            background:var(--panel)!important;
            color:var(--text)!important;
            border:1px solid var(--border)!important;
            border-radius:12px!important;
            overflow:hidden!important;
        }}
        body div[data-baseweb="calendar"] div,
        body div[data-baseweb="calendar"] span{{
            background-color:transparent!important;
            color:var(--text)!important;
            -webkit-text-fill-color:var(--text)!important;
        }}
        body div[data-baseweb="calendar"] [role="columnheader"],
        body div[data-baseweb="calendar"] [role="columnheader"] *{{
            color:var(--muted)!important;
            -webkit-text-fill-color:var(--muted)!important;
        }}
        body div[data-baseweb="calendar"] [role="grid"],
        body div[data-baseweb="calendar"] [role="row"],
        body div[data-baseweb="calendar"] [role="gridcell"],
        body div[data-baseweb="calendar"] [role="gridcell"] > div{{
            background:transparent!important;
        }}
        body div[data-baseweb="calendar"] button{{
            color:var(--text)!important;
            -webkit-text-fill-color:var(--text)!important;
            background:transparent!important;
            border-color:transparent!important;
        }}
        body div[data-baseweb="calendar"] button:hover:not(:disabled){{
            background:rgba(96,165,250,.14)!important;
        }}
        body div[data-baseweb="calendar"] button:disabled,
        body div[data-baseweb="calendar"] [aria-disabled="true"]{{
            background:transparent!important;
            color:var(--muted)!important;
            -webkit-text-fill-color:var(--muted)!important;
            opacity:.30!important;
        }}
        body div[data-baseweb="calendar"] [aria-selected="true"],
        body div[data-baseweb="calendar"] button[aria-selected="true"]{{
            background:#EF4444!important;
            color:#FFFFFF!important;
            -webkit-text-fill-color:#FFFFFF!important;
            border-radius:999px!important;
            opacity:1!important;
        }}
        body div[data-baseweb="calendar"] svg,
        body div[data-baseweb="calendar"] svg *{{
            color:var(--text)!important;
            fill:currentColor!important;
        }}
        div[data-testid="stMetric"]{{background:var(--panel)!important;border:1px solid var(--border)!important;border-radius:15px!important;padding:12px!important;}}
        div[data-testid="stMetricLabel"] p{{color:var(--muted)!important;}} div[data-testid="stMetricValue"]{{color:var(--text)!important;}}
        div[data-testid="stDataFrame"]{{border:1px solid var(--border)!important;border-radius:14px!important;overflow:hidden!important;}}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{{color:var(--muted)!important;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig, height=None):
    p = palette()
    kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text"]),
        legend=dict(font=dict(color=p["text"])),
        hoverlabel=dict(bgcolor=p["panel"], font_color=p["text"]),
    )
    if height:
        kwargs["height"] = height
    fig.update_layout(**kwargs)
    fig.update_xaxes(tickfont=dict(color=p["muted"]), title_font=dict(color=p["soft"]), gridcolor="rgba(148,163,184,.15)", zerolinecolor="rgba(148,163,184,.15)")
    fig.update_yaxes(tickfont=dict(color=p["muted"]), title_font=dict(color=p["soft"]), gridcolor="rgba(148,163,184,.15)", zerolinecolor="rgba(148,163,184,.15)")
    return fig


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="hero-title">{esc(title)}</div><div class="hero-sub">{esc(subtitle)}</div></div>', unsafe_allow_html=True)


def metric(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{esc(label)}</div><div class="metric-value">{esc(value)}</div><div class="metric-note">{esc(note)}</div></div>', unsafe_allow_html=True)


def source_link(url):
    u = txt(url)
    return f'<a class="source-link" href="{esc(u)}" target="_blank">Open original source ↗</a>' if u.startswith("http") else ""


def probability_html(row):
    colors = {"UP": "#2DD4BF", "DOWN": "#FB7185", "NEUTRAL": "#FBBF24"}
    parts = []
    for lab in ["UP", "NEUTRAL", "DOWN"]:
        v = num(row.get(f"prob_{lab}"), 0.0)
        if pd.isna(v):
            v = 0.0
        v = min(max(v, 0.0), 1.0)
        parts.append(
            f'<div class="prob-row"><div class="prob-label">{lab}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{100*v:.1f}%;background:{colors[lab]}"></div></div>'
            f'<div class="prob-value">{100*v:.1f}%</div></div>'
        )
    return "".join(parts)


def security_lookup(sec):
    out = {}
    if sec is None or sec.empty:
        return out
    for _, r in sec.iterrows():
        sid = txt(r.get("security_id"))
        if not sid:
            continue
        company = txt(r.get("company_name")) or txt(r.get("short_name")) or sid
        ticker = txt(r.get("yahoo_ticker")) or txt(r.get("stock_code"))
        sector = txt(r.get("sector"))
        out[sid] = {
            "security_id": sid,
            "company": company,
            "ticker": ticker,
            "sector": sector,
            "label": f"{company} · {ticker}" if ticker else company,
        }
    return out


def prediction_interpretation(prediction, confidence):
    p = txt(prediction).upper()
    c = num(confidence)
    strength = "low-to-moderate" if pd.isna(c) or c < .55 else "moderate" if c < .70 else "stronger"
    if p == "UP":
        return f"The locked model shows {strength} relative evidence for the UP class. Review the company fundamentals, announcement details and price trend before acting."
    if p == "DOWN":
        return f"The locked model shows {strength} relative downside evidence. Consider reviewing the underlying announcement and recent price behaviour before making any investment decision."
    if p == "NEUTRAL":
        return "The locked model does not identify a sufficiently strong directional signal. A wait-and-review approach is more appropriate than interpreting this as a buy or sell signal."
    return "No locked-model signal is available for this story."


def outcome_note(row):
    actual = txt(row.get("actual_label"))
    status = txt(row.get("outcome_status")) or "Awaiting outcome"
    if actual:
        car = num(row.get("car_3d_pct"))
        th = num(row.get("reaction_threshold_3d_pct"))
        extra = ""
        if not pd.isna(car):
            extra += f" Observed 3-session market-adjusted reaction: {car:.2f}%."
        if not pd.isna(th):
            extra += f" Classification threshold: ±{abs(th):.2f}%."
        return f"Actual outcome: {actual}.{extra}"
    d = pd.to_datetime(row.get("event_date") or row.get("_date"), errors="coerce", utc=True)
    approx = ""
    if pd.notna(d):
        approx_date = (d.normalize() + pd.offsets.BDay(2)).date()
        approx = f" Approximate earliest maturity: {approx_date:%d %b %Y}, subject to Bursa trading days and holidays."
    return (
        f"{status}. The ground-truth outcome is assigned only after the event day plus the next two trading sessions (t0+t1+t2) are available."
        + approx
    )


# =============================================================================
# DATA LAYER
# =============================================================================
@st.cache_data(show_spinner=False)
def read_table(db_path_str, mtime, name):
    try:
        with sqlite3.connect(db_path_str) as conn:
            return pd.read_sql_query(f'SELECT * FROM "{name}"', conn)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_csv(path_str, mtime):
    try:
        return pd.read_csv(path_str)
    except Exception:
        return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_model(path_str):
    return joblib.load(path_str)


@st.cache_resource(show_spinner=False)
def _load_data_versioned(db_path_str, db_mtime_ns, db_size):
    """
    Build the complete preprocessed runtime data bundle once per database version.

    Streamlit reruns the script whenever the user changes page/widget.  The old app
    re-created date columns, numeric conversions and security normalisation on every
    rerun even though the SQL reads themselves were cached.  Keeping the prepared
    bundle as a resource avoids serialising/copying the large DataFrames on every
    page change.  Pipeline refreshes naturally invalidate this cache because the DB
    mtime/size token changes.
    """
    db = Path(db_path_str)
    try:
        with sqlite3.connect(db) as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except Exception:
        return {}

    wanted = [
        "articles","grouped_news","group_members_master","news_groups_master",
        "news_company_matches","news_stock_mapping",
        "news_company_sentiment_v2","news_price_reaction","securities_master",
        "collection_runs","grouping_runs","stock_matching_runs","sentiment_runs","price_reaction_runs",
    ]
    # This function itself executes only once for a given DB version, so any
    # cache_data materialisation cost below is also paid only once.
    mtime = db.stat().st_mtime
    data = {n: read_table(str(db), mtime, n) if n in names else pd.DataFrame() for n in wanted}

    a = data["articles"]
    if not a.empty:
        a["_date"] = dt_series(a["published_datetime"] if "published_datetime" in a else a.get("published_date", ""))

    g = data["grouped_news"] if not data["grouped_news"].empty else data["group_members_master"]
    g = g.copy()
    if not g.empty:
        g["_date"] = dt_series(g["published_datetime"] if "published_datetime" in g else "")
    data["grouped_effective"] = g

    s = data["news_company_sentiment_v2"]
    if not s.empty:
        s["_date"] = dt_series(s["published_datetime"] if "published_datetime" in s else s.get("published_datetime_kl", ""))
        for c in ["sentiment_score_v2","sentiment_confidence_v2","positive_prob","negative_prob","neutral_prob","match_score"]:
            if c in s:
                s[c] = pd.to_numeric(s[c], errors="coerce")

    p = data["news_price_reaction"]
    if not p.empty:
        p["_date"] = dt_series(p["event_date"] if "event_date" in p else "")
        for c in ["ground_truth_eligible","ground_truth_weight","car_3d_pct","reaction_threshold_3d_pct","historical_ar_volatility","estimation_observations"]:
            if c in p:
                p[c] = pd.to_numeric(p[c], errors="coerce")

    matches = data.get("news_company_matches", pd.DataFrame())
    if not matches.empty:
        for c in ["downstream_target_eligible","sentiment_eligible","article_price_candidate","is_direct_mention","requires_review","match_score"]:
            if c in matches:
                matches[c] = pd.to_numeric(matches[c], errors="coerce")
        data["news_company_matches"] = matches

    sec = data["securities_master"]
    if not sec.empty:
        for c in ["security_id","stock_code","short_name","company_name","yahoo_ticker","sector","subsector","listing_status","is_active"]:
            if c not in sec:
                sec[c] = ""
            sec[c] = sec[c].fillna("").astype(str)
        data["securities_master"] = sec.drop_duplicates("security_id", keep="last")

    data["_db_cache_key"] = f"{db.resolve()}|{db_mtime_ns}|{db_size}"
    return data


def load_data():
    db = find_db()
    if not db:
        return None, {}
    stat = db.stat()
    data = _load_data_versioned(str(db.resolve()), stat.st_mtime_ns, stat.st_size)
    return db, data


@st.cache_resource(show_spinner=False)
def build_prediction_feed(cache_key, _sent, _price):
    # DataFrames are intentionally underscore-prefixed so Streamlit keys this cache
    # by the DB/model version rather than re-hashing thousands of rows every rerun.
    sent = _sent
    price = _price
    if FINAL_MODEL.exists() and not sent.empty and not price.empty and all(c in sent for c in ["news_id","security_id"]) and all(c in price for c in ["news_id","security_id"]):
        s = sent.drop_duplicates(["news_id","security_id"], keep="last").copy()
        p = price.drop_duplicates(["news_id","security_id"], keep="last").copy()
        pc = [c for c in ["news_id","security_id","event_date","event_alignment","historical_ar_volatility","estimation_observations","reaction_label","ground_truth_eligible","ground_truth_weight","event_status","reaction_quality_status","car_3d_pct","reaction_threshold_3d_pct"] if c in p]
        m = s.merge(p[pc], on=["news_id","security_id"], how="inner")
        if not m.empty:
            m["title_char_count"] = col(m,"title","").fillna("").astype(str).str.len()
            m["title_word_count"] = col(m,"title","").fillna("").astype(str).str.split().str.len()
            m["context_word_count"] = col(m,"sentiment_context","").fillna("").astype(str).str.split().str.len()
            for c in NUM_FEATURES:
                if c not in m: m[c] = np.nan
            for c in CAT_FEATURES:
                if c not in m: m[c] = "UNKNOWN"
            try:
                model = load_model(str(FINAL_MODEL))
                X = m[NUM_FEATURES + CAT_FEATURES]
                pred = model.predict(X)
                raw = model.predict_proba(X)
                classes = np.asarray(model.classes_).astype(str)
                lookup = {x:i for i,x in enumerate(classes)}
                m["prediction"] = pred
                for lab in LABELS:
                    m[f"prob_{lab}"] = raw[:,lookup[lab]] if lab in lookup else np.nan
                m["prediction_confidence"] = m[[f"prob_{x}" for x in LABELS]].max(axis=1)
                m["actual_label"] = col(m,"reaction_label","").fillna("").astype(str)
                elig = pd.to_numeric(col(m,"ground_truth_eligible",0), errors="coerce").fillna(0).eq(1)
                m["outcome_status"] = np.where(elig,"Completed","Awaiting outcome")
                m["_date"] = dt_series(col(m,"event_date",""))
                return m
            except Exception:
                pass

    if FINAL_PREDICTIONS.exists():
        f = read_csv(str(FINAL_PREDICTIONS), FINAL_PREDICTIONS.stat().st_mtime).copy()
        if not f.empty:
            f["actual_label"] = f["target"] if "target" in f else f.get("reaction_label","")
            for c in ["prob_UP","prob_DOWN","prob_NEUTRAL"]:
                if c not in f: f[c] = np.nan
                f[c] = pd.to_numeric(f[c], errors="coerce")
            f["prediction_confidence"] = f[["prob_UP","prob_DOWN","prob_NEUTRAL"]].max(axis=1)
            f["outcome_status"] = "Completed"
            f["_date"] = dt_series(f["event_date"] if "event_date" in f else "")
        return f
    return pd.DataFrame()


# =============================================================================
# SIDEBAR / GLOBAL DATE RANGE
# =============================================================================
def date_bounds(data, pred):
    vals=[]
    for df in [data.get("articles",pd.DataFrame()), data.get("news_company_sentiment_v2",pd.DataFrame()), data.get("news_price_reaction",pd.DataFrame()), pred]:
        if not df.empty and "_date" in df:
            s=df["_date"].dropna()
            if not s.empty: vals += [s.min(),s.max()]
    now=pd.Timestamp.now(tz="UTC")
    return (min(vals),max(vals)) if vals else (now-pd.Timedelta(days=30),now)


def sidebar(data,pred):
    st.sidebar.markdown(f"### 📈 Malaysia Stock Intelligence\n<small>{APP_VERSION}</small>",unsafe_allow_html=True)
    st.session_state.theme=st.sidebar.radio("Appearance",["Dark","Light"],horizontal=True,index=0 if st.session_state.theme=="Dark" else 1)
    nav_pages=[x for x in PAGES if st.session_state.expert_mode or x!="📊 Model Evaluation"]
    st.session_state.page=st.sidebar.radio("Navigation",nav_pages,index=nav_pages.index(st.session_state.page) if st.session_state.page in nav_pages else 0,label_visibility="collapsed")

    lo,hi=date_bounds(data,pred); min_d,max_d=lo.date(),hi.date()
    if st.session_state.date_start is None: st.session_state.date_start=max(min_d,(hi-pd.Timedelta(days=30)).date())
    if st.session_state.date_end is None: st.session_state.date_end=max_d
    st.sidebar.markdown("### Date range")
    c1,c2=st.sidebar.columns(2)
    with c1: start=st.date_input("From",st.session_state.date_start,min_value=min_d,max_value=max_d,key="global_from")
    with c2: end=st.date_input("To",st.session_state.date_end,min_value=min_d,max_value=max_d,key="global_to")
    if start>end: start,end=end,start
    st.session_state.date_start=start; st.session_state.date_end=end

    # Keep refresh controls ABOVE the guide so they are always visible without scrolling.
    st.sidebar.markdown("### 🔄 Intelligence Refresh")
    refresh_status = _normalize_refresh_state()
    current_refresh = txt(refresh_status.get("status")) or "READY"
    current_stage = txt(refresh_status.get("current_stage"))
    if current_refresh.upper()=="RUNNING":
        st.sidebar.caption("Status: **Refreshing in background**")
        if current_stage:
            st.sidebar.caption(f"Current step: **{current_stage}**")
    elif current_refresh.upper()=="SUCCESS":
        st.sidebar.caption("Status: **Up to date**")
    elif current_refresh.upper() in {"FAILED","INTERRUPTED"}:
        st.sidebar.caption(f"Status: **{current_refresh.title()}**")
    else:
        st.sidebar.caption("Status: **Ready**")
    if st.sidebar.button("🚀 REFRESH INTELLIGENCE NOW",type="primary",use_container_width=True,key="sidebar_refresh_now_v112"):
        ok,msg=start_manual_refresh()
        if ok:
            st.sidebar.success(msg)
        else:
            st.sidebar.error(msg)
    c_reload,c_status=st.sidebar.columns(2)
    with c_reload:
        if st.button("↻ Reload data",use_container_width=True,key="sidebar_reload_data_v112"):
            st.cache_data.clear(); st.rerun()
    with c_status:
        if st.button("● Check status",use_container_width=True,key="sidebar_check_status_v112"):
            st.rerun()
    st.sidebar.caption("Optimized background refresh. Technical stage details are available only in Advanced Mode.")

    st.sidebar.markdown("### 🧭 User Mode")
    st.session_state.expert_mode = st.sidebar.toggle("🧠 Advanced Mode", value=st.session_state.expert_mode)
    if st.session_state.expert_mode:
        st.sidebar.caption("Advanced view: model evaluation, detailed model inputs and extra chart tools.")
    else:
        st.sidebar.caption("Simple view: plain-language explanations and essential market intelligence.")
        st.sidebar.info("Read the arrows first: ▲ indicates upward/positive direction, ▼ indicates downward/negative direction. Colours are supporting cues only.")
    with st.sidebar.expander("📖 Quick Guide", expanded=False):
        st.markdown("""
        1. **Dashboard** – Market overview  
        2. **Company Intelligence** – Company, price, news and model signal  
        3. **News Intelligence** – Open a story for detailed analysis  
        4. **Watchlists** – Save companies **and news stories**  
        5. **Prediction Monitor** – Review probabilities and outcome maturity  
        6. **System & Pipeline** – Daily refresh and pipeline status
        """)
    st.sidebar.caption("User watchlists/notes are stored separately from the research database.")
    return start,end


# =============================================================================
# WATCHLIST HELPERS
# =============================================================================
def company_options(sec):
    if sec.empty: return [],{}
    rows=[]
    for _,r in sec.iterrows():
        sid=txt(r.get("security_id"))
        if not sid: continue
        company=txt(r.get("company_name")) or txt(r.get("short_name")) or sid
        ticker=txt(r.get("yahoo_ticker")) or txt(r.get("stock_code"))
        rows.append((f"{ticker} · {company}" if ticker else company,sid))
    rows=sorted(dict(rows).items())
    return [x[0] for x in rows],dict(rows)


def quick_watch(store,sid,key,display_label="Company"):
    sid=txt(sid)
    if not sid: return
    wl=store.lists()
    if wl.empty: return
    names=wl["name"].astype(str).tolist(); mapping=dict(zip(wl["name"],wl["watchlist_id"]))
    with st.popover("☆ Add company to watchlist",use_container_width=True):
        st.caption(display_label)
        name=st.selectbox("Watchlist",names,key=f"pick_{key}")
        pri=st.selectbox("Priority",["NORMAL","MEDIUM","HIGH"],key=f"pri_{key}")
        note=st.text_input("Note",placeholder="Optional note",key=f"note_{key}")
        if st.button("Add company",type="primary",key=f"add_{key}",use_container_width=True):
            store.add(mapping[name],sid,pri,note); st.success(f"Saved to {name}.")
        st.markdown("---")
        new=st.text_input("New watchlist",placeholder="e.g. Banking Stocks",key=f"new_{key}")
        if st.button("Create list & add",key=f"createadd_{key}",use_container_width=True):
            ok,msg=store.create(new)
            if ok: store.add(msg,sid,pri,note); st.rerun()
            else: st.error(msg)


def quick_save_story(store,row,key,security_id=""):
    wl=store.lists()
    if wl.empty:return
    names=wl["name"].astype(str).tolist(); mapping=dict(zip(wl["name"],wl["watchlist_id"]))
    with st.popover("☆ Save story",use_container_width=True):
        name=st.selectbox("Watchlist",names,key=f"story_wl_{key}")
        pri=st.selectbox("Priority",["NORMAL","MEDIUM","HIGH"],key=f"story_pri_{key}")
        note=st.text_input("Note",placeholder="Why are you saving this story?",key=f"story_note_{key}")
        if st.button("Save story",type="primary",key=f"story_save_{key}",use_container_width=True):
            store.add_news(
                mapping[name], txt(row.get("news_id")), txt(row.get("group_id")),
                txt(row.get("title")), txt(row.get("source")), txt(row.get("url")),
                txt(security_id), pri, note,
            )
            st.success(f"Story saved to {name}.")
        new=st.text_input("New watchlist",placeholder="e.g. Earnings Watch",key=f"story_new_{key}")
        if st.button("Create list & save",key=f"story_create_{key}",use_container_width=True):
            ok,msg=store.create(new)
            if ok:
                store.add_news(msg,txt(row.get("news_id")),txt(row.get("group_id")),txt(row.get("title")),txt(row.get("source")),txt(row.get("url")),txt(security_id),pri,note)
                st.rerun()
            else: st.error(msg)


def snapshot(sid,sent,pred,price):
    out={"sentiment":"","sconf":np.nan,"prediction":"","pconf":np.nan,"actual":"","date":pd.NaT}
    if not sent.empty and "security_id" in sent:
        q=sent[sent.security_id.astype(str).eq(sid)].sort_values("_date")
        if not q.empty:
            r=q.iloc[-1]; out["sentiment"]=txt(r.get("sentiment_label_v2")); out["sconf"]=num(r.get("sentiment_confidence_v2"))
    if not pred.empty and "security_id" in pred:
        q=pred[pred.security_id.astype(str).eq(sid)].sort_values("_date")
        if not q.empty:
            r=q.iloc[-1]; out["prediction"]=txt(r.get("prediction")); out["pconf"]=num(r.get("prediction_confidence")); out["actual"]=txt(r.get("actual_label")); out["date"]=r.get("_date",pd.NaT)
    return out


def signal_change(sid,pred):
    if pred.empty or "security_id" not in pred: return ""
    q=pred[pred.security_id.astype(str).eq(sid)].sort_values("_date")
    if len(q)<2:return ""
    a,b=q.prediction.astype(str).iloc[-2:]
    return f"{a} → {b}" if a!=b else ""


def new_activity(sid,last_viewed,sent):
    if sent.empty or "security_id" not in sent:return 0
    q=sent[sent.security_id.astype(str).eq(sid)]
    if not last_viewed:return int(q.news_id.nunique()) if "news_id" in q else len(q)
    t=pd.to_datetime(last_viewed,errors="coerce",utc=True)
    if pd.isna(t):return 0
    q=q[q._date>t]
    return int(q.news_id.nunique()) if "news_id" in q else len(q)


# =============================================================================
# DASHBOARD
# =============================================================================
def page_dashboard(data,pred,start,end,store):
    hero("Market Intelligence Dashboard",f"Selected period: {start:%d/%m/%Y} – {end:%d/%m/%Y}. News, company, sentiment and model-signal counts are recalculated for this interval.")
    a=filter_dates(data["articles"],"_date",start,end)
    s=filter_dates(data["news_company_sentiment_v2"],"_date",start,end)
    p=filter_dates(pred,"_date",start,end)
    labels=s.sentiment_label_v2.astype(str).str.upper() if not s.empty and "sentiment_label_v2" in s else pd.Series(dtype=str)
    vals=[
        ("News",a.news_id.nunique() if not a.empty and "news_id" in a else len(a),"Unique collected articles"),
        ("Companies",s.security_id.nunique() if not s.empty and "security_id" in s else 0,"Matched Bursa companies"),
        ("Positive",labels.eq("POSITIVE").sum(),"Company-target sentiment"),
        ("Negative",labels.eq("NEGATIVE").sum(),"Company-target sentiment"),
        ("Neutral",labels.eq("NEUTRAL").sum(),"Company-target sentiment"),
    ]
    cs=st.columns(5)
    for c,(lab,val,note) in zip(cs,vals):
        with c: metric(lab,f"{int(val):,}",note)

    if not st.session_state.expert_mode:
        st.caption("Simple view: the charts below summarise what the analysed news is saying and how the locked model classifies the related events.")

    l,r=st.columns(2)
    with l:
        st.markdown('<div class="card"><div class="card-title">Market News Sentiment</div><div class="card-sub">Share of company-target sentiment in the selected period.</div>',unsafe_allow_html=True)
        if not labels.empty:
            d=labels.value_counts().reindex(["POSITIVE","NEUTRAL","NEGATIVE"],fill_value=0).reset_index(); d.columns=["Sentiment","Count"]
            total=max(int(d.Count.sum()),1); d["Percentage"]=d.Count/total*100
            fig=go.Figure(); colors={"POSITIVE":"#2DD4BF","NEUTRAL":"#FBBF24","NEGATIVE":"#FB7185"}
            for _,row in d.iterrows():
                fig.add_trace(go.Bar(x=[row.Percentage],y=["Sentiment"],name=row.Sentiment.title(),orientation="h",marker_color=colors[row.Sentiment],text=[f"{row.Percentage:.1f}%"],textposition="inside",textfont=dict(color="#0B1120" if row.Sentiment!="NEGATIVE" else "#FFFFFF")))
            fig.update_layout(barmode="stack",height=190,margin=dict(l=10,r=10,t=10,b=55),xaxis=dict(range=[0,100],title="Percentage"),yaxis=dict(showticklabels=False),legend=dict(orientation="h",y=-.32,x=0))
            apply_plotly_theme(fig); st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
            neutral=float(d.loc[d.Sentiment.eq("NEUTRAL"),"Percentage"].iloc[0]); pos=float(d.loc[d.Sentiment.eq("POSITIVE"),"Percentage"].iloc[0]); neg=float(d.loc[d.Sentiment.eq("NEGATIVE"),"Percentage"].iloc[0])
            if neutral>50: st.caption(f"Most analysed signals are neutral ({neutral:.1f}%), indicating limited directional sentiment in the selected period.")
            elif pos>neg: st.caption("Positive sentiment is more prevalent than negative sentiment in the selected period.")
            else: st.caption("Negative sentiment is more prevalent than positive sentiment in the selected period.")
        else: st.info("No sentiment records in this range.")
        st.markdown('</div>',unsafe_allow_html=True)
    with r:
        st.markdown('<div class="card"><div class="card-title">Locked-Model Signals</div><div class="card-sub">Distribution of UP, DOWN and NEUTRAL classifications.</div>',unsafe_allow_html=True)
        if not p.empty and "prediction" in p:
            d=p.prediction.astype(str).value_counts().reindex(["UP","NEUTRAL","DOWN"],fill_value=0).rename_axis("Signal").reset_index(name="Count")
            fig=px.bar(d,x="Signal",y="Count",text="Count",color="Signal",color_discrete_map={"UP":"#2DD4BF","DOWN":"#FB7185","NEUTRAL":"#FBBF24"}); fig.update_layout(height=320,margin=dict(l=15,r=15,t=10,b=30),showlegend=False); apply_plotly_theme(fig); st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
            st.caption("These are model classifications, not guaranteed future price movements.")
        else: st.info("No model signals in this range.")
        st.markdown('</div>',unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-title">Most Active Companies</div><div class="card-sub">Companies with the highest unique news coverage in the selected dates.</div>',unsafe_allow_html=True)
    if not s.empty:
        company_col="company_name" if "company_name" in s else "security_id"; top=s.groupby(company_col).news_id.nunique().sort_values(ascending=False).head(10).reset_index(name="News")
        fig=px.bar(top,x="News",y=company_col,orientation="h",text="News"); fig.update_layout(height=390,yaxis=dict(autorange="reversed"),margin=dict(l=10,r=10,t=10,b=30),showlegend=False); apply_plotly_theme(fig); st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
    st.markdown('</div>',unsafe_allow_html=True)

    wl=store.lists(); secmap=security_lookup(data.get("securities_master",pd.DataFrame()))
    if not wl.empty:
        items=store.items(wl.iloc[0].watchlist_id)
        if not items.empty:
            st.markdown('<div class="card"><div class="card-title">Watchlist Pulse</div><div class="card-sub">New company-news activity and latest model-signal changes.</div>',unsafe_allow_html=True)
            shown=0
            for _,it in items.iterrows():
                sid=txt(it.security_id); ch=signal_change(sid,pred); n=new_activity(sid,txt(it.last_viewed_at),data["news_company_sentiment_v2"]); meta=secmap.get(sid,{"label":sid})
                if ch or n:
                    st.markdown(chip(meta.get("label",sid),"blue")+(chip(f"{n} new","positive") if n else "")+(chip(f"Signal {ch}","blue") if ch else ""),unsafe_allow_html=True); shown+=1
                    if shown>=8:break
            if not shown:st.caption("No new watchlist activity.")
            st.markdown('</div>',unsafe_allow_html=True)


# =============================================================================
# COMPANY INTELLIGENCE
# =============================================================================
@st.cache_data(show_spinner=False, ttl=900)
def fetch_price_history(ticker):
    if not ticker or yf is None:
        return pd.DataFrame()
    try:
        return yf.Ticker(ticker).history(period="6mo",interval="1d",auto_adjust=False).reset_index()
    except Exception:
        return pd.DataFrame()


def price_chart(ticker, indicators=None):
    if not ticker or yf is None:
        st.info("Price chart unavailable."); return
    indicators=set(indicators or [])
    try:
        h=fetch_price_history(ticker)
        if h.empty: st.info("No Yahoo Finance chart data."); return
        fig=go.Figure()
        fig.add_trace(go.Candlestick(x=h.Date,open=h.Open,high=h.High,low=h.Low,close=h.Close,name="Price",increasing_line_color="#2DD4BF",decreasing_line_color="#FB7185"))
        if "SMA 20" in indicators: fig.add_trace(go.Scatter(x=h.Date,y=h.Close.rolling(20).mean(),name="SMA 20",line=dict(width=1.5)))
        if "SMA 50" in indicators: fig.add_trace(go.Scatter(x=h.Date,y=h.Close.rolling(50).mean(),name="SMA 50",line=dict(width=1.5)))
        if "EMA 20" in indicators: fig.add_trace(go.Scatter(x=h.Date,y=h.Close.ewm(span=20,adjust=False).mean(),name="EMA 20",line=dict(width=1.5)))
        if "Volume" in indicators:
            fig.add_trace(go.Bar(x=h.Date,y=h.Volume,name="Volume",opacity=.22,yaxis="y2"))
            fig.update_layout(yaxis2=dict(title="Volume",overlaying="y",side="right",showgrid=False,tickfont=dict(color=palette()["muted"])))
        fig.update_layout(height=540,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=10,b=5),dragmode="pan",newshape=dict(line_color="#60A5FA"))
        apply_plotly_theme(fig)
        config={
            "displaylogo":False,"scrollZoom":True,"editable":True,"displayModeBar":True,
            "modeBarButtonsToAdd":["drawline","drawopenpath","drawclosedpath","drawcircle","drawrect","eraseshape"],
            "toImageButtonOptions":{"format":"png","filename":f"{ticker}_analysis_chart","scale":2},
        }
        st.plotly_chart(fig,use_container_width=True,config=config,key=f"price_{ticker}")
        st.caption("Chart toolbar: zoom/pan, draw lines/shapes, erase drawings, and use the camera icon to save the annotated chart as PNG.")
    except Exception as e:
        st.info(f"Price chart unavailable: {e}")


def page_company(data,pred,start,end,store):
    hero("Company Intelligence","Search a Bursa company, inspect price/news/sentiment/model signals, save chart notes, and add the company to a named watchlist.")
    sec=data["securities_master"]; sent=data["news_company_sentiment_v2"]; price=data["news_price_reaction"]
    options,mapping=company_options(sec)
    if not options: st.error("securities_master is unavailable."); return
    default=options[0]
    if st.session_state.selected_security: default=next((k for k,v in mapping.items() if v==st.session_state.selected_security),default)
    pick=st.selectbox("Company / ticker",options,index=options.index(default)); sid=mapping[pick]; st.session_state.selected_security=sid
    r=sec[sec.security_id.astype(str).eq(sid)].iloc[-1]
    company=txt(r.company_name) or txt(r.short_name); ticker=txt(r.yahoo_ticker) or txt(r.stock_code); sector=txt(r.sector)
    a,b=st.columns([4,1])
    with a: st.markdown(f'<div class="card"><div style="font-size:1.5rem;font-weight:850">{esc(company)}</div><div style="margin-top:7px">{chip(ticker,"blue")}{chip(sector or "Sector unavailable","neutral")}</div></div>',unsafe_allow_html=True)
    with b: quick_watch(store,sid,f"company_{sid}",f"{company} · {ticker}")
    snap=snapshot(sid,sent,pred,price)
    cs=st.columns(3)
    with cs[0]: metric("Latest sentiment",snap["sentiment"] or "—",f"Confidence {pct01(snap['sconf'])}")
    with cs[1]: metric("Latest model signal",snap["prediction"] or "—",f"Model probability {pct01(snap['pconf'])}")
    with cs[2]: metric("Latest actual outcome",snap["actual"] or "Awaiting", "Outcome requires event day + next 2 trading sessions")

    saved=store.chart_setup(sid); saved_inds=[x for x in txt(saved.get("indicators")).split("|") if x]
    st.markdown('<div class="card"><div class="card-title">Interactive Price Chart</div><div class="card-sub">Candlestick chart with optional averages, volume and drawing tools.</div>',unsafe_allow_html=True)
    c1,c2=st.columns([2,3])
    with c1:
        indicators=st.multiselect("Indicators",["SMA 20","SMA 50","EMA 20","Volume"],default=[x for x in saved_inds if x in ["SMA 20","SMA 50","EMA 20","Volume"]],key=f"inds_{sid}")
    with c2:
        chart_note=st.text_input("Chart note",value=txt(saved.get("note")),placeholder="e.g. Watch resistance around RM 0.55",key=f"chart_note_{sid}")
    if st.button("Save chart setup & note",key=f"save_chart_{sid}"):
        store.save_chart_setup(sid,"|".join(indicators),chart_note); st.success("Chart setup saved locally.")
    price_chart(ticker,indicators)
    st.caption("Saved setup stores selected indicators and your note. User-drawn shapes can be preserved by downloading the annotated chart with Plotly's camera button.")
    st.markdown('</div>',unsafe_allow_html=True)

    s=sent[sent.security_id.astype(str).eq(sid)] if not sent.empty else pd.DataFrame(); s=filter_dates(s,"_date",start,end)
    p=pred[pred.security_id.astype(str).eq(sid)] if not pred.empty and "security_id" in pred else pd.DataFrame(); p=filter_dates(p,"_date",start,end)
    l,rcol=st.columns(2)
    with l:
        st.markdown('<div class="card"><div class="card-title">Recent Company News</div>',unsafe_allow_html=True)
        if s.empty: st.info("No company news in selected range.")
        else:
            for j,(_,row) in enumerate(s.sort_values("_date",ascending=False).head(8).iterrows()):
                lab=txt(row.get("sentiment_label_v2")); conf=num(row.get("sentiment_confidence_v2")); title=txt(row.get("title")); source=txt(row.get("source")); d=row.get("_date")
                st.markdown(f'<div class="card"><div class="story-source">{esc(source)}</div><div class="story-title">{esc(title)}</div>{chip(lab,sentiment_kind(lab))}{chip("Confidence "+pct01(conf),sentiment_kind(lab))}<div class="story-meta">{esc(d.strftime("%d %b %Y %H:%M") if pd.notna(d) else "")}</div>{source_link(row.get("url"))}</div>',unsafe_allow_html=True)
                x,y=st.columns(2)
                with x:
                    if st.button("Analyse story →",key=f"company_story_{sid}_{j}",use_container_width=True):
                        st.session_state.story_news_id=txt(row.get("news_id")); st.session_state.story_security_id=sid; st.session_state.page="📰 News Intelligence"; st.rerun()
                with y: quick_save_story(store,row,f"company_save_{sid}_{j}",sid)
        st.markdown('</div>',unsafe_allow_html=True)
    with rcol:
        st.markdown('<div class="card"><div class="card-title">Prediction History</div><div class="card-sub">Locked-model signal versus Stage05 outcome when mature.</div>',unsafe_allow_html=True)
        if p.empty: st.info("No model signals in selected range.")
        else:
            cols=[c for c in ["event_date","prediction","prediction_confidence","actual_label","outcome_status","car_3d_pct"] if c in p]
            v=p.sort_values("_date",ascending=False)[cols].head(30).copy()
            if "prediction_confidence" in v: v["prediction_confidence"]=(pd.to_numeric(v["prediction_confidence"],errors="coerce")*100).round(1)
            st.dataframe(v,use_container_width=True,hide_index=True)
            st.caption("Prediction confidence is the locked model's relative class probability, not a guaranteed probability of future return.")
        st.markdown('</div>',unsafe_allow_html=True)


# =============================================================================
# NEWS INTELLIGENCE
# =============================================================================
def _unique_join(values):
    out=[]
    seen=set()
    for value in values:
        value=txt(value)
        if value and value.lower() not in {"nan","none"} and value not in seen:
            seen.add(value); out.append(value)
    return "|".join(out)


@st.cache_resource(show_spinner=False)
def build_news_feed(cache_key, _grouped, _articles, _matches, _sent, _pred, _sec):
    """Build the browse/search feed from the CURRENT matching run.

    Company names/tickers come from news_company_matches rather than historical
    sentiment rows. This prevents stale downstream pairs from contaminating search
    results after a matching rule is corrected. NO_MATCH/general stories remain
    searchable from article text.
    """
    grouped=_grouped
    articles=_articles
    matches=_matches
    sent=_sent
    pred=_pred
    sec=_sec

    base=(grouped if not grouped.empty else articles).drop_duplicates("news_id",keep="last").copy()
    if base.empty:
        return base

    valid_pairs=pd.DataFrame(columns=["news_id","security_id"])
    if not matches.empty and {"news_id","security_id"}.issubset(matches.columns):
        ma=matches.copy()
        if "match_origin" in ma:
            ma=ma[ma["match_origin"].astype(str).eq("DIRECT")]
        if "downstream_target_eligible" in ma:
            ma=ma[pd.to_numeric(ma["downstream_target_eligible"],errors="coerce").fillna(0).eq(1)]
        if "match_tier" in ma:
            ma=ma[ma["match_tier"].astype(str).isin(["CONFIRMED","STRONG","IPO_MATCH"])]
        valid_pairs=ma[["news_id","security_id"]].astype(str).drop_duplicates() if not ma.empty else valid_pairs
        if not ma.empty:
            for c in ["company_name","short_name","stock_code","yahoo_ticker","sector","subsector"]:
                if c not in ma.columns:
                    ma[c]=""
            magg=ma.groupby("news_id",sort=False).agg(
                target_count=("security_id","nunique"),
                security_ids=("security_id",_unique_join),
                company_names=("company_name",_unique_join),
                company_short_names=("short_name",_unique_join),
                stock_codes=("stock_code",_unique_join),
                yahoo_tickers=("yahoo_ticker",_unique_join),
                company_sectors=("sector",_unique_join),
                company_subsectors=("subsector",_unique_join),
            ).reset_index()
            base=base.merge(magg,on="news_id",how="left")

    # Sentiment labels are shown only for company pairs that are still direct
    # targets in the CURRENT matching run. Old/stale pairs are ignored.
    if not sent.empty and "news_id" in sent.columns:
        se=sent.copy()
        if not valid_pairs.empty and "security_id" in se.columns:
            se["news_id"]=se["news_id"].astype(str); se["security_id"]=se["security_id"].astype(str)
            se=se.merge(valid_pairs,on=["news_id","security_id"],how="inner")
        if not se.empty and "sentiment_label_v2" in se.columns:
            sl=se.groupby("news_id",sort=False).agg(
                sentiment_labels=("sentiment_label_v2",_unique_join),
            ).reset_index()
            base=base.merge(sl,on="news_id",how="left")

    if not pred.empty and "news_id" in pred:
        pr=pred.copy()
        if not valid_pairs.empty and "security_id" in pr.columns:
            pr["news_id"]=pr["news_id"].astype(str); pr["security_id"]=pr["security_id"].astype(str)
            pr=pr.merge(valid_pairs,on=["news_id","security_id"],how="inner")
        if not pr.empty:
            pr=pr.sort_values("_date").drop_duplicates("news_id",keep="last")
            cols=[c for c in ["news_id","prediction","prediction_confidence"] if c in pr]
            base=base.merge(pr[cols],on="news_id",how="left")

    if "_date" not in base:
        base["_date"]=dt_series(base["published_datetime"] if "published_datetime" in base else "")

    search_parts=[]
    for c in [
        "title","summary","description","clean_summary","clean_text","content",
        "source","company_names","company_short_names","stock_codes",
        "yahoo_tickers","company_sectors","company_subsectors",
    ]:
        if c in base.columns:
            part=base[c].fillna("").astype(str)
            if c in {"clean_text","content"}:
                part=part.str.slice(0,2000)
            search_parts.append(part)
    if search_parts:
        search_frame=pd.concat(search_parts,axis=1)
        base["_search_text"]=search_frame.agg(" ".join,axis=1).str.lower()
    else:
        base["_search_text"]=""
    return base

def news_feed(data,pred):
    return build_news_feed(
        data.get("_db_cache_key",""),
        data.get("grouped_effective",pd.DataFrame()),
        data.get("articles",pd.DataFrame()),
        data.get("news_company_matches",pd.DataFrame()),
        data.get("news_company_sentiment_v2",pd.DataFrame()),
        pred,
        data.get("securities_master",pd.DataFrame()),
    )


TOPIC_SECTOR_RULES = [
    ("Palm Oil / Plantation", ["palm oil","crude palm oil","cpo","oil palm","plantation"], ["PLANTATION"]),
    ("Healthcare", ["healthcare","health care","hospital","medical","medicine","pharma","pharmaceutical","biotech","clinic","patient"], ["HEALTH CARE"]),
    ("Semiconductor / Technology", ["semiconductor","semiconductors","chip","chips","electronics","software","cybersecurity","technology"], ["TECHNOLOGY"]),
    ("Artificial Intelligence / Data Centre", ["artificial intelligence"," ai ","data centre","data center","cloud computing"], ["TECHNOLOGY","UTILITIES"]),
    ("Energy / Oil & Gas", ["crude oil","oil price","oil prices","oil and gas","o&g","natural gas","lng","upstream","downstream"], ["ENERGY"]),
    ("Banking / Financial Services", ["banking","bank sector","banks","interest rate","opr","loan growth","insurance","takaful","financial services"], ["FINANCIAL SERVICES"]),
    ("Property / Real Estate", ["property market","property sector","real estate","housing market","home sales","property developer"], ["PROPERTY"]),
    ("Construction / Infrastructure", ["construction sector","infrastructure","highway","rail project","mrt","lrt","construction project"], ["CONSTRUCTION"]),
    ("Transportation / Logistics", ["aviation","airline","airport","logistics","shipping","port sector","freight"], ["TRANSPORTATION & LOGISTICS"]),
    ("Telecommunications", ["telecommunications","telecommunication","telco","5g","broadband","mobile network"], ["TELECOMMUNICATIONS & MEDIA"]),
    ("Utilities / Power", ["electricity","power grid","power demand","renewable energy","solar power","utility sector","utilities"], ["UTILITIES"]),
    ("Consumer / Retail", ["consumer spending","retail sales","retail sector","food and beverage","f&b","tourism","hotel sector","automotive market","car sales"], ["CONSUMER PRODUCTS & SERVICES"]),
    ("Manufacturing / Industrial", ["manufacturing sector","industrial sector","factory output","industrial production","manufacturing activity","machinery"], ["INDUSTRIAL PRODUCTS & SERVICES"]),
    ("REIT / Commercial Property", ["reit","real estate investment trust","office occupancy","shopping mall","commercial property"], ["REAL ESTATE INVESTMENT TRUSTS"]),
]


def _story_topic_text(row):
    parts=[]
    for c in ["title","summary","description","clean_summary","clean_text","content"]:
        v=txt(row.get(c))
        if v:
            parts.append(v[:3000])
    return (" " + " ".join(parts).lower() + " ")


def detect_story_topic(row):
    text=_story_topic_text(row)
    scored=[]
    for topic,terms,sectors in TOPIC_SECTOR_RULES:
        hits=[]
        score=0
        for term in terms:
            if term in text:
                hits.append(term.strip())
                score += 2 if " " in term.strip() else 1
        if hits:
            scored.append((score,topic,sectors,hits))
    if not scored:
        return "",[],[]
    scored.sort(key=lambda x:(x[0],len(x[3])),reverse=True)
    _,topic,sectors,hits=scored[0]
    return topic,sectors,hits


def detect_related_business_theme(row, topic):
    """Refine broad Bursa sectors into a user-facing business theme.

    Sector classification remains unchanged; this only improves the ranking of
    exploratory related companies.
    """
    text=_story_topic_text(row)
    topic=txt(topic)
    if topic == "Healthcare":
        if any(x in text for x in ["private healthcare","hospital","hospitals","medical centre","medical center","clinic","patient","healthcare expansion"]):
            return "Hospitals / Healthcare Services", ["HEALTHCARE","HOSPITAL","MEDICAL CENTRE","MEDICAL CENTER"], ["GLOVE","RUBBER","PHARMA"]
        if any(x in text for x in ["pharma","pharmaceutical","drug","medicine"]):
            return "Pharmaceuticals", ["PHARMA","PHARMACEUTICAL"], ["GLOVE","RUBBER"]
        if any(x in text for x in ["glove","gloves","rubber glove","ppe"]):
            return "Medical Gloves / Supplies", ["GLOVE","RUBBER"], []
    return "", [], []


def related_company_candidates(row, data, exclude_ids=None, limit=5, forced_sectors=None, forced_topic=""):
    sec=data.get("securities_master",pd.DataFrame()).copy()
    sent=data.get("news_company_sentiment_v2",pd.DataFrame())
    if sec.empty:
        return "",[],pd.DataFrame()

    if forced_sectors:
        topic=forced_topic or "Same Sector"
        sectors=[str(x).upper() for x in forced_sectors if txt(x)]
        hits=[]
    else:
        topic,sectors,hits=detect_story_topic(row)
    if not sectors:
        return topic,hits,pd.DataFrame()

    sector_upper=col(sec,"sector","").fillna("").astype(str).str.upper()
    q=sec[sector_upper.isin(sectors)].copy()
    if q.empty:
        return topic,hits,q

    # Recommendations are exploration aids, so prefer active/current securities.
    if "is_active" in q.columns:
        active=pd.to_numeric(q["is_active"],errors="coerce")
        if active.notna().any():
            q=q[active.fillna(1).eq(1)].copy()
    if "listing_status" in q.columns:
        historical=q["listing_status"].astype(str).str.upper().eq("HISTORICAL")
        q=q[~historical].copy()

    exclude={str(x) for x in (exclude_ids or []) if txt(x)}
    if exclude and "security_id" in q.columns:
        q=q[~q["security_id"].astype(str).isin(exclude)].copy()

    coverage={}
    if not sent.empty and {"security_id","news_id"}.issubset(sent.columns):
        coverage=sent.groupby("security_id")["news_id"].nunique().to_dict()
    q["_coverage"]=q["security_id"].astype(str).map(coverage).fillna(0).astype(int)
    q["_company_sort"]=col(q,"company_name","").fillna("").astype(str)

    # A broad sector can contain quite different businesses (for example,
    # hospitals, pharmaceuticals and glove makers are all HEALTH CARE). Rank
    # candidates by the article's narrower business theme before news coverage.
    business_theme, prefer_terms, avoid_terms = detect_related_business_theme(row, topic)
    q["_business_theme"] = business_theme
    if prefer_terms or avoid_terms:
        descriptor=(
            col(q,"company_name","").fillna("").astype(str)+" "+
            col(q,"short_name","").fillna("").astype(str)+" "+
            col(q,"subsector","").fillna("").astype(str)
        ).str.upper()
        score=pd.Series(0,index=q.index,dtype=float)
        for term in prefer_terms:
            score += descriptor.str.contains(term,regex=False).astype(int)*3
        for term in avoid_terms:
            score -= descriptor.str.contains(term,regex=False).astype(int)*3
        q["_theme_score"]=score
    else:
        q["_theme_score"]=0
    q=q.sort_values(["_theme_score","_coverage","_company_sort"],ascending=[False,False,True])
    return topic,hits,q.head(limit).copy()


def render_related_companies(row, data, direct_ids, store):
    topic,hits,recs=related_company_candidates(row,data,exclude_ids=direct_ids,limit=5)
    if recs.empty:
        return
    hit_note=", ".join(dict.fromkeys(hits[:4]))
    st.markdown(
        '<div class="card"><div class="card-title">Explore Related Bursa Companies</div>'
        '<div class="card-sub">Topic/sector discovery only. These companies were not directly identified as targets in this article and are not used for this story’s sentiment, prediction or ground truth.</div>',
        unsafe_allow_html=True,
    )
    business_theme=txt(recs.iloc[0].get("_business_theme")) if not recs.empty else ""
    st.markdown(chip(topic,"blue") + (chip(business_theme,"positive") if business_theme else "") + (chip("Topic cues: "+hit_note,"neutral") if hit_note else ""),unsafe_allow_html=True)
    cols=st.columns(2)
    for j,(_,r) in enumerate(recs.iterrows()):
        sid=txt(r.get("security_id")); company=txt(r.get("company_name")) or txt(r.get("short_name")) or sid
        ticker=txt(r.get("yahoo_ticker")) or txt(r.get("stock_code")); sector=txt(r.get("sector")); coverage=int(num(r.get("_coverage"),0) or 0)
        with cols[j%2]:
            st.markdown(
                f'<div class="metric" style="min-height:128px">'
                f'<div class="metric-label">Related by sector/topic</div>'
                f'<div style="font-size:1rem;font-weight:850;margin-top:7px">{esc(company)}</div>'
                f'<div class="metric-note">{esc(ticker)} · {esc(sector)} · {coverage:,} matched news record(s) in system</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button("Open Company Intelligence →",key=f"related_open_{txt(row.get('news_id'))}_{sid}_{j}",use_container_width=True):
                st.session_state.selected_security=sid
                st.session_state.page="📈 Company Intelligence"
                st.rerun()
    st.caption("Related-company discovery is informational exploration, not a buy/sell recommendation.")
    st.markdown('</div>',unsafe_allow_html=True)


def render_same_sector_companies(row, data, direct_ids):
    if not direct_ids:
        return
    sec=data.get("securities_master",pd.DataFrame())
    if sec.empty or "security_id" not in sec.columns:
        return
    direct=sec[sec["security_id"].astype(str).isin([str(x) for x in direct_ids])]
    sectors=[x for x in direct.get("sector",pd.Series(dtype=str)).astype(str).unique() if txt(x)]
    if not sectors:
        return
    topic,_,recs=related_company_candidates(row,data,exclude_ids=direct_ids,limit=4,forced_sectors=sectors,forced_topic="Same Sector")
    if recs.empty:
        return
    with st.expander("Explore other companies in the same Bursa sector",expanded=False):
        st.caption("These are sector peers for exploration only; they are not targets of this story.")
        for _,r in recs.iterrows():
            company=txt(r.get("company_name")) or txt(r.get("short_name")); ticker=txt(r.get("yahoo_ticker")) or txt(r.get("stock_code")); sector=txt(r.get("sector"))
            st.markdown(f"**{esc(company)}** · {esc(ticker)} · {esc(sector)}")


def why(label,prediction):
    s=txt(label).upper(); p=txt(prediction).upper()
    text="Company-specific financial/event evidence was assessed as positive." if s=="POSITIVE" else "Company-specific evidence indicates adverse or weaker financial/event conditions." if s=="NEGATIVE" else "No sufficiently strong positive or negative company-specific signal was detected." if s=="NEUTRAL" else "This is a general market story without a reliable company-specific sentiment target."
    return text+(f" The locked model's highest class probability is {p}." if p in LABELS else "")


def story_analysis(data,pred,store,news_id,preferred_sid=""):
    base=data["grouped_effective"] if not data["grouped_effective"].empty else data["articles"]
    q=base[base.news_id.astype(str).eq(str(news_id))] if not base.empty and "news_id" in base else pd.DataFrame()
    if q.empty:
        st.warning("The selected story is no longer available in the current dataset."); return
    row=q.iloc[-1]; secmap=security_lookup(data["securities_master"]); sent=data["news_company_sentiment_v2"]
    s=sent[sent.news_id.astype(str).eq(str(news_id))].copy() if not sent.empty and "news_id" in sent else pd.DataFrame()
    p=pred[pred.news_id.astype(str).eq(str(news_id))].copy() if not pred.empty and "news_id" in pred else pd.DataFrame()

    # The company selector must represent the CURRENT matching result, not only
    # companies that already have a sentiment/prediction row. Otherwise a valid
    # MULTI_TARGET company can disappear from the selector.
    matches=data.get("news_company_matches",pd.DataFrame())
    mq=matches[matches.news_id.astype(str).eq(str(news_id))].copy() if not matches.empty and "news_id" in matches else pd.DataFrame()
    if not mq.empty:
        if "match_origin" in mq:
            mq=mq[mq["match_origin"].astype(str).eq("DIRECT")]
        if "downstream_target_eligible" in mq:
            mq=mq[pd.to_numeric(mq["downstream_target_eligible"],errors="coerce").fillna(0).eq(1)]
        if "match_tier" in mq:
            mq=mq[mq["match_tier"].astype(str).isin(["CONFIRMED","STRONG","IPO_MATCH"])]
        secids=list(dict.fromkeys([x for x in mq.get("security_id",pd.Series(dtype=str)).astype(str).tolist() if x and x!="nan"]))
    else:
        # Backward-compatible fallback for an older DB without matching tables.
        secids=list(dict.fromkeys([x for x in s.get("security_id",pd.Series(dtype=str)).astype(str).tolist() if x and x!="nan"] + [x for x in p.get("security_id",pd.Series(dtype=str)).astype(str).tolist() if x and x!="nan"]))

    if st.button("← Back to News Intelligence",key=f"back_{news_id}"):
        st.session_state.story_news_id=""; st.session_state.story_security_id=""; st.rerun()
    hero("Story Analysis", "Article context, direct company targets, topic discovery, sentiment, locked-model probabilities and outcome maturity.")
    d=pd.to_datetime(row.get("published_datetime") or row.get("_date"),errors="coerce",utc=True)
    st.markdown(f'<div class="card"><div class="story-source">{esc(row.get("source"))}</div><div class="story-title" style="font-size:1.35rem">{esc(row.get("title"))}</div><div class="story-meta">{esc(d.strftime("%d %b %Y %H:%M") if pd.notna(d) else "")}</div>{source_link(row.get("url"))}</div>',unsafe_allow_html=True)

    target_sid=""
    if secids:
        labels={sid:secmap.get(sid,{"label":sid}).get("label",sid) for sid in secids}
        options=list(labels.values()); reverse={v:k for k,v in labels.items()}
        default_sid=preferred_sid if preferred_sid in secids else secids[0]
        target_label=st.selectbox("Directly matched company",options,index=options.index(labels[default_sid]),key=f"story_target_{news_id}")
        if len(secids) > 1:
            st.caption(f"MULTI_TARGET story · {len(secids)} directly matched Bursa companies. Select a company to view its own sentiment, prediction and outcome.")
        target_sid=reverse[target_label]; st.session_state.story_security_id=target_sid
        meta=secmap.get(target_sid,{"company":target_sid,"ticker":"","sector":""})
        st.markdown(f'<div class="card"><div class="card-title">Direct Company Match</div><div style="font-size:1.15rem;font-weight:850;margin-top:8px">{esc(meta.get("company"))}</div><div style="margin-top:7px">{chip(meta.get("ticker") or target_sid,"blue")}{chip(meta.get("sector") or "Sector unavailable","neutral")}</div></div>',unsafe_allow_html=True)
        x,y=st.columns(2)
        with x: quick_watch(store,target_sid,f"story_company_{news_id}_{target_sid}",meta.get("label",target_sid))
        with y: quick_save_story(store,row,f"story_news_{news_id}_{target_sid}",target_sid)
    else:
        st.info("No direct Bursa company was identified in this story. Keyword/topic discovery remains available below; suggested companies are not treated as article targets.")
        quick_save_story(store,row,f"story_general_{news_id}")
        render_related_companies(row,data,secids,store)

    if secids:
        render_same_sector_companies(row,data,secids)

    sr=s[s.security_id.astype(str).eq(target_sid)].sort_values("_date") if target_sid and not s.empty else pd.DataFrame()
    pr=p[p.security_id.astype(str).eq(target_sid)].sort_values("_date") if target_sid and not p.empty else pd.DataFrame()
    sentrow=sr.iloc[-1] if not sr.empty else pd.Series(dtype=object); prow=pr.iloc[-1] if not pr.empty else pd.Series(dtype=object)

    c1,c2,c3=st.columns(3)
    with c1: metric("Sentiment",txt(sentrow.get("sentiment_label_v2")) or "—",f"Confidence {pct01(sentrow.get('sentiment_confidence_v2'))}")
    with c2: metric("Model signal",txt(prow.get("prediction")) or "—",f"Highest class probability {pct01(prow.get('prediction_confidence'))}")
    with c3: metric("Actual outcome",txt(prow.get("actual_label")) or "Awaiting", "t0 + next 2 trading sessions")

    if not prow.empty:
        st.markdown('<div class="card"><div class="card-title">How the prediction was formed</div><div class="card-sub">The locked ExtraTrees model outputs relative probabilities for UP, NEUTRAL and DOWN. The class with the highest probability becomes the displayed prediction.</div>',unsafe_allow_html=True)
        st.markdown(probability_html(prow),unsafe_allow_html=True)
        st.info("The displayed percentage is model classification confidence across the three classes. It is not a guarantee that the stock will move by that probability.")
        st.markdown(f'<div class="why"><b>Interpretation</b><br>{esc(prediction_interpretation(prow.get("prediction"),prow.get("prediction_confidence")))}</div>',unsafe_allow_html=True)
        st.markdown(f'<div class="why"><b>Outcome status</b><br>{esc(outcome_note(prow))}</div>',unsafe_allow_html=True)
        with st.expander("What information did the model use?",expanded=False):
            st.markdown("The final locked model uses pre-event numerical and categorical features. Post-event price reaction is used only for later evaluation, not as an input to the prediction.")
            model_cols=[c for c in NUM_FEATURES+CAT_FEATURES if c in prow.index]
            if st.session_state.expert_mode and model_cols:
                vals=pd.DataFrame({"Feature":model_cols,"Value":[prow.get(c) for c in model_cols]}); st.dataframe(vals,use_container_width=True,hide_index=True)
            else:
                st.markdown("- Financial-news sentiment score and probabilities\n- Company/event classification and context\n- Company-match strength\n- Pre-event temporal and historical-volatility information\n- Article/context characteristics")
    elif target_sid:
        st.info("No locked-model prediction is currently available for this company-story pair.")

    gid=txt(row.get("group_id")); grouped=data["grouped_effective"]
    if gid and not grouped.empty and "group_id" in grouped:
        g=grouped[grouped.group_id.astype(str).eq(gid)].copy()
        if len(g)>1:
            st.markdown('<div class="card"><div class="card-title">Related / Update Articles</div><div class="card-sub">Articles belonging to the same story group.</div>',unsafe_allow_html=True)
            cols=[c for c in ["published_datetime","source","title","article_role","relation_to_primary","similarity_to_primary","url"] if c in g]
            st.dataframe(g[cols],use_container_width=True,hide_index=True,column_config={"url":st.column_config.LinkColumn("Source",display_text="Open ↗")} if "url" in cols else None)
            st.markdown('</div>',unsafe_allow_html=True)


def page_news(data,pred,start,end,store):
    if st.session_state.story_news_id:
        story_analysis(data,pred,store,st.session_state.story_news_id,st.session_state.story_security_id)
        return

    hero(
        "News Intelligence",
        "Search all collected financial stories by topic, headline, source, company name, stock code or ticker. General/NO_MATCH stories remain searchable.",
    )
    feed=filter_dates(news_feed(data,pred),"_date",start,end)
    if feed.empty:
        st.info("No stories in selected range.")
        return

    sources=["All"]+sorted([x for x in feed.get("source",pd.Series(dtype=str)).dropna().astype(str).unique() if x])
    current_source=st.session_state.get("news_source","All")
    if current_source not in sources:
        current_source="All"

    # Streamlit forms prevent a full app rerun for every keystroke.
    with st.form("news_search_form_v1144",clear_on_submit=False):
        c1,c2,c3=st.columns([2.2,1,1])
        with c1:
            q=st.text_input(
                "Search stories",
                value=st.session_state.get("news_query",""),
                placeholder="e.g. palm oil, healthcare, Maybank, 1155, 1155.KL, semiconductor...",
            )
        with c2:
            src=st.selectbox("Source",sources,index=sources.index(current_source))
        with c3:
            sentiments=["All","POSITIVE","NEGATIVE","NEUTRAL","General / market"]
            cur_sf=st.session_state.get("news_sentiment","All")
            sf=st.selectbox("Sentiment",sentiments,index=sentiments.index(cur_sf) if cur_sf in sentiments else 0)
        submitted=st.form_submit_button("Search / Apply filters",type="primary",use_container_width=True)

    if submitted:
        st.session_state.news_query=q
        st.session_state.news_source=src
        st.session_state.news_sentiment=sf
        st.session_state.news_result_page=0

    q=st.session_state.get("news_query","")
    src=st.session_state.get("news_source","All")
    sf=st.session_state.get("news_sentiment","All")

    view=search_df(feed,q)
    if src!="All" and "source" in view:
        view=view[view.source.astype(str).eq(src)]
    labs=col(view,"sentiment_labels","").fillna("").astype(str).str.upper()
    if sf=="General / market":
        view=view[labs.eq("")]
    elif sf!="All":
        view=view[labs.str.contains(sf,na=False,regex=False)]
    view=view.sort_values("_date",ascending=False)

    page_size=25
    total=len(view)
    pages=max(1,(total+page_size-1)//page_size)
    page_idx=min(max(int(st.session_state.get("news_result_page",0)),0),pages-1)
    st.session_state.news_result_page=page_idx
    start_i=page_idx*page_size
    end_i=min(start_i+page_size,total)

    info_bits=[f"{total:,} stories"]
    if q:
        info_bits.append(f'Search: "{q}"')
    info_bits.append(f"Showing {start_i+1 if total else 0}–{end_i} of {total:,}")
    st.caption(" · ".join(info_bits))

    nav1,nav2,nav3=st.columns([1,1,4])
    with nav1:
        if st.button("← Previous",disabled=page_idx<=0,use_container_width=True,key="news_prev_v1144"):
            st.session_state.news_result_page=max(0,page_idx-1); st.rerun()
    with nav2:
        if st.button("Next →",disabled=page_idx>=pages-1,use_container_width=True,key="news_next_v1144"):
            st.session_state.news_result_page=min(pages-1,page_idx+1); st.rerun()
    with nav3:
        st.caption(f"Page {page_idx+1} / {pages} · 25 stories per page for faster interaction")

    secmap=security_lookup(data["securities_master"])
    page_view=view.iloc[start_i:end_i]
    if page_view.empty:
        st.info("No stories matched the current search and filters.")
        return

    for i,(_,r) in enumerate(page_view.iterrows(),start=start_i):
        news_id=txt(r.get("news_id")); title=txt(r.get("title")); source=txt(r.get("source")); d=r.get("_date")
        predlab=txt(r.get("prediction")); conf=num(r.get("prediction_confidence"))
        secids=[x for x in txt(r.get("security_ids")).split("|") if x]
        sl=[x for x in txt(r.get("sentiment_labels")).split("|") if x]
        company_badges="".join(chip(secmap.get(x,{"label":x}).get("label",x),"blue") for x in secids[:2])
        if len(secids)>2:
            company_badges+=chip(f"+{len(secids)-2} more","blue")
        badges="".join(chip(x,sentiment_kind(x)) for x in sl[:3])
        if predlab:
            badges+=chip(f"Predicted {predlab} · {pct01(conf)}",signal_kind(predlab))
        if not secids:
            topic,_,_=detect_story_topic(r)
            badges+=chip("No direct company match","blue")
            if topic:
                badges+=chip(topic,"neutral")
        st.markdown(
            f'<div class="card"><div class="story-source">{esc(source)}</div>'
            f'<div class="story-title">{esc(title)}</div><div>{company_badges}</div><div>{badges}</div>'
            f'<div class="why"><b>Why it matters</b><br>{esc(why(sl[0] if sl else "",predlab))}</div>'
            f'<div class="story-meta">{esc(d.strftime("%d %b %Y %H:%M") if pd.notna(d) else "")}</div>'
            f'{source_link(r.get("url"))}</div>',
            unsafe_allow_html=True,
        )
        cols=st.columns([1.2,1.2,2.6])
        with cols[0]:
            if st.button("Analyse story →",key=f"analyse_{news_id}_{i}",use_container_width=True):
                st.session_state.story_news_id=news_id
                st.session_state.story_security_id=secids[0] if secids else ""
                st.rerun()
        with cols[1]:
            quick_save_story(store,r,f"feed_save_{news_id}_{i}",secids[0] if len(secids)==1 else "")
        with cols[2]:
            if secids:
                choices={secmap.get(x,{"label":x}).get("label",x):x for x in secids}
                label=st.selectbox("Company target",list(choices),key=f"company_target_{news_id}_{i}",label_visibility="collapsed")
                quick_watch(store,choices[label],f"feed_company_{news_id}_{i}",label)
            else:
                st.caption("No direct company target. Open Story Analysis to explore topic-related Bursa companies.")


# =============================================================================
# WATCHLISTS
# =============================================================================
def page_watchlists(data,pred,start,end,store):
    hero("Intelligence Watchlists","Create named lists and track both Bursa companies and individual news stories, with priorities and personal notes.")
    lists=store.lists(); a,b,c=st.columns([2,1,1])
    with a:
        names=lists.name.astype(str).tolist(); name=st.selectbox("Watchlist",names,index=names.index(st.session_state.watchlist_name) if st.session_state.watchlist_name in names else 0); st.session_state.watchlist_name=name; wid=lists.loc[lists.name.eq(name),"watchlist_id"].iloc[0]
    with b:
        with st.popover("＋ New watchlist",use_container_width=True):
            nn=st.text_input("Name",key="new_wl_name"); nd=st.text_area("Description",height=70,key="new_wl_desc")
            if st.button("Create",type="primary",key="make_wl",use_container_width=True):
                ok,msg=store.create(nn,nd)
                if ok: st.session_state.watchlist_name=nn.strip(); st.rerun()
                else: st.error(msg)
    with c:
        row=lists[lists.watchlist_id.eq(wid)].iloc[0]
        with st.popover("⚙ Manage",use_container_width=True):
            rn=st.text_input("Name",txt(row["name"]),key=f"rn_{wid}"); rd=st.text_area("Description",txt(row.get("description")),height=70,key=f"rd_{wid}")
            if st.button("Save",key=f"save_{wid}",use_container_width=True):
                ok,msg=store.rename(wid,rn,rd)
                if ok: st.session_state.watchlist_name=rn.strip(); st.rerun()
                else: st.error(msg)
            confirm=st.checkbox("Confirm delete",key=f"delc_{wid}")
            if st.button("Delete list",disabled=not confirm,key=f"del_{wid}",use_container_width=True): store.delete(wid); st.session_state.watchlist_name=""; st.rerun()
    st.caption(txt(row.get("description")) or "No description.")

    items=store.items(wid); stories=store.news_items(wid); sec=data["securities_master"]; sent=data["news_company_sentiment_v2"]; price=data["news_price_reaction"]; secmap=security_lookup(sec)
    ids=items.security_id.astype(str).tolist() if not items.empty else []
    sr=filter_dates(sent,"_date",start,end); sw=sr[sr.security_id.astype(str).isin(ids)] if ids and not sr.empty else pd.DataFrame(); labels=sw.sentiment_label_v2.astype(str).str.upper() if not sw.empty and "sentiment_label_v2" in sw else pd.Series(dtype=str)
    changes=sum(bool(signal_change(s,pred)) for s in ids)
    cs=st.columns(4)
    with cs[0]:metric("Companies",len(ids),"Saved companies")
    with cs[1]:metric("Saved stories",len(stories),"News items")
    with cs[2]:metric("Company news",sw.news_id.nunique() if not sw.empty and "news_id" in sw else 0,f"{start:%d/%m} – {end:%d/%m}")
    with cs[3]:metric("Signal changes",changes,"Latest model signal changed")

    company_tab,story_tab=st.tabs(["📈 Companies","📰 Saved Stories"])
    with company_tab:
        if items.empty: st.info("No companies saved yet. Add a company from Company Intelligence, News Intelligence or Story Analysis.")
        else:
            if st.button("✓ Mark company activity as viewed",key=f"viewed_{wid}"): store.mark_viewed(wid); st.rerun()
            f1,f2,f3=st.columns(3)
            with f1:pf=st.selectbox("Priority",["All","HIGH","MEDIUM","NORMAL"],key=f"cpf_{wid}")
            with f2:sf=st.selectbox("Signal",["All","UP","DOWN","NEUTRAL","Changed only"],key=f"csf_{wid}")
            with f3:sort=st.selectbox("Sort",["Priority","Latest activity","Prediction confidence","Company name"],key=f"csort_{wid}")
            rows=[]
            for _,it in items.iterrows():
                sid=txt(it.security_id); meta=secmap.get(sid,{"company":sid,"ticker":"","sector":""}); sn=snapshot(sid,sent,pred,price)
                rows.append(dict(sid=sid,priority=txt(it.priority).upper() or "NORMAL",note=txt(it.note),last=txt(it.last_viewed_at),company=meta.get("company",sid),ticker=meta.get("ticker",""),sector=meta.get("sector",""),sentiment=sn["sentiment"],sconf=sn["sconf"],prediction=sn["prediction"],pconf=sn["pconf"],actual=sn["actual"],date=sn["date"],change=signal_change(sid,pred),new=new_activity(sid,txt(it.last_viewed_at),sent)))
            v=pd.DataFrame(rows)
            if pf!="All":v=v[v.priority.eq(pf)]
            if sf=="Changed only":v=v[v.change.astype(str).ne("")]
            elif sf!="All":v=v[v.prediction.eq(sf)]
            if sort=="Priority":v["rank"]=v.priority.map({"HIGH":0,"MEDIUM":1,"NORMAL":2});v=v.sort_values(["rank","company"])
            elif sort=="Latest activity":v=v.sort_values(["new","date"],ascending=[False,False])
            elif sort=="Prediction confidence":v=v.sort_values("pconf",ascending=False)
            else:v=v.sort_values("company")
            for _,r in v.iterrows():
                pri_cls={"HIGH":"priority-high","MEDIUM":"priority-medium","NORMAL":"priority-normal"}.get(r.priority,"priority-normal")
                badges=chip(r.ticker or r.sid,"blue")+chip(r.priority,"negative" if r.priority=="HIGH" else "neutral" if r.priority=="MEDIUM" else "blue")
                if r.sentiment:badges+=chip(f"Sentiment {r.sentiment} · {pct01(r.sconf)}",sentiment_kind(r.sentiment))
                if r.prediction:badges+=chip(f"Predicted {r.prediction} · {pct01(r.pconf)}",signal_kind(r.prediction))
                if r.new:badges+=chip(f"{int(r.new)} new","positive")
                if r.change:badges+=chip(f"Signal {r.change}","blue")
                note=f'<div class="why"><b>My note</b><br>{esc(r.note)}</div>' if r.note else ""
                st.markdown(f'<div class="card {pri_cls}"><div style="font-size:1.05rem;font-weight:850">{esc(r.company)}</div><div style="margin-top:7px">{badges}</div>{note}<div class="story-meta">{esc(r.sector)}'+(f' · Actual {esc(r.actual)}' if r.actual else '')+'</div></div>',unsafe_allow_html=True)
                x,y,z=st.columns(3)
                with x:
                    if st.button("View company",key=f"vc_{wid}_{r.sid}",use_container_width=True):st.session_state.selected_security=r.sid;st.session_state.page="📈 Company Intelligence";st.rerun()
                with y:
                    with st.popover("Edit",use_container_width=True):
                        npri=st.selectbox("Priority",["HIGH","MEDIUM","NORMAL"],index=["HIGH","MEDIUM","NORMAL"].index(r.priority),key=f"ep_{wid}_{r.sid}"); nn=st.text_area("Note",r.note,height=80,key=f"en_{wid}_{r.sid}")
                        if st.button("Save item",key=f"esi_{wid}_{r.sid}",use_container_width=True):store.update_item(wid,r.sid,npri,nn);st.rerun()
                with z:
                    if st.button("Remove",key=f"rm_{wid}_{r.sid}",use_container_width=True):store.remove(wid,r.sid);st.rerun()

    with story_tab:
        if stories.empty: st.info("No stories saved yet. Every news card can now be saved, including general market stories without a company target.")
        else:
            for _,r in stories.iterrows():
                sid=txt(r.get("security_id")); meta=secmap.get(sid,{"label":""}); badges=chip(txt(r.get("priority")) or "NORMAL","negative" if txt(r.get("priority"))=="HIGH" else "neutral" if txt(r.get("priority"))=="MEDIUM" else "blue")
                if meta.get("label"):badges+=chip(meta["label"],"blue")
                note=f'<div class="why"><b>My note</b><br>{esc(r.get("note"))}</div>' if txt(r.get("note")) else ""
                st.markdown(f'<div class="card"><div class="story-source">{esc(r.get("source"))}</div><div class="story-title">{esc(r.get("title"))}</div><div>{badges}</div>{note}{source_link(r.get("url"))}</div>',unsafe_allow_html=True)
                x,y,z=st.columns(3)
                with x:
                    if st.button("Analyse story →",key=f"saved_an_{wid}_{r.news_id}",use_container_width=True):st.session_state.story_news_id=txt(r.news_id);st.session_state.story_security_id=sid;st.session_state.page="📰 News Intelligence";st.rerun()
                with y:
                    with st.popover("Edit",use_container_width=True):
                        pri=txt(r.get("priority")) or "NORMAL"; npri=st.selectbox("Priority",["HIGH","MEDIUM","NORMAL"],index=["HIGH","MEDIUM","NORMAL"].index(pri),key=f"spri_{wid}_{r.news_id}"); note2=st.text_area("Note",txt(r.get("note")),height=80,key=f"snote_{wid}_{r.news_id}")
                        if st.button("Save story settings",key=f"ssave_{wid}_{r.news_id}"):store.update_news(wid,txt(r.news_id),npri,note2);st.rerun()
                with z:
                    if st.button("Remove story",key=f"srm_{wid}_{r.news_id}",use_container_width=True):store.remove_news(wid,txt(r.news_id));st.rerun()


# =============================================================================
# PREDICTION MONITOR
# =============================================================================
def page_predictions(data,pred,start,end,store):
    hero("Prediction Monitor","Review locked-model signals, the three class probabilities, outcome maturity and actual Stage05 reaction when the t0+t1+t2 window is complete.")
    if pred.empty:st.info("No prediction feed available.");return
    v=filter_dates(pred,"_date",start,end); secmap=security_lookup(data["securities_master"])
    a,b,c,d=st.columns([2,1,1,1])
    with a:q=st.text_input("Search",placeholder="company, ticker or headline")
    with b:sig=st.selectbox("Signal",["All","UP","DOWN","NEUTRAL"])
    with c:out=st.selectbox("Outcome",["All","Awaiting outcome","Completed"])
    with d:cf=st.selectbox("Confidence",["Any","≥ 40%","≥ 50%","≥ 60%"])
    v=search_df(v,q)
    if sig!="All" and "prediction" in v:v=v[v.prediction.astype(str).eq(sig)]
    if out!="All" and "outcome_status" in v:v=v[v.outcome_status.astype(str).eq(out)]
    th={"Any":0,"≥ 40%":.4,"≥ 50%":.5,"≥ 60%":.6}[cf]
    if th and "prediction_confidence" in v:v=v[pd.to_numeric(v.prediction_confidence,errors="coerce")>=th]
    cs=st.columns(4)
    with cs[0]:metric("Signals",len(v),"Filtered view")
    with cs[1]:metric("UP",v.prediction.astype(str).eq("UP").sum() if "prediction" in v else 0,"▲ Up class")
    with cs[2]:metric("DOWN",v.prediction.astype(str).eq("DOWN").sum() if "prediction" in v else 0,"▼ Down class")
    with cs[3]:metric("Awaiting",v.outcome_status.astype(str).eq("Awaiting outcome").sum() if "outcome_status" in v else 0,"Ground truth not mature")
    st.markdown('<div class="card"><div class="card-title">How the percentage is calculated</div><div class="card-sub">The locked ExtraTrees model outputs three relative class probabilities: UP, NEUTRAL and DOWN. The highest probability becomes the prediction. The percentage is model classification confidence, not a guaranteed probability of future return. Actual outcome is evaluated separately by Stage05 using market-adjusted AR/CAR after event day + the next two trading sessions (t0+t1+t2).</div></div>',unsafe_allow_html=True)
    for i,(_,r) in enumerate(v.sort_values("_date",ascending=False).head(100).iterrows()):
        pr=txt(r.get("prediction")); ac=txt(r.get("actual_label")); conf=num(r.get("prediction_confidence")); title=txt(r.get("title")); sid=txt(r.get("security_id")); meta=secmap.get(sid,{"company":txt(r.get("company_name")) or sid,"ticker":txt(r.get("yahoo_ticker")) or txt(r.get("stock_code")),"label":sid}); company=meta.get("company",sid);ticker=meta.get("ticker",""); status=txt(r.get("outcome_status")); badges=chip(f"Predicted { {'UP':'▲ UP','DOWN':'▼ DOWN','NEUTRAL':'● NEUTRAL'}.get(pr,pr) } · {pct01(conf)}",signal_kind(pr))
        if ac:badges+=chip(f"Actual {ac}",signal_kind(ac))+chip("✓ Correct" if ac==pr else "Outcome differed","positive" if ac==pr else "negative")
        else:badges+=chip(status or "Awaiting outcome","blue")
        st.markdown(f'<div class="card"><div class="story-source">{esc(company)}{(" · "+esc(ticker)) if ticker else ""}</div><div class="story-title">{esc(title or company or "Model signal")}</div><div>{badges}</div>{probability_html(r)}<div class="why"><b>Outcome window</b><br>{esc(outcome_note(r))}</div></div>',unsafe_allow_html=True)
        if txt(r.get("news_id")):
            if st.button("Analyse the underlying story →",key=f"pred_story_{i}_{r.get('news_id')}"):
                st.session_state.story_news_id=txt(r.get("news_id"));st.session_state.story_security_id=sid;st.session_state.page="📰 News Intelligence";st.rerun()


# =============================================================================
# MODEL EVALUATION
# =============================================================================
def page_evaluation():
    hero("Model Evaluation","Official revised protocol: model development and lock on 2025 only, then one-shot out-of-time evaluation on unseen 2026 data.")
    a=load_json(AUDIT_06A); t=load_json(AUDIT_06T)
    sm=a.get("selected_metrics",{}); tm=t.get("model_metrics",{})
    vf=float(sm.get("mean_weighted_macro_f1",.3931)); vb=float(sm.get("mean_balanced_accuracy",.4351)); vu=float(sm.get("mean_UP_recall",.2487)); vd=float(sm.get("mean_DOWN_recall",.3507)); vn=float(sm.get("mean_NEUTRAL_recall",.7060))
    tf=float(tm.get("gt_weighted_macro_f1",.3708)); tb=float(tm.get("gt_weighted_balanced_accuracy",.3907)); tu=float(tm.get("UP_recall",.2384)); td=float(tm.get("DOWN_recall",.2138)); tn=float(tm.get("NEUTRAL_recall",.7200)); base=float(t.get("majority_baseline",{}).get("gt_weighted_macro_f1",.3009))
    cs=st.columns(4)
    with cs[0]:metric("Final model","ExtraTrees EXP1","Locked after 2025 development")
    with cs[1]:metric("2025 validation F1",f"{vf:.4f}","GT-weighted Macro-F1")
    with cs[2]:metric("2026 test F1",f"{tf:.4f}","One-shot out-of-time")
    with cs[3]:metric("Majority baseline",f"{base:.4f}","Always predict NEUTRAL")
    st.markdown(f'<div class="card"><div class="card-title">What the result means</div><div class="card-sub">Performance decreased from {vf:.4f} in 2025 rolling validation to {tf:.4f} on unseen 2026 data, but remained above the majority baseline of {base:.4f}. Directional UP/DOWN detection is limited, so the correct description is moderate predictive performance rather than high accuracy.</div></div>',unsafe_allow_html=True)
    comp=pd.DataFrame({"Metric":["Weighted Macro-F1","Balanced Accuracy","UP Recall","DOWN Recall","NEUTRAL Recall"],"2025 Validation":[vf,vb,vu,vd,vn],"2026 Test":[tf,tb,tu,td,tn]})
    fig=go.Figure();fig.add_bar(name="2025 Validation",x=comp.Metric,y=comp["2025 Validation"]);fig.add_bar(name="2026 Test",x=comp.Metric,y=comp["2026 Test"]);fig.add_hline(y=base,line_dash="dash",annotation_text=f"Baseline {base:.3f}");fig.update_layout(barmode="group",height=400,yaxis=dict(range=[0,1]),margin=dict(l=10,r=10,t=20,b=80));apply_plotly_theme(fig);st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
    stages=[("06A · Baseline selection",f"ExtraTrees EXP1 selected; GT-weighted Macro-F1 {vf:.4f}."),("06B · Single-metric enhancement","Macro-F1 improved but UP/DOWN recall deteriorated; not accepted as final."),("06C · Direction-balanced search","70 configurations tested; none satisfied complete directional constraints; baseline retained."),("06D · Final bounded experiment","XGBoost and ET/LR ensembles tested; no candidate met the predeclared adoption rule. 2025 tuning stopped."),("06T · 2026 one-shot test",f"Final GT-weighted Macro-F1 {tf:.4f}; no post-test tuning permitted.")]
    st.markdown('<div class="card"><div class="card-title">Development trail</div>',unsafe_allow_html=True)
    for title,body in stages:st.markdown(f'<div class="card"><b>{esc(title)}</b><div class="story-meta">{esc(body)}</div></div>',unsafe_allow_html=True)
    st.markdown('</div>',unsafe_allow_html=True)


# =============================================================================
# SYSTEM
# =============================================================================
def read_refresh_status():
    candidates=[]
    for path in [DAILY_STATUS, DAILY_STATUS_FALLBACK]:
        state=load_json(path)
        if state:
            stamp=txt(state.get("updated_at")) or txt(state.get("finished_at")) or txt(state.get("started_at"))
            candidates.append((stamp,state))
    if not candidates:
        return {}
    candidates.sort(key=lambda x:x[0])
    return candidates[-1][1]


def windows_task_details():
    if os.name != "nt": return False,"Windows Task Scheduler is unavailable on this operating system."
    try:
        r=subprocess.run(["schtasks","/Query","/TN",WINDOWS_TASK_NAME,"/FO","LIST","/V"],capture_output=True,text=True,timeout=10)
        return r.returncode==0, (r.stdout if r.returncode==0 else r.stderr or r.stdout)
    except Exception as e:return False,str(e)


def install_windows_task(run_time):
    if os.name!="nt":return False,"Automatic installation is supported on Windows only."
    if not DAILY_RUNNER.exists():return False,f"Missing {DAILY_RUNNER.name}. Place it beside the Streamlit app first."
    stime=run_time.strftime("%H:%M")
    action=f'"{sys.executable}" "{DAILY_RUNNER}"'
    try:
        r=subprocess.run(["schtasks","/Create","/SC","DAILY","/ST",stime,"/TN",WINDOWS_TASK_NAME,"/TR",action,"/F"],capture_output=True,text=True,timeout=20)
        return r.returncode==0,(r.stdout or r.stderr).strip()
    except Exception as e:return False,str(e)


def remove_windows_task():
    if os.name!="nt":return False,"Windows only."
    try:
        r=subprocess.run(["schtasks","/Delete","/TN",WINDOWS_TASK_NAME,"/F"],capture_output=True,text=True,timeout=20)
        return r.returncode==0,(r.stdout or r.stderr).strip()
    except Exception as e:return False,str(e)


REFRESH_REQUIRED_FILES = [
    "news_collection_pipeline_v3.py",
    "news_grouping_pipeline_v3.py",
    "stage02_daily_fast_resume_v2.py",
    "news_stock_matching_pipeline_v4_7_1_verified_historical_reference_fix.py",
    "company_sentiment_pipeline_v2.py",
    "stage04_daily_fast_cached_sentiment_v1.py",
    "sentiment_v2_sqlite_sync.py",
    "price_reaction_pipeline_v1_4.py",
    "stage05_daily_fast_cached_v2_1.py",
]


def _refresh_lock_pid(lock_path):
    try:
        for line in lock_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("pid="):
                return int(line.split("=",1)[1].strip())
    except Exception:
        pass
    return None


def _pid_is_running(pid):
    if not pid:
        return False
    try:
        if os.name == "nt":
            r=subprocess.run(
                ["tasklist","/FI",f"PID eq {pid}","/FO","CSV","/NH"],
                capture_output=True,text=True,timeout=5
            )
            out=(r.stdout or "").strip()
            return r.returncode==0 and out and "No tasks are running" not in out and f'"{pid}"' in out
        os.kill(pid,0)
        return True
    except Exception:
        return False


def _clear_dead_lock(lock):
    if not lock.exists():
        return True
    pid=_refresh_lock_pid(lock)
    if pid and _pid_is_running(pid):
        return False
    try:
        lock.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _normalize_refresh_state():
    """Remove stale locks and prevent dead runs from displaying as RUNNING."""
    _clear_dead_lock(LEGACY_REFRESH_LOCK)
    new_lock_clear=_clear_dead_lock(REFRESH_LOCK)

    state=read_refresh_status()
    if txt(state.get("status")).upper()=="RUNNING":
        pid=_refresh_lock_pid(REFRESH_LOCK) if REFRESH_LOCK.exists() else None
        alive=bool(pid and _pid_is_running(pid))
        if not alive:
            state["status"]="INTERRUPTED"
            state["current_stage"]="Previous refresh interrupted"
            state["finished_at"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
            state["error"]="Previous refresh process is no longer running."
            try:
                DAILY_STATUS.parent.mkdir(parents=True,exist_ok=True)
                tmp=DAILY_STATUS.with_suffix(".tmp")
                tmp.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
                tmp.replace(DAILY_STATUS)
            except Exception:
                pass
    return state


def refresh_preflight():
    issues=[]
    if not DAILY_RUNNER.exists():
        issues.append(f"Missing refresh runner: {DAILY_RUNNER.name}")
    missing=[name for name in REFRESH_REQUIRED_FILES if not (ROOT/name).exists()]
    if missing:
        issues.append("Missing production pipeline file(s): " + ", ".join(missing))

    # Clear dead locks from both old and current runner generations.
    _clear_dead_lock(LEGACY_REFRESH_LOCK)
    _clear_dead_lock(REFRESH_LOCK)

    for lock,label in [(LEGACY_REFRESH_LOCK,"previous"),(REFRESH_LOCK,"current")]:
        if lock.exists():
            pid=_refresh_lock_pid(lock)
            if pid and _pid_is_running(pid):
                issues.append(f"A {label} refresh is still running (PID {pid}).")
            else:
                issues.append(f"A {label} refresh lock could not be cleared.")
    return issues

def start_manual_refresh():
    issues=refresh_preflight()
    if issues:
        return False,"Refresh was not started. " + " ".join(issues)
    try:
        audit_dir=ROOT/"data"/"audit"
        audit_dir.mkdir(parents=True,exist_ok=True)
        kwargs={"cwd":str(ROOT),"stdout":subprocess.DEVNULL,"stderr":subprocess.DEVNULL}
        if os.name=="nt":
            kwargs["creationflags"]=getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0)
        proc=subprocess.Popen([sys.executable,str(DAILY_RUNNER),"--trigger","manual"],**kwargs)
        # Verify that the child did not fail immediately. The runner itself writes
        # stage-by-stage status and the detailed production log.
        pytime.sleep(0.8)
        rc=proc.poll()
        if rc is not None and rc != 0:
            state=read_refresh_status()
            err=txt(state.get("error")) or f"refresh runner exited immediately with code {rc}"
            return False,f"Refresh failed to start: {err}. Check {DAILY_LOG.name}."
        return True,f"Production refresh started (PID {proc.pid}). Press Check status to follow the live stage."
    except Exception as e:
        return False,f"Unable to start refresh: {e}"



REFRESH_STAGE_ORDER = [
    "01 News Collection",
    "02 Fast Resumable Story Grouping",
    "03 Bursa Company Matching v4.7.1",
    "04 Fast Cached Target-Specific Sentiment v2",
    "05 SQLite Sentiment Sync",
    "06 Fast Cached Market Reaction v1.4",
]


def _refresh_stage_snapshot():
    state = _normalize_refresh_state()
    stages = state.get("stages", []) or []
    stage_map = {txt(s.get("name")): txt(s.get("status")).upper() for s in stages}
    current = txt(state.get("current_stage"))
    overall = (txt(state.get("status")) or "READY").upper()
    completed = sum(1 for name in REFRESH_STAGE_ORDER if stage_map.get(name) in {"SUCCESS","CARRIED_FORWARD"})
    return state, stage_map, current, overall, completed


def _render_live_refresh_status():
    state, stage_map, current, overall, completed = _refresh_stage_snapshot()

    # Overall progress
    if overall == "RUNNING":
        progress = min(max(completed / len(REFRESH_STAGE_ORDER), 0.0), 1.0)
        st.progress(progress, text=f"Refresh progress: {completed}/{len(REFRESH_STAGE_ORDER)} completed")
        if current:
            st.info(f"Currently processing: {current}")
    elif overall == "SUCCESS":
        st.progress(1.0, text="Refresh complete")
        st.success("Latest intelligence refresh completed successfully.")
    elif overall == "FAILED":
        st.error("The latest refresh failed. The app continues using the last available data.")
    elif overall == "INTERRUPTED":
        st.warning("The previous refresh was interrupted. It is safe to start a new refresh.")
    else:
        st.caption("No refresh is currently running.")

    # User-friendly stage checklist
    cols = st.columns(3)
    for i, name in enumerate(REFRESH_STAGE_ORDER):
        status = stage_map.get(name, "PENDING")
        if status == "SUCCESS":
            icon, label = "✅", "Completed"
        elif status == "CARRIED_FORWARD":
            icon, label = "✅", "Previously completed"
        elif status == "RUNNING" or name == current:
            icon, label = "🔄", "Running"
        elif status == "FAILED":
            icon, label = "❌", "Failed"
        else:
            icon, label = "⏳", "Waiting"

        short_name = (
            name.replace("01 ", "")
                .replace("02 ", "")
                .replace("03 ", "")
                .replace("04 ", "")
                .replace("05 ", "")
                .replace(" v4.7.1", "")
                .replace(" v1.4", "")
        )
        with cols[i % 3]:
            st.markdown(
                f'<div class="metric" style="min-height:92px;padding:12px 14px">'
                f'<div class="metric-label">{icon} {esc(short_name)}</div>'
                f'<div class="metric-note" style="margin-top:10px">{esc(label)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    if overall == "RUNNING":
        st.caption("This status updates automatically every few seconds. You can continue using other pages while the refresh runs.")


if hasattr(st, "fragment"):
    live_refresh_status = st.fragment(run_every="5s")(_render_live_refresh_status)
else:
    live_refresh_status = _render_live_refresh_status


def page_system(db,data,pred):
    hero(
        "System & Pipeline",
        "Refresh the latest market intelligence and check whether the system is ready. "
        "Detailed technical logs are hidden from normal users."
    )

    status=_normalize_refresh_state()
    preflight_issues=refresh_preflight()

    latest_dates=[]
    for name in ["articles","news_company_sentiment_v2","news_price_reaction"]:
        df=data.get(name,pd.DataFrame())
        if not df.empty and "_date" in df and df._date.notna().any():
            latest_dates.append(df._date.max())
    latest=max(latest_dates,default=pd.NaT)

    scheduled,_=windows_task_details()

    # Simple user-facing status.
    status_name=(txt(status.get("status")) or "READY").upper()
    current_stage=txt(status.get("current_stage"))
    completed_stages=sum(
        1 for s in status.get("stages",[])
        if txt(s.get("status")).upper()=="SUCCESS"
    )
    total_stages=6

    cs=st.columns(4)
    with cs[0]:
        metric("System status",
               "Refreshing" if status_name=="RUNNING" else
               "Ready" if status_name in {"READY","SUCCESS"} else status_name.title(),
               current_stage if status_name=="RUNNING" else "Latest stable data remains available")
    with cs[1]:
        metric("Refresh progress",
               f"{completed_stages}/{total_stages}" if status_name=="RUNNING" else "—",
               "Background pipeline")
    with cs[2]:
        metric("Latest data",
               latest.strftime("%d %b %Y %H:%M") if pd.notna(latest) else "—",
               "Newest analytical record")
    with cs[3]:
        metric("Daily schedule",
               "Enabled" if scheduled else "Not installed",
               "Automatic daily update")

    st.markdown(
        '<div class="card"><div class="card-title">Intelligence Refresh</div>'
        '<div class="card-sub">The refresh runs in the background. You can continue using the dashboard while new data is processed.</div>',
        unsafe_allow_html=True
    )

    if preflight_issues and status_name!="RUNNING":
        st.warning("Refresh unavailable: " + " ".join(preflight_issues))

    live_refresh_status()

    c1,c2=st.columns(2)
    with c1:
        if st.button("🚀 Refresh intelligence now",type="primary",use_container_width=True,key="sys_refresh_v1134"):
            ok,msg=start_manual_refresh()
            if ok:
                st.success("Refresh started in the background.")
                pytime.sleep(.4)
                st.rerun()
            else:
                st.error(msg)
    with c2:
        if st.button("↻ Check refresh status",use_container_width=True,key="sys_status_v1134"):
            st.rerun()

    st.markdown('</div>',unsafe_allow_html=True)

    st.markdown(
        '<div class="card"><div class="card-title">Automatic Daily Update</div>'
        '<div class="card-sub">Optional: let Windows run the same optimized refresh automatically each day.</div>',
        unsafe_allow_html=True
    )
    c1,c2,c3=st.columns([1,1,1])
    with c1:
        run_time=st.time_input("Daily time",value=dt_time(7,30),step=1800,key="schedule_time_v1134")
    with c2:
        if st.button("Install / update daily task",use_container_width=True,key="install_task_v1134"):
            ok,msg=install_windows_task(run_time)
            if ok:
                st.success("Daily refresh task installed.")
            else:
                st.error(msg)
    with c3:
        if st.button("Remove daily task",use_container_width=True,key="remove_task_v1134"):
            ok,msg=remove_windows_task()
            if ok:
                st.success("Daily refresh task removed.")
            else:
                st.error(msg)
    st.markdown('</div>',unsafe_allow_html=True)

    # Technical information should never flood the normal user interface.
    if st.session_state.expert_mode:
        with st.expander("🛠 Technical pipeline details",expanded=False):
            st.caption(
                "01 Collection → 02 Fast Resumable Grouping → 03 Matching v4.7.1 → "
                "04 Fast Cached Sentiment v2 → 05 SQLite Sync → 06 Fast Cached Market Reaction v1.4. "
                "The locked ExtraTrees model is not retrained."
            )
            stages=status.get("stages",[])
            if stages:
                tech=pd.DataFrame(stages)
                keep=[c for c in ["name","status","started_at","finished_at","return_code"] if c in tech.columns]
                st.dataframe(tech[keep],use_container_width=True,hide_index=True)
            if status.get("error"):
                st.error(status["error"])

            rows=[]
            for name in ["articles","grouped_effective","news_company_sentiment_v2","news_price_reaction","securities_master"]:
                df=data.get(name,pd.DataFrame())
                rows.append({
                    "Component":name,
                    "Rows":len(df),
                    "Status":"Available" if not df.empty else "Missing / empty"
                })
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            if DAILY_LOG.exists():
                st.caption(f"Technical log: {DAILY_LOG}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    init_state()
    store=WatchlistStore(USER_DB)
    db,data=load_data()
    if db is None:
        hero("Malaysia Stock Intelligence","App is ready, but the project database was not found.")
        st.error("Expected data/database/stock_intelligence.db or data/database/streamlit_dev.db relative to this file.")
        return
    model_version = FINAL_MODEL.stat().st_mtime_ns if FINAL_MODEL.exists() else 0
    fallback_version = FINAL_PREDICTIONS.stat().st_mtime_ns if FINAL_PREDICTIONS.exists() else 0
    prediction_cache_key = f"{data.get('_db_cache_key','')}|model={model_version}|fallback={fallback_version}"
    pred=build_prediction_feed(prediction_cache_key,data["news_company_sentiment_v2"],data["news_price_reaction"])
    start,end=sidebar(data,pred); theme_css(st.session_state.theme)
    page=st.session_state.page
    if page==PAGES[0]:page_dashboard(data,pred,start,end,store)
    elif page==PAGES[1]:page_company(data,pred,start,end,store)
    elif page==PAGES[2]:page_news(data,pred,start,end,store)
    elif page==PAGES[3]:page_watchlists(data,pred,start,end,store)
    elif page==PAGES[4]:page_predictions(data,pred,start,end,store)
    elif page==PAGES[5]:page_evaluation()
    else:page_system(db,data,pred)


if __name__=="__main__":
    main()
