
"""
03B–03E — News-to-Bursa Multi-Company Target Matching v4.6.8
====================================================
Key corrections over v4.2 (v4.7.1 adds verified historical-company resolution and recall validation):
- Removes publisher/source suffixes before company matching.
- Generic/ambiguous aliases cannot become high-confidence matches by themselves.
- High-confidence matches require complete company metadata.
- One final direct row per news_id + security_id.
- Exact-duplicate groups can inherit company identity for consistency, but inherited
  rows are NOT used as sentiment evidence.
- Same-story/update groups are reconciled at group level without blindly copying
  companies into every article.
- 04 sentiment and 05 price-linkage gates are explicit.
- Structural and matching-quality validation are separate.
- v4.6.7 removed person-name/exchange-venue collisions from identity matching and added ordinary-word short-name guards.
- v4.6.8 fixes Bursa corporate-vs-market context ordering, prevents duplicated title/sentence regex cross-matches, and blocks observed APEX/ALAM/PHARMA identity collisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = "4.7.1"

OUTPUT_FILENAMES = {
    "news_company_matches": "news_company_matches.csv",
    "news_stock_mapping": "news_stock_mapping.csv",
    "group_company_mapping": "group_company_mapping.csv",
    "company_match_review": "company_match_review.csv",
    "unmatched_company_entities": "unmatched_company_entities.csv",
    "stock_matching_evaluation_sample": "stock_matching_evaluation_sample.csv",
    "company_subject_review": "company_subject_review.csv",
    "duplicate_consistency_report": "duplicate_consistency_report.csv",
    "stock_list_coverage_report": "stock_list_coverage_report.csv",
}

PUBLISHER_PATTERNS = {
    "The Star Business": [
        r"\s*[-|–—]\s*The Star(?:\s+Business)?\s*$",
        r"\s*\bThe Star(?:\s+Business)?\s*$",
    ],
    "The Edge Malaysia": [
        r"\s*[-|–—]\s*The Edge(?:\s+Malaysia)?\s*$",
        r"\s*\bThe Edge(?:\s+Malaysia)?\s*$",
    ],
    "Bernama Business": [
        r"\s*[-|–—]\s*Bernama(?:\s+Business)?\s*$",
        r"\s*\bBernama(?:\s+Business)?\s*$",
    ],
}

PUBLISHER_ALIAS_BLOCKLIST = {
    "The Star Business": {"STAR", "THE STAR", "STAR BUSINESS", "THE STAR BUSINESS"},
    "The Edge Malaysia": {"EDGE", "THE EDGE", "EDGE MALAYSIA", "THE EDGE MALAYSIA"},
    "Bernama Business": {"BERNAMA", "BERNAMA BUSINESS"},
}

# Terms that are common English words, publishers, finance abbreviations or general
# business concepts. A single hit can never be CONFIRMED/STRONG.
GENERIC_ALIAS_TERMS = {
    "STAR", "EDGE", "BERNAMA",
    "AIR", "POWER", "REVENUE", "TIME", "FOCUS", "PRESS", "CARE", "CAPITAL",
    "MEDIA", "VISION", "TOP", "UNITED", "FRONTIER", "GROUP", "HOLDINGS",
    "GLOBAL", "PUBLIC", "ALLIANCE", "ADVANCE", "SUCCESS", "SOLUTION", "SOLUTIONS",
    "TECH", "TECHNOLOGY", "ENERGY", "RESOURCES", "INDUSTRIES", "INDUSTRY",
    "PROPERTY", "PROPERTIES", "CONSTRUCTION", "SERVICES", "SYSTEM", "SYSTEMS",
    "NETWORK", "NETWORKS", "BANK", "PLANTATION", "PLANTATIONS", "STEEL",
    "DPS", "EPS", "PE", "ROE", "NTA", "IPO", "ETF", "REIT", "NAV", "PAT",
    "SMART", "SOLID", "CLOUD", "TAKAFUL", "KLCC", "MARKET", "TRUST",
    "HEALTH", "WORLD", "FIRST", "MASTER", "COUNTRY", "ASIA", "MALAYSIAN", "PARADIGM",
    # v4.6.7 observed short-name collisions with ordinary English words.
    "SIGN", "QUALITY", "PEOPLE", "FAST", "BRIGHT", "PHARMA",
}

COMPANY_CONTEXT_TERMS = {
    "berhad", "bhd", "company", "group", "holdings", "corp", "corporation",
    "stock", "shares", "counter", "bursa", "listed", "listing", "ticker",
    "contract", "profit", "revenue", "acquisition", "stake", "dividend",
}

ROLE_PATTERNS = [
    ("ACQUIRER", re.compile(r"\b(acquires?|buys?|takes over|purchases?)\b", re.I)),
    ("ACQUISITION_TARGET", re.compile(r"\b(acquired by|bought by|taken over by)\b", re.I)),
    ("CONTRACT_RECIPIENT", re.compile(r"\b(wins?|secures?|bags?|awarded)\b.{0,45}\bcontract\b", re.I)),
    ("SELLER", re.compile(r"\b(sells?|disposes?|divests?)\b", re.I)),
    ("PARTNER", re.compile(r"\b(partners?|joint venture|collaborates?|teams up)\b", re.I)),
    ("IPO_ISSUER", re.compile(r"\b(ipo|initial public offering|listing|debut)\b", re.I)),
    ("EARNINGS_SUBJECT", re.compile(r"\b(profit|earnings|revenue|loss|results|dividend)\b", re.I)),
]


STOCK_LIST_HEADLINE_PATTERNS = [
    r"^trading ideas?\s*[:,\-]",
    r"^insider moves?\s*[:,\-]",
    r"^stocks? with momentum(?:\s+on\s+[^:]+)?\s*[:\-]",
    r"^stocks? to watch(?:\s+on\s+[^:]+)?\s*[:,\-]",
    r"^stock picks?\s*[:,\-]",
    r"^technical (?:tracker|view|picks?)\s*[:,\-]",
    r"^broker (?:calls?|picks?)\s*[:,\-]",
]

STOCK_LIST_EVENT_VERBS = {
    "acquires", "acquire", "buys", "buy", "sells", "sell", "wins", "win",
    "bags", "bag", "secures", "secure", "reports", "report", "posts", "post",
    "declares", "declare", "launches", "launch", "plans", "plan", "expects",
    "expect", "raises", "raise", "cuts", "cut", "falls", "fall", "rises", "rise",
}


def looks_like_bare_stock_list(title: str) -> bool:
    """Detect list-style market headlines even when no 'Trading ideas:' prefix exists."""
    clean = normalize_space(title)

    # Regional ASEAN roundup headlines list countries, not Bursa stocks.
    # Example:
    # "Top News Headlines In Philippines, Singapore, Indonesia, ... – ASEAN"
    if re.search(r"^\s*top news headlines(?:\s+in)?\b.*\bASEAN\s*$", clean, re.I):
    	return False

    if clean.count(",") < 4:
        return False

    segments = [normalize_space(x) for x in clean.split(",") if normalize_space(x)]
    if len(segments) < 5:
        return False

    # A list headline usually consists mostly of short name fragments rather than prose.
    short_segments = sum(len(segment) <= 42 for segment in segments)
    if short_segments / max(len(segments), 1) < 0.70:
        return False

    words = set(normalize_text(clean).lower().split())
    verb_hits = words & STOCK_LIST_EVENT_VERBS

    # Very long lists are accepted even if one token happens to resemble a verb.
    if verb_hits and len(segments) < 8:
        return False

    return True

DERIVATIVE_CONTEXT_PATTERNS = [
    r"\bcall warrants?\b",
    r"\bstructured warrants?\b",
    r"\bput warrants?\b",
    r"\bmarket watch\b",
    r"\bCW\b",
    r"\bPW\b",
    r"\b(?:BURSA|KLSE)[-\s]?[A-Z0-9]{2,}\b.*\bwarrant\b",
]

MARKET_REFERENCE_TERMS = {
    "klci", "index", "market", "stocks", "shares", "midday", "open", "opens",
    "close", "closes", "higher", "lower", "gainers", "losers", "regional",
    "trading", "net buying", "net selling", "foreign investors", "institutions",
    "rally", "decline", "declines", "winning streak", "market breadth", "turnover",
    # Market-movement language frequently used with "Bursa" as the Malaysian market.
    "slip", "slips", "slipped", "fall", "falls", "fell", "drop", "drops", "dropped",
    "retreat", "retreats", "dip", "dips", "rise", "rises", "rose", "gain", "gains",
    "advance", "advances", "rebound", "rebounds", "surge", "surges", "jump", "jumps",
    "plunge", "plunges", "weaker", "firmer", "flat", "mixed", "sees lift", "lift",
    "tech relief", "risk-off", "risk on",
    "end", "ends", "ended", "finish", "finishes", "finished", "settle", "settles", "settled",
}

BURSA_CORPORATE_TERMS = {
    "profit", "revenue", "earnings", "results", "dividend", "quarter", "1h", "1q",
    "2q", "3q", "4q", "fy", "financial year", "net profit", "ipo market cap target",
    "fees", "acquisition", "stake", "board", "operating profit", "annual report",
}

ANALYST_SUFFIX_TERMS = (
    "research", "investment bank", "investment", "ib", "securities", "analyst"
)

ANALYST_ATTRIBUTION_TERMS = (
    "says", "said", "according to", "research", "analyst", "expects", "sees",
    "believes", "reckons", "notes", "view", "target price", "tp"
)

TARGET_ROLE_PRIORITY = {
    "PRIMARY_SUBJECT": 100,
    "LISTED_SUBJECT": 95,
    "TRANSACTION_PARTICIPANT": 90,
    "EVENT_SUBJECT": 85,
    "SECONDARY_EVENT_SUBJECT": 75,
    "MENTION_ONLY": 20,
    "ANALYST_SOURCE": 10,
    "MARKET_REFERENCE": 5,
    "DERIVATIVE_REFERENCE": 0,
    "PERSON_REFERENCE": 0,
}


@dataclass
class MatchingConfig:
    project_root: Path | str = Path(".")
    input_path: Optional[Path | str] = None
    include_related_articles: bool = True
    confirmed_threshold: float = 0.94
    strong_threshold: float = 0.84
    review_threshold: float = 0.64
    force_rebuild: bool = True
    evaluation_sample_size: int = 50
    save_database: bool = True

    def root(self) -> Path:
        return Path(self.project_root).resolve()

    @property
    def data_dir(self) -> Path:
        return self.root() / "data"

    @property
    def master_dir(self) -> Path:
        return self.data_dir / "master"

    @property
    def latest_dir(self) -> Path:
        return self.data_dir / "latest"

    @property
    def archive_dir(self) -> Path:
        return self.data_dir / "archive"

    @property
    def database_dir(self) -> Path:
        return self.data_dir / "database"

    @property
    def db_path(self) -> Path:
        return self.database_dir / "stock_intelligence.db"

    @property
    def security_master_path(self) -> Path:
        return self.master_dir / "bursa_security_master.csv"

    @property
    def alias_master_path(self) -> Path:
        return self.master_dir / "company_alias_master.csv"

    @property
    def grouped_master_path(self) -> Path:
        return self.master_dir / "grouped_news_master.csv"

    @property
    def grouped_latest_path(self) -> Path:
        return self.latest_dir / "grouped_news.csv"

    @property
    def matches_master_path(self) -> Path:
        return self.master_dir / "news_company_matches_master.csv"

    @property
    def schema_path(self) -> Path:
        return self.master_dir / "stock_matching_schema.json"


def utc_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S%z")


def stable_hash(value: object, length: int = 18) -> str:
    return hashlib.sha1(
        str(value or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:length].upper()


def is_missing_like(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    return str(value).strip().lower() in {"", "nan", "nat", "none", "null", "<na>"}


def normalize_space(value: object) -> str:
    if is_missing_like(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def has_usable_text(value: object, min_len: int = 1) -> bool:
    return len(normalize_space(value)) >= min_len


def normalize_text(value: object) -> str:
    """Canonical text for alias lookup.

    Ampersands are normalized to AND so F&N / E&O can align with the alias master.
    Raw text is still retained for exact-case acronym checks.
    """
    text = str(value or "").replace("’", "'")
    text = text.replace("&", " AND ")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^A-Za-z0-9$%.'\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def norm_upper(value: object) -> str:
    return normalize_text(value).upper()


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str)
    except Exception:
        return pd.read_excel(path, dtype=str)


def strip_publisher(value: object, source: str) -> str:
    text = normalize_space(value)
    for pattern in PUBLISHER_PATTERNS.get(source, []):
        text = re.sub(pattern, "", text, flags=re.I).strip()
    return text


def split_sentences(title: str, summary: str, source: str) -> List[str]:
    title = strip_publisher(title, source)
    summary = strip_publisher(summary, source)
    combined = f"{title}. {summary}".strip()
    parts = re.split(r"(?<=[.!?])\s+|\s*;\s*", combined)
    return [p.strip(" .") for p in parts if p.strip(" .")] or [combined]


def context_window(sentences: List[str], idx: int) -> str:
    return " ".join(sentences[max(0, idx - 1): min(len(sentences), idx + 2)])


def alias_regex_pattern(alias: str) -> str:
    """Regex for a normalized alias against raw news text.

    - normalized AND matches either '&' or the word 'and';
    - long single-token aliases tolerate optional hyphens (ECOSHOP -> ECO-SHOP).
    """
    alias = str(alias or "").strip()
    if not alias:
        return r"(?!)"

    if " AND " in alias:
        parts = [re.escape(p) for p in alias.split(" AND ")]
        core = r"(?:\s*&\s*|\s+AND\s+)".join(parts)
    elif " " not in alias and "-" not in alias and len(alias) >= 5 and alias.isalnum():
        core = r"[-\s]*".join(re.escape(ch) for ch in alias)
    else:
        core = re.escape(alias).replace(r"\ ", r"[\s\-]+")

    return rf"(?<![A-Z0-9]){core}(?![A-Z0-9])"


def boundary_hit(sentence: str, alias: str) -> bool:
    return bool(re.search(alias_regex_pattern(alias), sentence.upper(), re.I))

def exact_case_hit(sentence: str, alias: str) -> bool:
    alias = str(alias or "").strip()
    if not alias:
        return False
    # Exact-case protection is mainly used for very short ticker-like aliases.
    pattern = rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
    return bool(re.search(pattern, sentence))

def has_company_context(sentence: str) -> bool:
    return bool(set(normalize_text(sentence).lower().split()) & COMPANY_CONTEXT_TERMS)


def has_nearby_company_suffix(sentence: str, alias: str) -> bool:
    # e.g., "Revenue Group Bhd" is different from lowercase "revenue".
    pattern = (
        rf"(?<![A-Za-z0-9]){re.escape(alias)}"
        rf"(?:\s+[A-Za-z0-9&.'-]+){{0,3}}\s+"
        rf"(?:Berhad|Bhd|Group|Holdings|Corporation|Corp)\b"
    )
    return bool(re.search(pattern, sentence, re.I))


def stock_code_context(sentence: str, code: str) -> bool:
    if not code:
        return False
    patterns = [
        rf"\b{re.escape(code)}\.KL\b",
        rf"\b(?:stock code|ticker|counter|bursa)\s*[:#-]?\s*{re.escape(code)}\b",
    ]
    return any(re.search(pattern, sentence, re.I) for pattern in patterns)


def detect_role(sentence: str) -> str:
    for role, pattern in ROLE_PATTERNS:
        if pattern.search(sentence):
            return role
    return "DIRECT_MENTION"


def alias_is_publisher_collision(alias: str, source: str) -> bool:
    return alias in PUBLISHER_ALIAS_BLOCKLIST.get(source, set())




BURSA_MARKET_MOVEMENT_HEADLINE = re.compile(
    r"^\s*bursa(?:\s+malaysia)?(?:'s)?\s+"
    r"(?:ends?|closes?|opens?|slips?|falls?|drops?|retreats?|rises?|gains?|"
    r"advances?|rebounds?|surges?|jumps?|plunges?|finishes?|settles?|"
    r"reverses?|extends?\s+gains?|extends?\s+winning\s+streak|"
    r"holds?\s+steady|sees?\s+lift)\b",
    re.I,
)


def bursa_market_movement_headline(title: str) -> bool:
    return bool(BURSA_MARKET_MOVEMENT_HEADLINE.search(normalize_space(title)))


def detect_article_context(title: str, summary: str) -> str:
    raw = f"{title} {summary}"
    low = raw.lower()
    if any(re.search(pattern, raw, re.I) for pattern in DERIVATIVE_CONTEXT_PATTERNS):
        return "DERIVATIVE_MARKET_WATCH"
    if any(re.search(pattern, title.strip(), re.I) for pattern in STOCK_LIST_HEADLINE_PATTERNS):
        return "STOCK_LIST"
    if looks_like_bare_stock_list(title):
        return "STOCK_LIST"
    if "fbm klci" in low or "klci" in low:
        return "MARKET_SUMMARY"
    if bursa_market_movement_headline(title):
        return "MARKET_SUMMARY"
    if re.search(r"\bbursa(?: malaysia)?\b", low) and any(term in low for term in MARKET_REFERENCE_TERMS):
        if not any(term in low for term in BURSA_CORPORATE_TERMS):
            return "MARKET_SUMMARY"
    return "GENERAL"


def headline_subject_signal(clean_title: str, alias: str, article_context: str) -> bool:
    if not clean_title or not alias:
        return False
    matches = list(re.finditer(alias_regex_pattern(alias), clean_title.upper(), re.I))
    if not matches:
        return False
    if article_context == "STOCK_LIST":
        return True
    first = matches[0]
    # After removing standard prefixes, a company within the first ~55 chars is a
    # strong headline-subject signal. This covers "GFM bags..." and "BAT Malaysia...".
    title_prefix_clean = re.sub(
        r"^(?:exclusive|update|news|corporate|market)\s*[:\-]\s*", "", clean_title,
        flags=re.I,
    )
    shifted = list(re.finditer(alias_regex_pattern(alias), title_prefix_clean.upper(), re.I))
    return bool(shifted and shifted[0].start() <= 55)


def short_alias_subject_context(sentence: str, clean_title: str, alias: str, article_context: str) -> bool:
    if article_context == "STOCK_LIST" and boundary_hit(clean_title, alias):
        return True
    if headline_subject_signal(clean_title, alias, article_context):
        return True
    if has_nearby_company_suffix(sentence, alias):
        return True
    after_alias = bool(re.search(
        rf"{alias_regex_pattern(alias)}\s+(?:bags?|wins?|secures?|posts?|reports?|declares?|"
        rf"acquires?|sells?|buys?|launches?|expects?|eyes?|plans?|to\s+(?:buy|sell|acquire|launch))\b",
        sentence, re.I,
    ))
    before_alias = bool(re.search(
        rf"\b(?:help|helps|benefit|benefits|boost|boosts|lift|lifts|hurt|hurts|"
        rf"impact|impacts|support|supports|weigh\s+on)\b.{{0,35}}{alias_regex_pattern(alias)}",
        sentence, re.I,
    ))
    return after_alias or before_alias


def analyst_attribution_context(sentence: str, alias: str) -> bool:
    pattern = re.compile(alias_regex_pattern(alias), re.I)
    for match in pattern.finditer(sentence.upper()):
        before = sentence[max(0, match.start() - 70): match.start()].lower()
        after = sentence[match.end(): match.end() + 60].lower()
        full_low = sentence.lower()
        suffix = any(re.search(rf"^\s*(?:{re.escape(term)})\b", after) for term in ANALYST_SUFFIX_TERMS)
        attribution = any(term in before or term in after for term in ANALYST_ATTRIBUTION_TERMS)
        late_attribution = match.start() > max(20, int(len(sentence) * 0.55)) and (
            "—" in sentence or " - " in sentence or "says" in full_low or "according to" in full_low
        )
        if suffix and (attribution or late_attribution):
            return True
        if ("according to" in before or "says" in before or "said" in before) and (
            suffix or "research" in after or "securities" in after
        ):
            return True
    return False


def bursa_market_reference(security_id: str, short_name: str, sentence: str, title: str, article_context: str) -> bool:
    if str(security_id) != "BURSA_1818" and str(short_name).upper() != "BURSA":
        return False
    # In an explicit stock-list headline, BURSA is the listed counter, not the venue.
    if article_context == "STOCK_LIST":
        return False
    low = f"{title} {sentence}".lower()
    if article_context == "MARKET_SUMMARY":
        return True
    corporate = any(term in low for term in BURSA_CORPORATE_TERMS)
    market = any(term in low for term in MARKET_REFERENCE_TERMS)
    return market and not corporate

# v4.6.8 semantic collision guards observed in live/demo data.
# The Bursa rules deliberately distinguish the listed operator from exchange/venue
# language.  Text is deduplicated because title and first sentence are often the
# same string; concatenating them previously created false regex paths such as
# "IPO ... Bursa" across the duplicated boundary.
BURSA_EXCHANGE_REFERENCE_PATTERNS = [
    r"\bbursa[-\s]?listed\b",
    r"\bbursa(?: malaysia)?\b.{0,35}\b(?:expected|likely|set|seen)\s+to\s+trade\b",
    r"\b(?:listed|listing|debut|ipo|exit|delist|delisting)\b.{0,55}\b(?:on|to|from|via|at)\s+bursa(?: malaysia)?\b",
    r"\b(?:on|to|from|via|at)\s+bursa(?: malaysia)?\b",
    r"\bbursa(?: malaysia)?\s+(?:reprimands?|fines?|queries?|query|rejects?|approves?|approval|waives?|waiver|suspends?|delists?|rules?|requirements?|compliance)\b",
    r"\b(?:uma|unusual market activity)\s+(?:query|queries)\b.{0,55}\bbursa(?: malaysia)?\b",
    r"\bbursa(?: malaysia)?\s+ir\s+awards?\b",
]

BURSA_SELF_CORPORATE_PATTERNS = [
    # Explicit ownership/financial-performance context for Bursa Malaysia Berhad.
    r"\bbursa(?: malaysia)?(?: berhad)?(?:['’]s)\s+(?:1h|1q|2q|3q|4q|fy\d*|earnings?|profit|revenue|results?|dividend|fees?|outlook)\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\s+(?:posts?|reports?|records?|announces?|declares?)\b.{0,45}\b(?:1h|1q|2q|3q|4q|fy\d*|earnings?|profit|revenue|results?|dividend)\b",
    r"\b(?:earnings?|profit|revenue|trading volumes?)\b.{0,45}\b(?:lift|boost|support|improve)\b.{0,30}\bbursa(?: malaysia)?\b(?:\s+outlook)?",
    r"\b(?:re-?rate|upgrade|downgrade)\b.{0,35}\bbursa malaysia\b",
    # Corporate/operator actions.  'sign' is constrained to an MoU/agreement so
    # market prose such as 'signs of easing' cannot become company evidence.
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,35}\blaunch(?:es|ed)?\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,35}\bpartner(?:s|ed)?(?:\s+with)?\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,35}\bsigns?\s+(?:an?\s+)?(?:mou|memorandum|agreement)\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,45}\bteams?\s+up\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,45}\bcollaborat(?:e|es|ed|ing)\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,45}\bto\s+develop\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,35}\b(?:updates?|enhances?|re-?classif(?:y|ies)|provides?)\b",
    r"\bbursa(?: malaysia)?(?: berhad)?\b.{0,45}\bseeks?\s+public\s+(?:input|feedback)\b",
    r"\bbursa(?: malaysia)?\b.{0,30}\bbeneficiary\b",
    r"\b(?:work|works|working)\s+well\s+for\s+bursa(?: malaysia)?\b",
    r"\bbursa malaysia(?: berhad)?\s+(?:shares?|stock|valuation)\b",
    r"\b(?:target price|tp)\b.{0,25}\bbursa malaysia\b",
]

def _semantic_context_text(sentence: str, title: str) -> str:
    t = normalize_space(title)
    s = normalize_space(sentence)
    if not s or s.lower() == t.lower():
        return t
    return f"{t}. {s}" if t else s


def bursa_self_corporate_context(sentence: str, title: str) -> bool:
    raw = _semantic_context_text(sentence, title)
    return any(re.search(p, raw, re.I) for p in BURSA_SELF_CORPORATE_PATTERNS)


def bursa_exchange_reference_context(
    security_id: str, short_name: str, sentence: str, title: str, article_context: str
) -> bool:
    if str(security_id) != "BURSA_1818" and str(short_name).upper() != "BURSA":
        return False
    # In an explicit stock-list headline, BURSA is intentionally the listed counter.
    if article_context == "STOCK_LIST":
        return False

    raw = _semantic_context_text(sentence, title)

    # Market-movement headlines must be treated as the Malaysian market/exchange
    # before any generic action-word logic is considered.
    if bursa_market_movement_headline(title):
        return True

    # Explicit venue/regulatory/listing language has priority.  This prevents an
    # issuer's IPO/listing story from becoming a Bursa Malaysia Berhad target.
    if any(re.search(p, raw, re.I) for p in BURSA_EXCHANGE_REFERENCE_PATTERNS):
        return True

    # Direct corporate/operator actions and financial-performance references are
    # valid listed-company evidence.
    if bursa_self_corporate_context(sentence, title):
        return False

    if article_context == "MARKET_SUMMARY":
        return True

    # BURSA is exceptionally ambiguous.  Without explicit corporate-self evidence,
    # keep it as an exchange/venue reference rather than an investment target.
    return True


def wong_person_reference(alias_row: pd.Series, sentence: str, clean_title: str) -> bool:
    """Block WONG ticker/short-name collisions with human surnames.

    Observed false positives include 'TS Wong ...' and 'Wong Yik Fong ...'.
    Real Wong Engineering references remain eligible when the legal/media company
    name, stock code, or an explicit uppercase counter context is present.
    """
    sid = str(alias_row.get("security_id", ""))
    alias = str(alias_row.get("alias_normalized", "")).strip().upper()
    if sid != "BURSA_7050" and alias != "WONG":
        return False

    raw = f"{clean_title} {sentence}"
    if re.search(r"\bWong\s+Engineering(?:\s+Corporation)?(?:\s+Berhad|\s+Bhd)?\b", raw, re.I):
        return False
    if re.search(r"\b(?:7050(?:\.KL)?|WONG)\b.{0,25}\b(?:shares?|stock|counter|bursa|listed|results?|profit|revenue|contract)\b", raw):
        return False

    person_patterns = [
        r"\b(?:[A-Z]{1,3}\s*){1,3}Wong\b",          # TS Wong / T S Wong
        r"\bWong\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b",  # Wong Yik Fong
        r"\b(?:Mr|Ms|Mrs|Dr|Dato'?|Datuk|Tan Sri|managing director|director|chairman|CEO|founder)\s+(?:[A-Z]{1,3}\s*)*Wong\b",
        r"\bWong(?:['’]s|-linked)\b",
    ]
    return any(re.search(p, raw) for p in person_patterns)


def observed_alias_collision_reference(
    alias_row: pd.Series,
    sentence: str,
    clean_title: str,
) -> bool:
    """Block high-impact live collisions where a Bursa short name is not the entity.

    These are deliberately narrow guards based on observed production errors:
    - APEX (Apex Equity) vs apex court / Apex Healthcare / Apex-Brasil / Apex Securities;
    - ALAM (Alam Maritim) vs the place name Shah Alam;
    - PHARMA (Pharmaniaga) vs another organisation using 'Pharma', e.g. Nova Pharma.
    Legal/full-name aliases remain unaffected.
    """
    alias = str(alias_row.get("alias_normalized", "")).strip().upper()
    sid = str(alias_row.get("security_id", ""))
    raw = _semantic_context_text(sentence, clean_title)

    if alias == "APEX" or sid == "BURSA_5088":
        # Explicit Apex Equity identity always wins.
        if re.search(r"\bApex\s+Equity(?:\s+Holdings)?\b", raw, re.I):
            return False
        # 'Apex' by itself in a stock-list/counter context is handled elsewhere;
        # these named phrases refer to different entities or ordinary legal usage.
        if re.search(
            r"\bApex(?:[-\s]+)(?:court|Healthcare|Brasil|Securities)\b",
            raw,
            re.I,
        ):
            return True

    if alias == "ALAM" or sid == "BURSA_5115":
        if re.search(r"\bAlam\s+Maritim(?:\s+Resources)?\b", raw, re.I):
            return False
        if re.search(r"\bShah\s+Alam\b", raw, re.I):
            return True

    if alias == "PHARMA" or sid == "BURSA_7081":
        if re.search(r"\bPharmaniaga\b", raw, re.I):
            return False
        # PHARMA is Pharmaniaga's stock short name, but ordinary organisation
        # names such as Nova Pharma / Pyramid Pharma must not map to Pharmaniaga.
        # Preserve an explicit uppercase counter reference ("PHARMA shares", etc.).
        if re.search(r"\bPHARMA\b", raw) and re.search(
            r"\bPHARMA\b.{0,30}\b(?:shares?|stock|counter|bursa|listed|results?|profit|revenue|contract)\b",
            raw,
        ):
            return False
        if re.search(r"\b[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,3}\s+Pharma(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,3}\b", raw):
            return True

    # Nova Wellness (0201) uses NOVA as a short name. Historical news about
    # Nova Pharma Solutions is a different Bursa issuer and must not be forced
    # onto Nova Wellness. When the historical security master is available, the
    # exact legal-name alias for Nova Pharma Solutions can match independently.
    if alias == "NOVA" or sid == "BURSA_0201":
        if re.search(r"\bNova\s+Wellness(?:\s+Group)?\b", raw, re.I):
            return False
        if re.search(r"\bNova\s+Pharma(?:\s+Solutions)?\b", raw, re.I):
            return True

    return False


def classify_company_mention(
    alias_row: pd.Series,
    sentence: str,
    clean_title: str,
    article_context: str,
    company_role: str,
) -> Tuple[str, int, str]:
    alias = str(alias_row.get("alias_normalized", "")).strip()
    sid = str(alias_row.get("security_id", ""))
    short = str(alias_row.get("short_name", ""))
    alias_type = str(alias_row.get("alias_type", ""))

    if article_context == "DERIVATIVE_MARKET_WATCH":
        return "DERIVATIVE_REFERENCE", 0, "derivative_or_warrant_news_excluded"

    if wong_person_reference(alias_row, sentence, clean_title):
        return "PERSON_REFERENCE", 0, "wong_alias_used_as_person_name_not_company"

    if analyst_attribution_context(sentence, alias):
        return "ANALYST_SOURCE", 0, "analyst_or_research_attribution"

    if bursa_exchange_reference_context(sid, short, sentence, clean_title, article_context):
        return "MARKET_REFERENCE", 0, "bursa_used_as_market_exchange_venue_or_regulator"

    if article_context == "STOCK_LIST" and boundary_hit(clean_title, alias):
        return "LISTED_SUBJECT", 1, "company_explicitly_listed_in_stock_list_headline"

    # Short exact-case Bursa symbols can be the clear event subject even when
    # they appear later in an editorial headline, e.g. "... would help SNS".
    if (
        len(alias) <= 5
        and exact_case_hit(sentence, alias)
        and short_alias_subject_context(sentence, clean_title, alias, article_context)
    ):
        return "EVENT_SUBJECT", 1, "short_alias_event_context"

    if headline_subject_signal(clean_title, alias, article_context):
        return "PRIMARY_SUBJECT", 1, "headline_subject_position"

    if company_role in {"ACQUIRER", "ACQUISITION_TARGET", "SELLER", "PARTNER"}:
        return "TRANSACTION_PARTICIPANT", 1, f"event_role:{company_role.lower()}"

    if company_role in {"CONTRACT_RECIPIENT", "IPO_ISSUER", "EARNINGS_SUBJECT"}:
        return "EVENT_SUBJECT", 1, f"event_role:{company_role.lower()}"

    # Full/legal company names in a corporate-event sentence are useful targets even
    # if the company is not at the beginning of the title.
    if alias_type in {
        "OFFICIAL_NAME", "LEGAL_SUFFIX_STRIPPED", "LEGAL_ABBREVIATION",
        "LEGAL_ABBREVIATION_STRIPPED", "CORP_VARIANT", "REIT_VARIANT", "REIT_SHORT_VARIANT", "COMMON_MEDIA_NAME",
    } and has_company_context(sentence):
        return "SECONDARY_EVENT_SUBJECT", 1, "full_company_name_with_company_context"

    return "MENTION_ONLY", 0, "direct_mention_without_sufficient_target_evidence"

def evaluate_alias(
    alias_row: pd.Series,
    sentence: str,
    source: str,
    *,
    is_title_sentence: bool = False,
    clean_title: str = "",
    article_context: str = "GENERAL",
) -> Tuple[float, str, List[str]]:
    alias = str(alias_row.get("alias_normalized", "")).strip()
    alias_type = str(alias_row.get("alias_type", ""))
    code = str(alias_row.get("stock_code", ""))
    metadata_status = str(alias_row.get("metadata_status", ""))
    base = float(alias_row.get("alias_strength", 0.7) or 0.7)

    evidence = [f"exact_{alias_type.lower()}"]

    if alias_is_publisher_collision(alias, source):
        return 0.0, "NO_MATCH", ["publisher_collision_blocked"]

    # v4.6.7 identity-level semantic guards. Earlier versions only prevented
    # downstream sentiment eligibility, which still left false companies in
    # matched_companies/news_stock_mapping. Reject the identity itself here.
    if wong_person_reference(alias_row, sentence, clean_title):
        return 0.0, "NO_MATCH", ["person_name_collision_blocked"]

    if observed_alias_collision_reference(alias_row, sentence, clean_title):
        return 0.0, "NO_MATCH", ["observed_alias_entity_collision_blocked"]

    sid = str(alias_row.get("security_id", ""))
    short = str(alias_row.get("short_name", ""))
    if bursa_exchange_reference_context(sid, short, sentence, clean_title, article_context):
        return 0.0, "NO_MATCH", ["bursa_exchange_venue_collision_blocked"]

    # Ordinary lowercase words must not become listed-company short-name matches.
    # This catches collisions such as sign->SIGN, quality->QUALITY, people->PEOPLE,
    # fast->FAST and lowercase empire->EMPIRE without blocking properly capitalised
    # company mentions such as Dialog, Padini, Maxis or Empire Premium.
    if (
        alias_type == "SHORT_NAME"
        and len(alias.split()) == 1
        and alias.isalpha()
        and 4 <= len(alias) <= 12
        and article_context != "STOCK_LIST"
    ):
        forms = re.findall(alias_regex_pattern(alias), sentence, flags=re.I)
        alpha_forms = [form for form in forms if form.isalpha()]
        if alpha_forms and all(form.islower() for form in alpha_forms):
            if not has_nearby_company_suffix(sentence, alias):
                return 0.0, "NO_MATCH", ["lowercase_short_name_word_collision_blocked"]

    is_generic = alias in GENERIC_ALIAS_TERMS
    is_ambiguous = int(float(alias_row.get("is_ambiguous", 0) or 0)) == 1
    very_short = len(alias.split()) == 1 and len(alias) <= 3 and alias.isalnum()

    if alias_type == "STOCK_CODE":
        if not stock_code_context(sentence, code):
            return 0.0, "NO_MATCH", ["stock_code_without_ticker_context"]
        evidence.append("stock_code_context")

    # v4.5: short ticker aliases must appear in the original text with the exact
    # uppercase form. This blocks lowercase English words such as "set" -> SET.
    if very_short and alias_type == "SHORT_NAME":
        if not exact_case_hit(sentence, alias):
            return 0.0, "NO_MATCH", ["short_alias_case_mismatch"]
        if short_alias_subject_context(sentence, clean_title, alias, article_context):
            base = min(max(base, 0.90), 0.93)
            evidence.append("short_alias_exact_case_subject_context")
            is_ambiguous = False
        else:
            base = min(base, 0.78)
            evidence.append("short_alias_exact_case_review_only")

    if alias_type == "MEDIA_ACRONYM":
        if not exact_case_hit(sentence, alias):
            return 0.0, "NO_MATCH", ["media_acronym_case_mismatch"]
        transaction_context = bool(re.search(
            rf"\b(?:buy|buys|buying|acquire|acquires|acquiring|stake|sell|sells|selling)\b"
            rf".{{0,90}}{alias_regex_pattern(alias)}",
            sentence,
            re.I,
        ))
        if (
            article_context == "STOCK_LIST"
            or headline_subject_signal(clean_title, alias, article_context)
            or transaction_context
        ):
            base = max(base, 0.90)
            evidence.append("media_acronym_exact_case_context")
            is_ambiguous = False
        else:
            base = min(base, 0.78)
            evidence.append("media_acronym_review_only")

    if is_generic:
        contextual = (
            has_nearby_company_suffix(sentence, alias)
            or (
                exact_case_hit(sentence, alias)
                and short_alias_subject_context(sentence, clean_title, alias, article_context)
            )
        )
        if not contextual:
            return 0.0, "NO_MATCH", ["generic_alias_without_company_context"]
        base = min(base, 0.76)
        evidence.append("generic_alias_context_passed_review_only")

    elif is_ambiguous and not (very_short and "short_alias_exact_case_subject_context" in evidence):
        contextual = (
            has_nearby_company_suffix(sentence, alias)
            or exact_case_hit(sentence, alias)
            or has_company_context(sentence)
        )
        if not contextual:
            return 0.0, "NO_MATCH", ["ambiguous_alias_without_context"]
        base = min(base, 0.82)
        evidence.append("ambiguous_alias_context_passed")

    if metadata_status != "COMPLETE":
        ipo_status = str(alias_row.get("ipo_status", "")).upper()
        ipo_context = bool(re.search(
            r"\b(?:IPO|initial public offering|prospectus|ACE Market|Main Market|LEAP Market|listing)\b",
            sentence,
            re.I,
        ))
        if ipo_status == "UPCOMING_IPO" and ipo_context:
            base = max(min(base, 0.92), 0.88)
            evidence.append("upcoming_ipo_partial_metadata_allowed")
        else:
            base = min(base, 0.74)
            evidence.append("metadata_incomplete")

    if base >= 0.94:
        tier = "CONFIRMED"
    elif base >= 0.84:
        tier = "STRONG"
    elif base >= 0.64:
        tier = "REVIEW"
    else:
        tier = "NO_MATCH"

    return round(base, 4), tier, evidence

def build_alias_index(aliases: pd.DataFrame) -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = defaultdict(list)
    for i, row in aliases.iterrows():
        alias = str(row.get("alias_normalized", "")).strip()
        if alias:
            index[alias.split()[0]].append(i)
    return index


def candidate_aliases(
    sentence: str,
    aliases: pd.DataFrame,
    alias_index: Dict[str, List[int]],
) -> pd.DataFrame:
    normalized = norm_upper(sentence)

    # Candidate retrieval must be more tolerant than final matching.
    # This solves:
    #   AXIS-REIT -> AXIS REIT
    #   KLK'S -> KLK
    #   PMB Tech -> PMBTECH
    # while evaluate_alias() still controls precision.
    raw_tokens = re.findall(r"[A-Z0-9]+", normalized)
    keys: Set[str] = set(raw_tokens)

    # Preserve normalized whitespace tokens too.
    for token in normalized.split():
        clean = token.strip()
        if clean:
            keys.add(clean)
        if clean.endswith("'S") and len(clean) > 2:
            keys.add(clean[:-2])

    # Joined adjacent forms catch Bursa short symbols written with spaces.
    for width in (2, 3):
        for i in range(0, max(0, len(raw_tokens) - width + 1)):
            joined = "".join(raw_tokens[i:i + width])
            if 4 <= len(joined) <= 20:
                keys.add(joined)

    indices: Set[int] = set()
    for key in keys:
        indices.update(alias_index.get(key, []))

    return aliases.loc[sorted(indices)] if indices else aliases.iloc[0:0]



def alias_match_spans(sentence: str, alias: str) -> List[Tuple[int, int]]:
    if not alias:
        return []
    pattern = alias_regex_pattern(alias)
    return [m.span() for m in re.finditer(pattern, sentence.upper(), re.I)]

def select_sentence_alias_hits(
    sentence: str,
    source: str,
    candidates: pd.DataFrame,
    *,
    is_title_sentence: bool = False,
    clean_title: str = "",
    article_context: str = "GENERAL",
) -> List[dict]:
    """Evaluate candidates and keep the longest overlapping entity."""
    hits = []
    for idx, alias_row in candidates.iterrows():
        alias = str(alias_row.get("alias_normalized", "")).strip()
        for start, end in alias_match_spans(sentence, alias):
            score, raw_tier, evidence = evaluate_alias(
                alias_row,
                sentence,
                source,
                is_title_sentence=is_title_sentence,
                clean_title=clean_title,
                article_context=article_context,
            )
            if raw_tier == "NO_MATCH":
                continue
            hits.append({
                "alias_index": idx,
                "start": start,
                "end": end,
                "span_length": end - start,
                "score": score,
                "raw_tier": raw_tier,
                "evidence": evidence,
            })

    hits.sort(key=lambda h: (h["span_length"], h["score"]), reverse=True)
    selected = []
    for hit in hits:
        nested = False
        for kept in selected:
            overlap = not (hit["end"] <= kept["start"] or hit["start"] >= kept["end"])
            contained = hit["start"] >= kept["start"] and hit["end"] <= kept["end"]
            if overlap and contained and hit["span_length"] < kept["span_length"]:
                nested = True
                break
        if not nested:
            selected.append(hit)

    return sorted(selected, key=lambda h: (h["start"], -h["span_length"]))

def phrase_covered_by_matches(phrase: str, matched_aliases: Set[str]) -> bool:
    normalized = norm_upper(phrase)
    normalized = re.sub(r"\b(?:BERHAD|BHD|LIMITED|LTD)\b\s*$", "", normalized).strip()
    for alias in matched_aliases:
        a = norm_upper(alias)
        a = re.sub(r"\b(?:BERHAD|BHD|LIMITED|LTD)\b\s*$", "", a).strip()
        if len(a) >= 3 and (a in normalized or normalized in a):
            return True
    return False


def extract_unmatched_orgs(title: str, matched_aliases: Set[str]) -> List[str]:
    pattern = re.compile(
        r"\b([A-Z][A-Za-z0-9&.'-]+(?:\s+[A-Z][A-Za-z0-9&.'-]+){0,6}\s+"
        r"(?:Berhad|Bhd|Group|Holdings|Corporation|Corp|Bank|Industries|Resources|Capital))\b"
    )
    results = []
    for match in pattern.finditer(title):
        phrase = match.group(1).strip()
        if not phrase_covered_by_matches(phrase, matched_aliases):
            results.append(phrase)
    return sorted(set(results))

def prepare(config: MatchingConfig):
    master = read_table(config.security_master_path)
    aliases = read_table(config.alias_master_path)
    if master.empty or aliases.empty:
        raise RuntimeError("Run 03A security-master sync first.")

    input_path = Path(config.input_path) if config.input_path else (
        config.grouped_master_path
        if config.grouped_master_path.exists()
        else config.grouped_latest_path
    )
    if not input_path.exists():
        fallback = config.root() / "grouped_news.csv"
        if not fallback.exists():
            raise FileNotFoundError("No grouped news found. Run 02 first.")
        input_path = fallback

    articles = read_table(input_path)
    if articles.empty:
        raise ValueError("Grouped news input is empty.")

    for col in [
        "news_id", "group_id", "group_label", "article_role", "group_status",
        "relation_to_primary", "primary_news_id", "title", "summary", "source", "url",
        "published_datetime", "collection_status",
    ]:
        if col not in articles.columns:
            articles[col] = ""

    if not config.include_related_articles:
        articles = articles[articles["article_role"].eq("Primary Article")].copy()

    for col in ["alias_strength", "is_ambiguous"]:
        aliases[col] = pd.to_numeric(aliases[col], errors="coerce").fillna(
            0.7 if col == "alias_strength" else 0
        )
    aliases["alias_normalized"] = aliases["alias_normalized"].map(norm_upper)

    return (
        articles.reset_index(drop=True),
        master.reset_index(drop=True),
        aliases.reset_index(drop=True),
    )


def aggregate_direct_evidence(
    evidence_rows: List[dict],
    config: MatchingConfig,
) -> pd.DataFrame:
    if not evidence_rows:
        return pd.DataFrame()

    evidence = pd.DataFrame(evidence_rows)
    rows = []

    for (news_id, security_id), group in evidence.groupby(
        ["news_id", "security_id"], sort=False
    ):
        best = group.sort_values("raw_score", ascending=False).iloc[0]
        aliases = list(dict.fromkeys(group["matched_alias"].astype(str)))
        sentences = list(dict.fromkeys(group["matched_sentence"].astype(str)))
        contexts = list(dict.fromkeys(group["sentiment_context"].astype(str)))
        roles = list(dict.fromkeys(group["company_role"].astype(str)))
        mention_roles = list(dict.fromkeys(group["mention_role"].astype(str)))
        target_reasons = list(dict.fromkeys(group["target_reason"].astype(str)))
        evidences = list(dict.fromkeys(group["raw_evidence"].astype(str)))

        corroboration = min(0.04, 0.015 * max(len(aliases) - 1, 0))
        final_score = min(1.0, float(best["raw_score"]) + corroboration)

        generic_only = all(norm_upper(alias) in GENERIC_ALIAS_TERMS for alias in aliases)
        if generic_only:
            final_score = min(final_score, 0.76)

        if final_score >= config.confirmed_threshold:
            final_tier = "CONFIRMED"
        elif final_score >= config.strong_threshold:
            final_tier = "STRONG"
        elif final_score >= config.review_threshold:
            final_tier = "REVIEW"
        else:
            final_tier = "NO_MATCH"

        ipo_status = str(best.get("ipo_status", ""))
        if final_tier in {"CONFIRMED", "STRONG"} and ipo_status in {
            "UPCOMING_IPO", "NEWLY_LISTED"
        }:
            final_tier = "IPO_MATCH"

        metadata_complete = str(best.get("metadata_status", "")) == "COMPLETE"
        identity_eligible = final_tier in {"CONFIRMED", "STRONG", "IPO_MATCH"}
        subject_eligible = bool(group["target_signal"].astype(int).eq(1).any())

        # Pick the strongest target/exclusion class across the company's mentions.
        classified = sorted(
            set(mention_roles),
            key=lambda role: TARGET_ROLE_PRIORITY.get(role, 0),
            reverse=True,
        )
        target_classification = classified[0] if classified else "MENTION_ONLY"
        if subject_eligible:
            target_only = [r for r in classified if TARGET_ROLE_PRIORITY.get(r, 0) >= 70]
            if target_only:
                target_classification = target_only[0]

        row = best.to_dict()
        for raw_col in (
            "raw_score", "raw_tier", "raw_evidence", "target_signal",
            "mention_role", "target_reason",
        ):
            row.pop(raw_col, None)

        ipo_sentiment_ok = ipo_status == "UPCOMING_IPO"
        downstream = identity_eligible and subject_eligible and (metadata_complete or ipo_sentiment_ok)
        row.update({
            "match_id": "MATCH_" + stable_hash(f"{news_id}|{security_id}"),
            "match_origin": "DIRECT",
            "matched_aliases": " | ".join(aliases),
            "matched_sentences": " || ".join(sentences),
            "sentence_indices": "; ".join(sorted(set(group["sentence_index"].astype(str)))),
            "sentiment_context": " || ".join(contexts)[:5000],
            "company_roles": "; ".join(roles),
            "mention_roles": "; ".join(mention_roles),
            "target_classification": target_classification,
            "target_reasons": "; ".join(target_reasons),
            "subject_eligible": int(subject_eligible),
            "downstream_target_eligible": int(downstream),
            "direct_mention_count": int(len(group)),
            "match_score": round(final_score, 4),
            "match_tier": final_tier,
            "match_evidence": "; ".join(evidences),
            "is_direct_mention": 1,
            "requires_review": int(final_tier == "REVIEW" or (identity_eligible and not subject_eligible)),
            "sentiment_eligible": int(downstream),
            "article_price_candidate": int(
                downstream
                and final_tier in {"CONFIRMED", "STRONG"}
                and str(best.get("listing_status", "")) == "LISTED"
                and bool(str(best.get("yahoo_ticker", "")))
            ),
        })
        rows.append(row)

    return pd.DataFrame(rows)

def apply_exact_duplicate_inheritance(
    articles: pd.DataFrame,
    direct_matches: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reconcile Exact Duplicate members by group_id.

    v4.4 no longer depends on primary_news_id being populated by 02.
    For each group, high-confidence direct company identities found in the Primary
    Article or any Exact Duplicate member are shared across duplicate members.

    Inherited rows are identity support only:
    - sentiment_eligible = 0
    - article_price_candidate = 0
    """
    if direct_matches.empty:
        return pd.DataFrame()

    inherited = []
    article_frame = articles.copy()
    article_frame["news_id"] = article_frame["news_id"].astype(str)
    article_frame["group_id"] = article_frame["group_id"].astype(str)

    eligible_direct = direct_matches[
        direct_matches["match_origin"].eq("DIRECT")
        & direct_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
    ].copy()

    for group_id, group_articles in article_frame.groupby("group_id", sort=False):
        duplicate_members = group_articles[
            group_articles["relation_to_primary"].astype(str).eq("Exact Duplicate")
        ]
        if duplicate_members.empty:
            continue

        primary_rows = group_articles[
            group_articles["article_role"].astype(str).eq("Primary Article")
        ]
        member_ids = set(duplicate_members["news_id"].astype(str))
        member_ids.update(primary_rows["news_id"].astype(str))

        group_direct = eligible_direct[
            eligible_direct["news_id"].astype(str).isin(member_ids)
        ]
        if group_direct.empty:
            continue

        # Best direct evidence per security within the exact-duplicate family.
        best_by_security = {}
        for sid, sid_rows in group_direct.groupby("security_id", sort=False):
            best_by_security[str(sid)] = sid_rows.sort_values(
                "match_score", ascending=False
            ).iloc[0]

        for _, article in group_articles[
            group_articles["news_id"].astype(str).isin(member_ids)
        ].iterrows():
            news_id = str(article["news_id"])
            existing_sids = set(
                eligible_direct[
                    eligible_direct["news_id"].astype(str).eq(news_id)
                ]["security_id"].astype(str)
            )

            for sid, source_match in best_by_security.items():
                if sid in existing_sids:
                    continue

                row = source_match.to_dict()
                source_news_id = str(source_match["news_id"])
                row.update({
                    "match_id": "MATCH_" + stable_hash(
                        f"{news_id}|{sid}|EXACT_DUPLICATE_INHERITED"
                    ),
                    "news_id": news_id,
                    "group_id": group_id,
                    "group_label": article.get("group_label", ""),
                    "article_role": article.get("article_role", ""),
                    "group_status": article.get("group_status", ""),
                    "relation_to_primary": article.get("relation_to_primary", ""),
                    "primary_news_id": (
                        str(primary_rows.iloc[0]["news_id"])
                        if not primary_rows.empty else source_news_id
                    ),
                    "source": article.get("source", ""),
                    "title": article.get("title", ""),
                    "url": article.get("url", ""),
                    "published_datetime": article.get("published_datetime", ""),
                    "collection_status": article.get("collection_status", ""),
                    "match_origin": "EXACT_DUPLICATE_INHERITED",
                    "matched_alias": "",
                    "matched_aliases": "",
                    "matched_sentence": "",
                    "matched_sentences": "",
                    "sentence_indices": "",
                    "sentiment_context": "",
                    "company_role": "INHERITED_ENTITY",
                    "company_roles": "INHERITED_ENTITY",
                    "direct_mention_count": 0,
                    "match_score": min(float(source_match["match_score"]), 0.92),
                    "match_tier": "STRONG",
                    "match_evidence": (
                        f"inherited_from_exact_duplicate_group:{group_id};"
                        f"source_news_id:{source_news_id}"
                    ),
                    "is_direct_mention": 0,
                    "requires_review": 0,
                    "target_classification": "INHERITED_ENTITY",
                    "target_reasons": "exact_duplicate_identity_support_only",
                    "subject_eligible": 0,
                    "downstream_target_eligible": 0,
                    "sentiment_eligible": 0,
                    "article_price_candidate": 0,
                })
                inherited.append(row)

    if not inherited:
        return pd.DataFrame()

    return pd.DataFrame(inherited).drop_duplicates(
        ["news_id", "security_id", "match_origin"]
    ).reset_index(drop=True)


def build_group_company_mapping(
    all_matches: pd.DataFrame,
    articles: pd.DataFrame,
) -> pd.DataFrame:
    if all_matches.empty:
        return pd.DataFrame()

    eligible = all_matches[
        all_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
    ].copy()
    if eligible.empty:
        return pd.DataFrame()

    rows = []
    for (group_id, security_id), group in eligible.groupby(["group_id", "security_id"]):
        direct = group[group["match_origin"].eq("DIRECT")]
        target_direct = direct[direct["downstream_target_eligible"].astype(int).eq(1)]
        best_pool = target_direct if not target_direct.empty else (direct if not direct.empty else group)
        best = best_pool.sort_values("match_score", ascending=False).iloc[0]

        supporting_news_ids = sorted(set(group["news_id"].astype(str)))
        direct_news_ids = sorted(set(direct["news_id"].astype(str))) if not direct.empty else []
        target_news_ids = sorted(set(target_direct["news_id"].astype(str))) if not target_direct.empty else []
        primary_direct = int(
            not target_direct.empty
            and target_direct["article_role"].astype(str).eq("Primary Article").any()
        )

        relation_types = set(
            articles[articles["group_id"].astype(str).eq(str(group_id))]["relation_to_primary"].astype(str)
        )

        published = pd.to_datetime(
            target_direct["published_datetime"] if not target_direct.empty else best_pool["published_datetime"],
            errors="coerce", utc=True
        ).dropna()
        event_datetime = str(published.min()) if not published.empty else str(best["published_datetime"])

        group_price_eligible = int(
            not target_direct.empty
            and target_direct["article_price_candidate"].astype(int).eq(1).any()
            and str(best.get("listing_status", "")) == "LISTED"
            and bool(str(best.get("yahoo_ticker", "")))
        )

        rows.append({
            "group_id": group_id,
            "security_id": security_id,
            "company_name": best["company_name"],
            "short_name": best["short_name"],
            "stock_code": best["stock_code"],
            "yahoo_ticker": best["yahoo_ticker"],
            "market": best["market"],
            "sector": best["sector"],
            "subsector": best["subsector"],
            "metadata_status": best["metadata_status"],
            "listing_status": best["listing_status"],
            "ipo_status": best["ipo_status"],
            "article_count_with_company": int(group["news_id"].nunique()),
            "direct_article_count": int(direct["news_id"].nunique()) if not direct.empty else 0,
            "target_article_count": int(target_direct["news_id"].nunique()) if not target_direct.empty else 0,
            "primary_article_direct_match": primary_direct,
            "best_match_score": round(float(pd.to_numeric(best_pool["match_score"]).max()), 4),
            "best_match_tier": best["match_tier"],
            "target_classification": best.get("target_classification", ""),
            "supporting_news_ids": "; ".join(supporting_news_ids),
            "direct_news_ids": "; ".join(direct_news_ids),
            "target_news_ids": "; ".join(target_news_ids),
            "supporting_sources": ", ".join(sorted(set(group["source"].astype(str)))),
            "group_relation_types": "; ".join(sorted(x for x in relation_types if x and x != "nan")),
            "event_datetime": event_datetime,
            "sentiment_eligible": int(not target_direct.empty and target_direct["sentiment_eligible"].astype(int).eq(1).any()),
            "price_linkage_eligible": group_price_eligible,
        })

    return pd.DataFrame(rows)

def article_mapping(matches: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, article in articles.iterrows():
        news_id = str(article["news_id"])
        subset = matches[matches["news_id"].astype(str).eq(news_id)] if not matches.empty else pd.DataFrame()
        direct = subset[
            subset["match_origin"].eq("DIRECT")
            & subset["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
        ] if not subset.empty else pd.DataFrame()
        targets = direct[
            direct["downstream_target_eligible"].astype(int).eq(1)
        ] if not direct.empty else pd.DataFrame()
        inherited = subset[subset["match_origin"].ne("DIRECT")] if not subset.empty else pd.DataFrame()

        rows.append({
            "news_id": news_id,
            "group_id": article.get("group_id", ""),
            "article_role": article.get("article_role", ""),
            "relation_to_primary": article.get("relation_to_primary", ""),
            "title": article.get("title", ""),
            "source": article.get("source", ""),
            "published_datetime": article.get("published_datetime", ""),
            "article_context": (
                str(direct["article_context"].iloc[0])
                if not direct.empty and "article_context" in direct.columns
                else detect_article_context(
                    strip_publisher(str(article.get("title", "")), str(article.get("source", ""))),
                    strip_publisher(str(article.get("summary", "")), str(article.get("source", ""))),
                )
            ),
            "direct_company_count": int(direct["security_id"].nunique()) if not direct.empty else 0,
            "matched_companies": "; ".join(direct["company_name"].astype(str)) if not direct.empty else "",
            "matched_tickers": "; ".join(direct["yahoo_ticker"].astype(str)) if not direct.empty else "",
            "target_company_count": int(targets["security_id"].nunique()) if not targets.empty else 0,
            "target_companies": "; ".join(targets["company_name"].astype(str)) if not targets.empty else "",
            "target_tickers": "; ".join(targets["yahoo_ticker"].astype(str)) if not targets.empty else "",
            "is_multi_company_mention": int(direct["security_id"].nunique() > 1) if not direct.empty else 0,
            "is_multi_company": int(targets["security_id"].nunique() > 1) if not targets.empty else 0,
            "inherited_company_count": int(inherited["security_id"].nunique()) if not inherited.empty else 0,
            "review_count": int(subset["match_tier"].eq("REVIEW").sum()) if not subset.empty else 0,
            "mapping_status": (
                "MULTI_TARGET" if not targets.empty and targets["security_id"].nunique() > 1
                else "TARGET_MATCHED" if not targets.empty
                else "MENTION_ONLY" if not direct.empty
                else "INHERITED_ONLY" if not inherited.empty
                else "REVIEW_ONLY" if not subset.empty
                else "NO_MATCH"
            ),
        })

    return pd.DataFrame(rows)

def extract_unmatched_orgs(title: str, matched_aliases: Set[str]) -> List[str]:
    pattern = re.compile(
        r"\b([A-Z][A-Za-z0-9&.'-]+(?:\s+[A-Z][A-Za-z0-9&.'-]+){0,6}\s+"
        r"(?:Berhad|Bhd|Group|Holdings|Corporation|Corp|Bank|Industries|Resources|Capital))\b"
    )
    results = []
    for match in pattern.finditer(title):
        phrase = match.group(1).strip()
        if not phrase_covered_by_matches(phrase, matched_aliases):
            results.append(phrase)
    return sorted(set(results))



def build_duplicate_consistency_report(
    articles: pd.DataFrame,
    direct_matches: pd.DataFrame,
    all_matches: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    if articles.empty:
        return pd.DataFrame()

    article_frame = articles.copy()
    article_frame["news_id"] = article_frame["news_id"].astype(str)
    article_frame["group_id"] = article_frame["group_id"].astype(str)

    for group_id, group_articles in article_frame.groupby("group_id", sort=False):
        exact = group_articles[group_articles["relation_to_primary"].astype(str).eq("Exact Duplicate")]
        if exact.empty:
            continue
        primary = group_articles[group_articles["article_role"].astype(str).eq("Primary Article")]
        family_ids = set(exact["news_id"].astype(str)) | set(primary["news_id"].astype(str))
        if len(family_ids) < 2:
            continue

        direct_sets = {}
        reconciled_sets = {}
        for news_id in sorted(family_ids):
            d = direct_matches[
                direct_matches["news_id"].astype(str).eq(news_id)
                & direct_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
            ] if not direct_matches.empty else pd.DataFrame()
            a = all_matches[
                all_matches["news_id"].astype(str).eq(news_id)
                & all_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
            ] if not all_matches.empty else pd.DataFrame()
            direct_sets[news_id] = set(d["security_id"].astype(str)) if not d.empty else set()
            reconciled_sets[news_id] = set(a["security_id"].astype(str)) if not a.empty else set()

        direct_values = list(direct_sets.values())
        recon_values = list(reconciled_sets.values())
        direct_consistent = all(s == direct_values[0] for s in direct_values[1:]) if direct_values else True
        reconciled_consistent = all(s == recon_values[0] for s in recon_values[1:]) if recon_values else True

        rows.append({
            "group_id": group_id,
            "family_article_count": len(family_ids),
            "direct_consistent": int(direct_consistent),
            "reconciled_consistent": int(reconciled_consistent),
            "direct_company_sets": json.dumps({k: sorted(v) for k, v in direct_sets.items()}),
            "reconciled_company_sets": json.dumps({k: sorted(v) for k, v in reconciled_sets.items()}),
        })

    return pd.DataFrame(rows)


def _stock_list_segment_count(title: str) -> int:
    text = normalize_space(title)
    low = text.lower()

    # For date-bearing forms such as
    # "Stocks with momentum on Aug 5, 2026: A, B, C",
    # the first colon is the safest boundary because the date itself contains a comma.
    explicit_prefixes = (
        "trading idea", "trading ideas", "insider move", "insider moves",
        "stocks with momentum", "stock with momentum",
        "stocks to watch", "stock to watch", "stock picks", "stock pick",
    )
    if low.startswith(explicit_prefixes):
        if ":" in text:
            text = text.split(":", 1)[1].strip()
        else:
            # Handles "Trading ideas, A, B, C".
            text = re.sub(
                r"^(?:trading ideas?|insider moves?|stocks? to watch|stock picks?)\s*[,\-]\s*",
                "",
                text,
                flags=re.I,
            )

    return len([x for x in text.split(",") if normalize_space(x)])


def build_stock_list_coverage_report(
    articles: pd.DataFrame,
    matches: pd.DataFrame,
) -> pd.DataFrame:
    """Diagnostic coverage for stock-list headlines.

    Two separate ideas are measured:
    1. identity_to_target_conversion: of entities already detected confidently, how
       many are valid downstream targets?
    2. estimated_detection_coverage: how many visible list slots have at least a
       high-confidence or REVIEW company identity? This is only a diagnostic because
       some comma-separated slots can be non-listed names or contain >1 company.
    """
    rows = []
    if articles.empty:
        return pd.DataFrame()

    for _, article in articles.iterrows():
        source = str(article.get("source", ""))
        clean_title = strip_publisher(str(article.get("title", "")), source)
        clean_summary = strip_publisher(str(article.get("summary", "")), source)
        context = detect_article_context(clean_title, clean_summary)
        if context != "STOCK_LIST":
            continue

        news_id = str(article.get("news_id", ""))
        subset = matches[
            matches["news_id"].astype(str).eq(news_id)
            & matches["match_origin"].eq("DIRECT")
        ] if not matches.empty else pd.DataFrame()

        high = subset[
            subset["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
        ] if not subset.empty else pd.DataFrame()
        targets = high[
            high["downstream_target_eligible"].astype(int).eq(1)
        ] if not high.empty else pd.DataFrame()
        reviews = subset[
            subset["match_tier"].eq("REVIEW")
        ] if not subset.empty else pd.DataFrame()

        high_ids = set(high["security_id"].astype(str)) if not high.empty else set()
        review_ids = set(reviews["security_id"].astype(str)) if not reviews.empty else set()
        detected_ids = high_ids | review_ids

        identity_count = len(high_ids)
        detected_identity_count = len(detected_ids)
        target_count = int(targets["security_id"].nunique()) if not targets.empty else 0
        review_count = len(review_ids)
        segment_count = _stock_list_segment_count(clean_title)
        conversion = target_count / identity_count if identity_count else 1.0
        estimated_detection_coverage = min(
            1.0,
            detected_identity_count / segment_count if segment_count else 1.0,
        )

        low_recall_diagnostic = int(
            segment_count >= 5 and estimated_detection_coverage < 0.75
        )
        severe_low_recall_diagnostic = int(
            segment_count >= 5 and estimated_detection_coverage < 0.50
        )

        rows.append({
            "news_id": news_id,
            "group_id": article.get("group_id", ""),
            "title": article.get("title", ""),
            "source": source,
            "headline_segment_count": segment_count,
            "high_confidence_identity_count": identity_count,
            "review_identity_count": review_count,
            "detected_identity_count": detected_identity_count,
            "target_company_count": target_count,
            "identity_to_target_conversion": round(conversion, 4),
            "estimated_detection_coverage": round(estimated_detection_coverage, 4),
            "low_recall_diagnostic": low_recall_diagnostic,
            "severe_low_recall_diagnostic": severe_low_recall_diagnostic,
            "target_companies": "; ".join(targets["company_name"].astype(str)) if not targets.empty else "",
            "review_companies": "; ".join(reviews["company_name"].astype(str)) if not reviews.empty else "",
        })

    return pd.DataFrame(rows)


def structural_validation(
    matches: pd.DataFrame,
    master: pd.DataFrame,
) -> dict:
    errors = []
    if not matches.empty:
        if matches[["news_id", "security_id", "match_origin"]].astype(str).duplicated().any():
            errors.append("Duplicate news_id + security_id + match_origin rows.")
        unknown = set(matches["security_id"].astype(str)) - set(master["security_id"].astype(str))
        if unknown:
            errors.append(f"Unknown security IDs: {sorted(unknown)[:10]}")
    return {"passed": not errors, "errors": errors}


def quality_validation(
    matches: pd.DataFrame,
    mapping: pd.DataFrame,
    master: pd.DataFrame,
    duplicate_report: Optional[pd.DataFrame] = None,
    stock_list_report: Optional[pd.DataFrame] = None,
) -> dict:
    checks = {}

    if matches.empty:
        checks.update({
            "publisher_collision_high_confidence": 0,
            "generic_alias_high_confidence": 0,
            "eligible_missing_company_name": 0,
            "eligible_missing_sector": 0,
            "excluded_context_sentiment_eligible": 0,
            "person_reference_sentiment_eligible": 0,
            "bursa_exchange_reference_sentiment_eligible": 0,
            "bursa_market_movement_sentiment_eligible": 0,
            "known_alias_collision_sentiment_eligible": 0,
            "review_matches": 0,
        })
    else:
        high = matches[matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])].copy()
        publisher_collision = high.apply(
            lambda r: alias_is_publisher_collision(
                str(r.get("matched_alias", "")).upper(), str(r.get("source", ""))
            ) if str(r.get("match_origin", "")) == "DIRECT" else False,
            axis=1,
        )
        checks["publisher_collision_high_confidence"] = int(publisher_collision.sum())

        generic_high = high[
            high["matched_alias"].astype(str).map(norm_upper).isin(GENERIC_ALIAS_TERMS)
            & high["match_origin"].eq("DIRECT")
        ]
        checks["generic_alias_high_confidence"] = int(len(generic_high))

        eligible = matches[
            matches["sentiment_eligible"].astype(int).eq(1)
            | matches["article_price_candidate"].astype(int).eq(1)
        ]
        checks["eligible_missing_company_name"] = int(
            eligible["company_name"].fillna("").str.len().lt(3).sum()
        )
        eligible_non_upcoming = eligible[
            ~eligible["ipo_status"].astype(str).eq("UPCOMING_IPO")
        ]
        checks["eligible_missing_sector"] = int(
            eligible_non_upcoming["sector"].fillna("").str.len().lt(2).sum()
        )
        checks["excluded_context_sentiment_eligible"] = int(
            matches[
                matches["target_classification"].isin([
                    "ANALYST_SOURCE", "MARKET_REFERENCE", "DERIVATIVE_REFERENCE",
                    "PERSON_REFERENCE", "MENTION_ONLY"
                ])
                & matches["sentiment_eligible"].astype(int).eq(1)
            ].shape[0]
        )
        checks["person_reference_sentiment_eligible"] = int(
            matches[
                matches["target_classification"].eq("PERSON_REFERENCE")
                & matches["sentiment_eligible"].astype(int).eq(1)
            ].shape[0]
        )
        checks["bursa_exchange_reference_sentiment_eligible"] = int(
            matches[
                matches["security_id"].astype(str).eq("BURSA_1818")
                & matches["target_classification"].eq("MARKET_REFERENCE")
                & matches["sentiment_eligible"].astype(int).eq(1)
            ].shape[0]
        )
        checks["bursa_market_movement_sentiment_eligible"] = int(
            matches[
                matches["security_id"].astype(str).eq("BURSA_1818")
                & matches["title"].fillna("").astype(str).map(bursa_market_movement_headline)
                & matches["sentiment_eligible"].astype(int).eq(1)
            ].shape[0]
        )

        def _known_collision_row(row) -> bool:
            sid = str(row.get("security_id", ""))
            title = str(row.get("title", ""))
            if sid == "BURSA_5088" and re.search(r"\bApex(?:[-\s]+)(?:court|Healthcare|Brasil|Securities)\b", title, re.I):
                return True
            if sid == "BURSA_5115" and re.search(r"\bShah\s+Alam\b", title, re.I):
                return True
            if sid == "BURSA_7081" and (
                re.search(r"\bNova\s+Pharma(?:\s+Solutions)?\b", title, re.I)
                or (re.search(r"\bPharma\b", title) and not re.search(r"\bPharmaniaga\b", title, re.I))
            ):
                return True
            if sid == "BURSA_0201" and re.search(r"\bNova\s+Pharma(?:\s+Solutions)?\b", title, re.I):
                return True
            return False

        checks["known_alias_collision_sentiment_eligible"] = int(
            matches[
                matches.apply(_known_collision_row, axis=1)
                & matches["sentiment_eligible"].astype(int).eq(1)
            ].shape[0]
        )
        checks["review_matches"] = int(matches["match_tier"].eq("REVIEW").sum())

    name_completeness = float(master["company_name"].map(lambda x: has_usable_text(x, 3)).mean())
    sector_completeness = float(master["sector"].map(lambda x: has_usable_text(x, 2)).mean())
    market_completeness = float(master["market"].map(lambda x: has_usable_text(x, 3)).mean())

    checks["security_name_completeness"] = round(name_completeness, 4)
    checks["security_sector_completeness"] = round(sector_completeness, 4)
    checks["security_market_completeness"] = round(market_completeness, 4)
    checks["security_metadata_incomplete_count"] = int(master["metadata_status"].ne("COMPLETE").sum())
    checks["multi_company_target_articles"] = int(mapping["is_multi_company"].sum()) if not mapping.empty else 0
    checks["target_matched_articles"] = int(mapping["target_company_count"].gt(0).sum()) if not mapping.empty else 0

    # Verified historical issuers used by this project's news corpus. A current
    # Bursa universe is not sufficient because a company can be delisted after
    # the article date. These checks prevent RELEASE READY from passing when the
    # reference master silently loses a known historical issuer.
    required_historical = {
        "7090": ("Apex Healthcare", "7090.KL"),
        "03006": ("Nova Pharma", "03006.KL"),
    }
    master_codes = set(master.get("stock_code", pd.Series(dtype=str)).fillna("").astype(str))
    checks["verified_historical_missing_master"] = int(
        sum(code not in master_codes for code in required_historical)
    )
    unresolved_historical = 0
    historical_article_count = 0
    if not mapping.empty and "title" in mapping.columns:
        for code, (phrase, ticker) in required_historical.items():
            subset = mapping[
                mapping["title"].fillna("").astype(str).str.contains(
                    phrase, case=False, regex=False
                )
            ]
            historical_article_count += int(len(subset))
            for _, row in subset.iterrows():
                tickers = {
                    value.strip()
                    for value in str(row.get("target_tickers", "") or "").split(";")
                    if value.strip() and value.strip().lower() != "nan"
                }
                if ticker not in tickers:
                    unresolved_historical += 1
    checks["verified_historical_article_count"] = historical_article_count
    checks["verified_historical_unresolved_articles"] = unresolved_historical

    if duplicate_report is None or duplicate_report.empty:
        checks["exact_duplicate_family_count"] = 0
        checks["exact_duplicate_direct_consistency"] = 1.0
        checks["exact_duplicate_reconciled_consistency"] = 1.0
    else:
        checks["exact_duplicate_family_count"] = int(len(duplicate_report))
        checks["exact_duplicate_direct_consistency"] = round(float(duplicate_report["direct_consistent"].mean()), 4)
        checks["exact_duplicate_reconciled_consistency"] = round(float(duplicate_report["reconciled_consistent"].mean()), 4)

    if stock_list_report is None or stock_list_report.empty:
        checks["stock_list_article_count"] = 0
        checks["stock_list_identity_to_target_conversion"] = 1.0
        checks["stock_list_estimated_detection_coverage"] = 1.0
        checks["stock_list_low_recall_diagnostic_count"] = 0
        checks["stock_list_severe_low_recall_diagnostic_count"] = 0
    else:
        total_identity = int(stock_list_report["high_confidence_identity_count"].sum())
        total_target = int(stock_list_report["target_company_count"].sum())
        total_detected = int(stock_list_report["detected_identity_count"].sum())
        total_segments = int(stock_list_report["headline_segment_count"].sum())
        checks["stock_list_article_count"] = int(len(stock_list_report))
        checks["stock_list_identity_to_target_conversion"] = round(
            total_target / total_identity if total_identity else 1.0, 4
        )
        checks["stock_list_estimated_detection_coverage"] = round(
            min(1.0, total_detected / total_segments) if total_segments else 1.0, 4
        )
        checks["stock_list_low_recall_diagnostic_count"] = int(
            stock_list_report["low_recall_diagnostic"].sum()
        )
        checks["stock_list_severe_low_recall_diagnostic_count"] = int(
            stock_list_report["severe_low_recall_diagnostic"].sum()
        )

    matching_safety_pass = (
        checks["publisher_collision_high_confidence"] == 0
        and checks["generic_alias_high_confidence"] == 0
        and checks["eligible_missing_company_name"] == 0
        and checks["eligible_missing_sector"] == 0
        and checks["person_reference_sentiment_eligible"] == 0
        and checks["bursa_exchange_reference_sentiment_eligible"] == 0
        and checks["bursa_market_movement_sentiment_eligible"] == 0
        and checks["known_alias_collision_sentiment_eligible"] == 0
    )

    subject_identification_pass = checks["excluded_context_sentiment_eligible"] == 0
    duplicate_consistency_pass = checks["exact_duplicate_reconciled_consistency"] >= 0.95
    stock_list_conversion_pass = checks["stock_list_identity_to_target_conversion"] >= 0.98
    stock_list_detection_pass = (
        checks["stock_list_estimated_detection_coverage"] >= 0.80
        and checks["stock_list_severe_low_recall_diagnostic_count"] == 0
    )
    master_completeness_pass = (
        name_completeness >= 0.98
        and sector_completeness >= 0.95
        and market_completeness >= 0.98
    )
    verified_historical_reference_pass = (
        checks["verified_historical_missing_master"] == 0
        and checks["verified_historical_unresolved_articles"] == 0
    )

    release_ready = (
        matching_safety_pass
        and subject_identification_pass
        and duplicate_consistency_pass
        and stock_list_conversion_pass
        and stock_list_detection_pass
        and master_completeness_pass
        and verified_historical_reference_pass
    )

    warnings = []
    if checks["review_matches"] == 0:
        warnings.append("No REVIEW matches were produced; confidence calibration may be too aggressive.")
    if checks["person_reference_sentiment_eligible"] > 0:
        warnings.append("Person-name alias collisions remain sentiment-eligible; investigate WONG/person-name handling.")
    if checks["bursa_exchange_reference_sentiment_eligible"] > 0:
        warnings.append("Bursa exchange/venue references remain sentiment-eligible; investigate BURSA context handling.")
    if checks["bursa_market_movement_sentiment_eligible"] > 0:
        warnings.append("Bursa market-movement headlines remain sentiment-eligible; investigate Bursa corporate-vs-market handling.")
    if checks["known_alias_collision_sentiment_eligible"] > 0:
        warnings.append("Known APEX/ALAM/PHARMA/NOVA alias collisions remain sentiment-eligible; investigate identity guards.")
    if checks["verified_historical_missing_master"] > 0:
        warnings.append("Verified historical issuer(s) are missing from the security master; historical news recall is incomplete.")
    if checks["verified_historical_unresolved_articles"] > 0:
        warnings.append(
            f'{checks["verified_historical_unresolved_articles"]} Apex Healthcare/Nova Pharma article(s) remain unresolved to the verified historical issuer.'
        )
    if name_completeness < 0.98:
        warnings.append(f"Security-master company-name completeness is {name_completeness:.1%}; target >=98%.")
    if sector_completeness < 0.95:
        warnings.append(f"Security-master sector completeness is {sector_completeness:.1%}; target >=95%.")
    if checks["exact_duplicate_reconciled_consistency"] < 0.95:
        warnings.append("Exact-duplicate reconciled company sets are below 95% consistency.")
    if not stock_list_conversion_pass:
        warnings.append("Some high-confidence companies in stock-list headlines are still not converted into prediction targets.")
    if checks["stock_list_low_recall_diagnostic_count"] > 0:
        warnings.append(
            f'{checks["stock_list_low_recall_diagnostic_count"]} stock-list headline(s) have estimated detection coverage below 75%; verify them in manual ground truth.'
        )
    if not stock_list_detection_pass:
        warnings.append(
            "Estimated stock-list entity detection coverage is below the technical safety threshold (80%) or a severe <50% case exists."
        )

    return {
        "passed": release_ready,
        "matching_safety_pass": matching_safety_pass,
        "subject_identification_pass": subject_identification_pass,
        "duplicate_consistency_pass": duplicate_consistency_pass,
        "stock_list_conversion_pass": stock_list_conversion_pass,
        "stock_list_detection_pass": stock_list_detection_pass,
        "master_completeness_pass": master_completeness_pass,
        "verified_historical_reference_pass": verified_historical_reference_pass,
        "release_ready": release_ready,
        "checks": checks,
        "warnings": warnings,
    }

def build_evaluation_sample(
    mapping: pd.DataFrame,
    sample_size: int,
) -> pd.DataFrame:
    """Create a deterministic, exactly-sized manual ground-truth sample.

    Hard cases are deliberately over-sampled, then any shortfall caused by overlap is
    filled from the remaining unique news IDs.
    """
    if mapping.empty:
        return pd.DataFrame()

    target_size = min(int(sample_size), int(mapping["news_id"].nunique()))
    work = mapping.drop_duplicates("news_id").copy()

    stock_lists = work[work.get("article_context", "").astype(str).eq("STOCK_LIST")]
    multi = work[work["is_multi_company"].eq(1)]
    review_or_mention = work[work["mapping_status"].isin(["MENTION_ONLY", "REVIEW_ONLY"])]
    no_match = work[work["mapping_status"].eq("NO_MATCH")]
    ipo_like = work[
        work["title"].astype(str).str.contains(
            r"\bIPO\b|initial public offering|ACE Market|Main Market|listing|debut",
            case=False, na=False, regex=True,
        )
    ]
    market_analyst = work[
        work["title"].astype(str).str.contains(
            r"Bursa|Research|analyst|Investment|market|KLCI",
            case=False, na=False, regex=True,
        )
    ]
    matched = work[work["target_company_count"].gt(0)]

    frames = []
    strata = [
        (stock_lists, 0.24, "STOCK_LIST"),
        (multi, 0.16, "MULTI_TARGET"),
        (review_or_mention, 0.14, "REVIEW_OR_MENTION"),
        (ipo_like, 0.12, "IPO_OR_LISTING"),
        (market_analyst, 0.12, "MARKET_OR_ANALYST"),
        (no_match, 0.10, "NO_MATCH"),
        (matched, 0.12, "GENERAL_MATCHED"),
    ]

    for frame, share, label in strata:
        if frame.empty:
            continue
        n = min(len(frame), max(1, int(round(target_size * share))))
        picked = frame.sample(n=n, random_state=461).copy()
        picked["sampling_stratum"] = label
        frames.append(picked)

    sample = pd.concat(frames, ignore_index=True) if frames else work.iloc[0:0].copy()
    sample = sample.drop_duplicates("news_id", keep="first")

    if len(sample) < target_size:
        used = set(sample["news_id"].astype(str)) if not sample.empty else set()
        remaining = work[~work["news_id"].astype(str).isin(used)].copy()
        need = min(target_size - len(sample), len(remaining))
        if need > 0:
            filler = remaining.sample(n=need, random_state=462).copy()
            filler["sampling_stratum"] = "FILLER_UNIQUE"
            sample = pd.concat([sample, filler], ignore_index=True)

    sample = sample.drop_duplicates("news_id", keep="first").head(target_size).copy()
    sample["predicted_target_companies"] = sample.get("target_companies", "")
    sample["predicted_target_tickers"] = sample.get("target_tickers", "")
    sample["expected_companies_manual"] = ""
    sample["prediction_correct_manual"] = ""
    sample["false_positive_companies_manual"] = ""
    sample["missed_companies_manual"] = ""
    sample["notes_manual"] = ""
    return sample


def _sqlite_type_for_series(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series.dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series.dtype):
        return "REAL"
    return "TEXT"


def _append_sqlite_with_schema_migration(
    conn: sqlite3.Connection,
    table_name: str,
    frame: pd.DataFrame,
) -> None:
    """Append a DataFrame while evolving an older v4.x run-log table safely."""
    if frame.empty:
        return

    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()

    if not table_exists:
        frame.to_sql(table_name, conn, if_exists="replace", index=False)
        return

    existing_columns = {
        row[1] for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    }

    for column in frame.columns:
        if column not in existing_columns:
            sql_type = _sqlite_type_for_series(frame[column])
            safe_column = str(column).replace('"', '""')
            conn.execute(
                f'ALTER TABLE "{table_name}" ADD COLUMN "{safe_column}" {sql_type}'
            )

    frame.to_sql(table_name, conn, if_exists="append", index=False)


def save_database(
    config: MatchingConfig,
    outputs: Dict[str, pd.DataFrame],
    meta: dict,
) -> None:
    if not config.save_database:
        return
    config.database_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.db_path) as conn:
        for name, frame in outputs.items():
            frame.to_sql(name, conn, if_exists="replace", index=False)
        run_row = pd.DataFrame([{
            "matching_run_id": meta["matching_run_id"],
            "schema_version": SCHEMA_VERSION,
            "completed_at": meta["completed_at"],
            "processed_articles": meta["processed_articles"],
            "direct_eligible_pairs": meta["direct_eligible_pairs"],
            "multi_company_articles": meta["multi_company_articles"],
            "structural_validation_json": json.dumps(meta["structural_validation"], ensure_ascii=False),
            "quality_validation_json": json.dumps(meta["quality_validation"], ensure_ascii=False),
        }])
        _append_sqlite_with_schema_migration(
            conn, "stock_matching_runs", run_row
        )


def run_news_stock_matching(
    config: Optional[MatchingConfig] = None,
) -> Dict[str, object]:
    config = config or MatchingConfig()
    for directory in (
        config.master_dir, config.latest_dir, config.archive_dir, config.database_dir
    ):
        directory.mkdir(parents=True, exist_ok=True)

    run_id = f"MATCHRUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    started_at = utc_string()
    articles, master, aliases = prepare(config)

    master_lookup = master.drop_duplicates("security_id").set_index("security_id")
    alias_index = build_alias_index(aliases)

    evidence_rows = []
    unmatched_rows = []

    total = len(articles)
    for n, (_, article) in enumerate(articles.iterrows(), start=1):
        if n == 1 or n % 25 == 0 or n == total:
            print(f"Matching article {n}/{total}")

        source = str(article.get("source", ""))
        clean_title = strip_publisher(str(article.get("title", "")), source)
        clean_summary = strip_publisher(str(article.get("summary", "")), source)
        article_context = detect_article_context(clean_title, clean_summary)
        sentences = split_sentences(clean_title, clean_summary, source)
        matched_aliases: Set[str] = set()

        for sentence_index, sentence in enumerate(sentences):
            candidates = candidate_aliases(sentence, aliases, alias_index)
            selected_hits = select_sentence_alias_hits(
                sentence,
                source,
                candidates,
                is_title_sentence=(sentence_index == 0),
                clean_title=clean_title,
                article_context=article_context,
            )

            for hit in selected_hits:
                alias_row = aliases.loc[hit["alias_index"]]
                alias = str(alias_row["alias_normalized"]).strip()
                score = float(hit["score"])
                raw_tier = str(hit["raw_tier"])
                evidence = list(hit["evidence"])

                sid = str(alias_row["security_id"])
                if sid not in master_lookup.index:
                    continue
                security = master_lookup.loc[sid]
                matched_aliases.add(alias)

                company_role = detect_role(sentence)
                mention_role, target_signal, target_reason = classify_company_mention(
                    alias_row,
                    sentence,
                    clean_title,
                    article_context,
                    company_role,
                )

                evidence_rows.append({
                    "matching_run_id": run_id,
                    "schema_version": SCHEMA_VERSION,
                    "news_id": article.get("news_id", ""),
                    "group_id": article.get("group_id", ""),
                    "group_label": article.get("group_label", ""),
                    "article_role": article.get("article_role", ""),
                    "group_status": article.get("group_status", ""),
                    "relation_to_primary": article.get("relation_to_primary", ""),
                    "primary_news_id": article.get("primary_news_id", ""),
                    "source": source,
                    "title": article.get("title", ""),
                    "url": article.get("url", ""),
                    "published_datetime": article.get("published_datetime", ""),
                    "collection_status": article.get("collection_status", ""),
                    "article_context": article_context,
                    "security_id": sid,
                    "company_name": security.get("company_name", ""),
                    "short_name": security.get("short_name", ""),
                    "stock_code": security.get("stock_code", ""),
                    "yahoo_ticker": security.get("yahoo_ticker", ""),
                    "market": security.get("market", ""),
                    "sector": security.get("sector", ""),
                    "subsector": security.get("subsector", ""),
                    "metadata_status": security.get("metadata_status", ""),
                    "listing_status": security.get("listing_status", ""),
                    "ipo_status": security.get("ipo_status", ""),
                    "matched_alias": alias_row.get("alias", ""),
                    "alias_type": alias_row.get("alias_type", ""),
                    "sentence_index": sentence_index,
                    "matched_sentence": sentence,
                    "sentiment_context": context_window(sentences, sentence_index),
                    "company_role": company_role,
                    "mention_role": mention_role,
                    "target_signal": target_signal,
                    "target_reason": target_reason,
                    "raw_score": score,
                    "raw_tier": raw_tier,
                    "raw_evidence": "; ".join(evidence),
                })

        for phrase in extract_unmatched_orgs(clean_title, matched_aliases):
            unmatched_rows.append({
                "matching_run_id": run_id,
                "news_id": article.get("news_id", ""),
                "group_id": article.get("group_id", ""),
                "title": article.get("title", ""),
                "candidate_entity": phrase,
                "review_reason": "Organisation-like phrase not covered by any matched alias.",
                "suggested_action": "Check alias variant, IPO, rename, subsidiary, foreign/private company.",
            })

    direct_matches = aggregate_direct_evidence(evidence_rows, config)
    inherited = apply_exact_duplicate_inheritance(articles, direct_matches)

    if direct_matches.empty and inherited.empty:
        all_matches = pd.DataFrame()
    elif inherited.empty:
        all_matches = direct_matches.copy()
    elif direct_matches.empty:
        all_matches = inherited.copy()
    else:
        all_matches = pd.concat([direct_matches, inherited], ignore_index=True)

    if not all_matches.empty:
        all_matches = all_matches.drop_duplicates(
            ["news_id", "security_id", "match_origin"], keep="last"
        ).sort_values(["news_id", "match_score"], ascending=[True, False]).reset_index(drop=True)

    mapping = article_mapping(all_matches, articles)
    group_mapping = build_group_company_mapping(all_matches, articles)
    review = all_matches[
        all_matches["match_tier"].eq("REVIEW")
    ].copy() if not all_matches.empty else pd.DataFrame()
    subject_review = all_matches[
        all_matches["match_origin"].eq("DIRECT")
        & all_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
        & all_matches["downstream_target_eligible"].astype(int).eq(0)
    ].copy() if not all_matches.empty else pd.DataFrame()
    unmatched = pd.DataFrame(unmatched_rows)
    duplicate_report = build_duplicate_consistency_report(articles, direct_matches, all_matches)
    stock_list_report = build_stock_list_coverage_report(articles, all_matches)
    evaluation_sample = build_evaluation_sample(mapping, config.evaluation_sample_size)

    structural = structural_validation(all_matches, master)
    quality = quality_validation(
        all_matches, mapping, master, duplicate_report, stock_list_report
    )

    if not structural["passed"]:
        raise RuntimeError("Structural validation failed: " + " | ".join(structural["errors"]))

    outputs = {
        "news_company_matches": all_matches,
        "news_stock_mapping": mapping,
        "group_company_mapping": group_mapping,
        "company_match_review": review,
        "unmatched_company_entities": unmatched,
        "stock_matching_evaluation_sample": evaluation_sample,
        "company_subject_review": subject_review,
        "duplicate_consistency_report": duplicate_report,
        "stock_list_coverage_report": stock_list_report,
    }

    direct_targets = all_matches[
        all_matches["match_origin"].eq("DIRECT")
        & all_matches["match_tier"].isin(["CONFIRMED", "STRONG", "IPO_MATCH"])
        & all_matches["downstream_target_eligible"].astype(int).eq(1)
    ] if not all_matches.empty else pd.DataFrame()

    meta = {
        "schema_version": SCHEMA_VERSION,
        "matching_run_id": run_id,
        "started_at": started_at,
        "completed_at": utc_string(),
        "processed_articles": int(len(articles)),
        "direct_eligible_pairs": int(
            direct_targets[["news_id", "security_id"]].drop_duplicates().shape[0]
        ) if not direct_targets.empty else 0,
        "matched_articles": int(direct_targets["news_id"].nunique()) if not direct_targets.empty else 0,
        "multi_company_articles": int(mapping["is_multi_company"].sum()) if not mapping.empty else 0,
        "review_matches": int(len(review)),
        "subject_review_rows": int(len(subject_review)),
        "exact_duplicate_inherited_rows": int(len(inherited)),
        "stock_list_articles": int(len(stock_list_report)),
        "stock_list_low_recall_diagnostic_count": int(
            stock_list_report["low_recall_diagnostic"].sum()
        ) if not stock_list_report.empty else 0,
        "stock_list_severe_low_recall_diagnostic_count": int(
            stock_list_report["severe_low_recall_diagnostic"].sum()
        ) if not stock_list_report.empty else 0,
        "unmatched_entity_candidates": int(len(unmatched)),
        "structural_validation": structural,
        "quality_validation": quality,
    }

    atomic_csv(all_matches, config.matches_master_path)
    for name, filename in OUTPUT_FILENAMES.items():
        atomic_csv(outputs[name], config.root() / filename)
        atomic_csv(outputs[name], config.latest_dir / filename)
        atomic_csv(outputs[name], config.archive_dir / f"{run_id}_{filename}")

    config.schema_path.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "updated_at": meta["completed_at"]}, indent=2),
        encoding="utf-8",
    )
    (config.latest_dir / "stock_matching_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_database(config, outputs, meta)

    print("=" * 78)
    print("03B–03E Multi-Company Target Matching v4.6.7 completed")
    print("=" * 78)
    print(f"Processed articles: {meta['processed_articles']}")
    print(f"Downstream target news-company pairs: {meta['direct_eligible_pairs']}")
    print(f"Target-matched articles: {meta['matched_articles']}")
    print(f"Multi-target articles: {meta['multi_company_articles']}")
    print(f"REVIEW identity matches: {meta['review_matches']}")
    print(f"Mention-only / excluded subject rows: {meta['subject_review_rows']}")
    print(f"Exact-duplicate inherited rows: {meta['exact_duplicate_inherited_rows']}")
    print(f"Structural validation: {structural['passed']}")
    print(f"Matching safety pass: {quality['matching_safety_pass']}")
    print(f"Subject identification pass: {quality['subject_identification_pass']}")
    print(f"Duplicate consistency pass: {quality['duplicate_consistency_pass']}")
    print(f"Master completeness pass: {quality['master_completeness_pass']}")
    print(f"RELEASE READY FOR 04: {quality['release_ready']}")
    for key, value in quality["checks"].items():
        print(f"- {key}: {value}")
    for warning in quality["warnings"]:
        print(f"WARNING: {warning}")
    print("=" * 78)

    return {"meta": meta, "outputs": outputs}

if __name__ == "__main__":
    run_news_stock_matching(MatchingConfig())
