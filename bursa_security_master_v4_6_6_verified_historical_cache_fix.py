
"""
03A — Bursa Security Master v4.6.5
================================
Builds a persistent company-level Bursa Malaysia security master.

Primary source:
- Bursa Malaysia's daily "Closing Price for All Listed Securities" PDF.
  It contains Stock Code, Stock Name, Stock Long Name, Board and Sector.

Fallback / enrichment:
- KLSE Screener live universe for sector/subsector/market and current counters.
- KLSE Screener IPO page for upcoming/newly-listed IPOs.
- KLSE individual stock pages only when a company name is still unresolved.

Only company-like ordinary counters are retained. Structured warrants, warrants,
loan stocks and similar derivative securities are excluded from the company
matching universe.

The pipeline explicitly reports metadata completeness rather than silently
claiming full coverage. v4.6.4 also preserves historical/delisted company
identities for historical-news matching while suppressing risky stale short aliases.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    import pdfplumber
except Exception:
    pdfplumber = None

SCHEMA_VERSION = "4.6.6"

BURSA_DAILY_PDF_TEMPLATE = (
    "https://www.bursamalaysia.com/misc/missftp/securities/"
    "securities_equities_year_end_closing_prices_{date}.pdf"
)
KLSE_UNIVERSE_URL = "https://www.klsescreener.com/v2/screener/quote_results"
KLSE_IPO_URL = "https://www.klsescreener.com/v2/ipos"
KLSE_STOCK_URL = "https://www.klsescreener.com/v2/stocks/view/{code}"
STOCKANALYSIS_LIST_URL = "https://stockanalysis.com/list/bursa-malaysia/?page={page}"
BURSA_OFFICIAL_REFERENCE_URLS = [
    "https://www.bursamalaysia.com/misc/missftp/securities/securities_equities_year_end_closing_prices_20250702.pdf",
    "https://www.bursamalaysia.com/misc/missftp/securities/securities_equities_year_end_closing_prices_20250704.pdf",
]

ALLOWED_BOARDS = {"MAIN MARKET", "ACE MARKET", "LEAP MARKET"}

# Verified historical securities that are present in the project news history but
# can disappear from current-universe sources after delisting.  These rows are
# intentionally narrow and auditable rather than a broad stale-universe import.
VERIFIED_HISTORICAL_SECURITIES = [
    {
        "stock_code": "7090",
        "short_name": "AHEALTH",
        "company_name": "Apex Healthcare Berhad",
        "market": "MAIN MARKET",
        "sector": "HEALTH CARE",
        "subsector": "",
        "ipo_status": "LISTED",
        "data_source": "VERIFIED_HISTORICAL_REFERENCE",
        "company_name_source": "VERIFIED_HISTORICAL_REFERENCE",
    },
    {
        "stock_code": "03006",
        "short_name": "NPS",
        "company_name": "Nova Pharma Solutions Berhad",
        "market": "LEAP MARKET",
        "sector": "HEALTH CARE",
        "subsector": "",
        "ipo_status": "LISTED",
        "data_source": "VERIFIED_HISTORICAL_REFERENCE",
        "company_name_source": "VERIFIED_HISTORICAL_REFERENCE",
    },
]

# Historical counters do not receive their broad old short-name aliases by
# default. Only these explicitly reviewed media-name aliases are enabled.
VERIFIED_HISTORICAL_SAFE_ALIASES = {
    "03006": [("Nova Pharma", "HISTORICAL_CURATED_ALIAS", 0.97)],
}



def ensure_verified_historical_rows(master: pd.DataFrame, sync_time: str) -> pd.DataFrame:
    """Guarantee that the narrowly verified historical issuers exist in the master.

    This is intentionally called in BOTH the live-refresh and recent-cache paths.
    v4.6.5 could upgrade a recent v4.6.4 cache without ever injecting these rows,
    which made the file report schema 4.6.5 while AHEALTH/NPS were still absent.
    """
    result = master.copy() if master is not None else pd.DataFrame()

    # Preserve a stable column order while allowing older cached masters to miss
    # newer bookkeeping fields.
    base_columns = [
        "stock_code", "short_name", "company_name", "market", "sector", "subsector",
        "ipo_status", "data_source", "company_name_source", "security_id",
        "yahoo_ticker", "listing_status", "is_active", "schema_version",
        "last_verified_at", "first_seen_at", "metadata_status",
    ]
    for col in base_columns:
        if col not in result.columns:
            result[col] = ""

    existing_codes = set(result["stock_code"].astype(str).map(clean_code)) if not result.empty else set()
    additions = []
    for row in VERIFIED_HISTORICAL_SECURITIES:
        code = clean_code(row.get("stock_code", ""))
        if not code or code in existing_codes:
            continue
        additions.append({
            "stock_code": code,
            "short_name": fix_mojibake(row.get("short_name", "")),
            "company_name": fix_mojibake(row.get("company_name", "")),
            "market": normalize_space(row.get("market", "")).upper(),
            "sector": normalize_space(row.get("sector", "")).upper(),
            "subsector": normalize_space(row.get("subsector", "")).upper(),
            "ipo_status": "LISTED",
            "data_source": "VERIFIED_HISTORICAL_REFERENCE",
            "company_name_source": "VERIFIED_HISTORICAL_REFERENCE",
            "security_id": f"BURSA_{code}",
            "yahoo_ticker": f"{code}.KL",
            "listing_status": "HISTORICAL",
            "is_active": 0,
            "schema_version": SCHEMA_VERSION,
            "last_verified_at": sync_time,
            "first_seen_at": sync_time,
            "metadata_status": "COMPLETE",
        })
        existing_codes.add(code)

    if additions:
        add_df = pd.DataFrame(additions)
        for col in result.columns:
            if col not in add_df.columns:
                add_df[col] = ""
        for col in add_df.columns:
            if col not in result.columns:
                result[col] = ""
        result = pd.concat([result, add_df[result.columns]], ignore_index=True, sort=False)

    # Never reactivate a verified historical-only row merely because it came from
    # an old cache. If a future live universe genuinely contains the code again,
    # the live-refresh status assignment occurs before this helper and the row
    # will already exist, so we leave existing rows untouched here.
    result["schema_version"] = SCHEMA_VERSION
    return result

DERIVATIVE_NAME_PATTERNS = (
    "WARRANT", "CALL WARRANT", "PUT WARRANT", "CW ", "PW ",
    "LOAN STOCK", "ICULS", "RCPS", "RPS", "PREFERENCE SHARE",
    "STRUCTURED WARRANT", "ETF", "EXCHANGE TRADED FUND",
)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/125 Safari/537.36"
)


@dataclass
class SecurityMasterConfig:
    project_root: Path | str = Path(".")
    refresh_live: bool = True
    official_pdf_lookback_days: int = 3
    request_timeout_seconds: int = 25
    profile_workers: int = 4
    max_profile_requests: int = 80
    minimum_expected_companies: int = 1000
    minimum_name_completeness: float = 0.98
    minimum_sector_completeness: float = 0.95
    save_database: bool = True
    reuse_recent_master_hours: int = 18
    stockanalysis_pages: int = 3
    force_live_refresh: bool = False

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
    def master_path(self) -> Path:
        return self.master_dir / "bursa_security_master.csv"

    @property
    def alias_path(self) -> Path:
        return self.master_dir / "company_alias_master.csv"

    @property
    def db_path(self) -> Path:
        return self.database_dir / "stock_intelligence.db"

    @property
    def report_path(self) -> Path:
        return self.latest_dir / "security_master_sync_report.json"


def utc_string() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S%z")


def stable_hash(value: object, length: int = 18) -> str:
    return hashlib.sha1(
        str(value or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:length].upper()


def is_missing_like(value: object) -> bool:
    """Treat pandas missing values and serialized missing tokens as genuinely empty."""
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


def fix_mojibake(value: object) -> str:
    """Repair common UTF-8 text accidentally decoded as latin-1."""
    text = normalize_space(value)
    if not text:
        return ""
    if any(marker in text for marker in ("Ã", "Â", "â€", "â€™", "â€“")):
        try:
            repaired = text.encode("latin-1", errors="strict").decode("utf-8", errors="strict")
            if repaired:
                text = repaired
        except Exception:
            pass
    return text


def normalize_company(value: object) -> str:
    text = fix_mojibake(value).upper().replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9.'\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_symbol(value: object) -> str:
    text = fix_mojibake(value).upper()
    text = re.sub(r"\s*\[S\]\s*$", "", text, flags=re.I)
    return re.sub(r"[^A-Z0-9]", "", text)


def clean_code(value: object) -> str:
    return re.sub(r"[^0-9]", "", normalize_space(value))


def parse_date(value: object) -> str:
    dt = pd.to_datetime(value, errors="coerce", dayfirst=True)
    return "" if pd.isna(dt) else dt.strftime("%Y-%m-%d")


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str)
    except Exception:
        return pd.read_excel(path, dtype=str)


def http_get_bytes(url: str, timeout: int) -> Tuple[bytes, str]:
    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        if response.status_code == 200 and response.content:
            return response.content, ""
        return b"", f"HTTP {response.status_code}"
    except Exception as exc:
        return b"", str(exc)


def http_get_text(url: str, timeout: int) -> Tuple[str, str]:
    content, error = http_get_bytes(url, timeout)
    if error:
        return "", error
    try:
        return content.decode("utf-8", errors="replace"), ""
    except Exception as exc:
        return "", str(exc)


def find_latest_bursa_pdf(config: SecurityMasterConfig) -> Tuple[bytes, str, str]:
    today = datetime.now().date()
    last_error = ""
    for offset in range(config.official_pdf_lookback_days + 1):
        day = today - timedelta(days=offset)
        url = BURSA_DAILY_PDF_TEMPLATE.format(date=day.strftime("%Y%m%d"))
        content, error = http_get_bytes(url, config.request_timeout_seconds)
        if not error and content[:4] == b"%PDF" and len(content) > 5000:
            return content, url, day.strftime("%Y-%m-%d")
        last_error = error or "not a valid PDF"
    return b"", "", last_error or "No recent Bursa PDF found."


def _clean_pdf_cell(value: object) -> str:
    text = fix_mojibake(value)
    text = text.replace("\n", " ")
    return normalize_space(text)


def parse_bursa_pdf(pdf_bytes: bytes) -> pd.DataFrame:
    if not pdf_bytes or pdfplumber is None:
        return pd.DataFrame()

    rows: List[dict] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                if not table:
                    continue
                cleaned = [[_clean_pdf_cell(cell) for cell in row] for row in table if row]
                header_index = None
                for i, row in enumerate(cleaned[:6]):
                    joined = " | ".join(row).lower()
                    if "stock" in joined and "code" in joined and "sector" in joined:
                        header_index = i
                        break
                if header_index is None:
                    continue

                header = [re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_") for c in cleaned[header_index]]
                for raw in cleaned[header_index + 1:]:
                    if not any(raw):
                        continue
                    data = dict(zip(header, raw))
                    code = ""
                    short_name = ""
                    long_name = ""
                    board = ""
                    sector = ""

                    for key, value in data.items():
                        k = key.lower()
                        if "stock_code" in k or k == "code":
                            code = value
                        elif "stock_name" in k and "long" not in k:
                            short_name = value
                        elif "stock_long_name" in k or ("long" in k and "name" in k):
                            long_name = value
                        elif "board" in k:
                            board = value
                        elif "sector" in k:
                            sector = value

                    # Some extracted tables collapse Stock Name / Long Name columns.
                    if not code and raw:
                        code = raw[0]
                    if not short_name and len(raw) > 1:
                        short_name = raw[1]
                    if not long_name and len(raw) > 2:
                        long_name = raw[2]
                    if not board and len(raw) > 3:
                        board = raw[3]
                    if not sector and len(raw) > 4:
                        sector = raw[4]

                    rows.append({
                        "stock_code": clean_code(code),
                        "short_name": fix_mojibake(short_name),
                        "company_name": fix_mojibake(long_name),
                        "market": fix_mojibake(board).upper(),
                        "sector": fix_mojibake(sector).upper(),
                        "subsector": "",
                        "data_source": "BURSA_OFFICIAL_DAILY_PDF",
                    })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.drop_duplicates(["stock_code", "short_name", "company_name"])


def is_company_security(row: pd.Series) -> bool:
    code = clean_code(row.get("stock_code", ""))
    board = normalize_space(row.get("market", "")).upper()
    short_name = normalize_space(row.get("short_name", "")).upper()
    long_name = normalize_space(row.get("company_name", "")).upper()

    if not code or not code.isdigit():
        return False
    if len(code) not in {4, 5}:
        return False
    if board not in ALLOWED_BOARDS:
        return False

    combined = f"{short_name} {long_name}"
    if any(pattern in combined for pattern in DERIVATIVE_NAME_PATTERNS):
        return False
    # Ordinary company counters are numeric-only. Warrants generally have alpha suffixes
    # before clean_code(), so check original short-name patterns as a second guard.
    if re.search(r"-W[A-Z0-9]*\b", short_name):
        return False
    return True



def fetch_official_reference_pdf(
    config: SecurityMasterConfig,
) -> Tuple[bytes, str, str]:
    """
    Stable Bursa reference fallback.

    Bursa's downloadable closing-price file is useful as a code/name/board/sector
    dictionary for established counters even when the current dated endpoint is
    unavailable. Current listing status still comes from the live universe sources.
    """
    last_error = ""
    for url in BURSA_OFFICIAL_REFERENCE_URLS:
        content, error = http_get_bytes(url, config.request_timeout_seconds)
        if not error and content[:4] == b"%PDF" and len(content) > 5000:
            return content, url, "REFERENCE_2024_YEAR_END"
        last_error = error or "not a valid PDF"
    return b"", "", last_error or "Official Bursa reference PDF unavailable."


def parse_stockanalysis_list(html: str) -> pd.DataFrame:
    """
    Parse StockAnalysis' Bursa list. It provides a broad current mapping from
    Bursa short symbol -> full company name and is used only as enrichment.
    """
    if not html:
        return pd.DataFrame()

    rows = []
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        headers = [
            normalize_space(th.get_text(" ", strip=True)).lower()
            for th in table.find_all("th")
        ]
        if "symbol" not in headers or "company name" not in headers:
            continue

        symbol_idx = headers.index("symbol")
        company_idx = headers.index("company name")
        for tr in table.find_all("tr"):
            cells = [normalize_space(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
            if len(cells) <= max(symbol_idx, company_idx):
                continue
            symbol = fix_mojibake(cells[symbol_idx])
            company = fix_mojibake(cells[company_idx])
            if not symbol or not company:
                continue
            rows.append({
                "short_key": normalize_symbol(symbol),
                "short_name_stockanalysis": symbol,
                "company_name_stockanalysis": company,
                "company_name_source": "STOCKANALYSIS_DAILY_LIST",
            })
        if rows:
            break

    return pd.DataFrame(rows).drop_duplicates("short_key") if rows else pd.DataFrame()


def fetch_stockanalysis_names(config: SecurityMasterConfig) -> Tuple[pd.DataFrame, Dict[str, str]]:
    frames = []
    errors: Dict[str, str] = {}
    for page in range(1, max(1, config.stockanalysis_pages) + 1):
        url = STOCKANALYSIS_LIST_URL.format(page=page)
        html, error = http_get_text(url, config.request_timeout_seconds)
        if error:
            errors[f"STOCKANALYSIS_PAGE_{page}"] = error
            continue
        parsed = parse_stockanalysis_list(html)
        if parsed.empty:
            errors[f"STOCKANALYSIS_PAGE_{page}"] = "No parsable rows."
        else:
            frames.append(parsed)

    if not frames:
        return pd.DataFrame(), errors

    names = pd.concat(frames, ignore_index=True).drop_duplicates("short_key")
    return names, errors


def apply_stockanalysis_names(
    master: pd.DataFrame,
    names: pd.DataFrame,
) -> pd.DataFrame:
    if master.empty or names.empty:
        return master

    result = master.copy()
    result["_short_key"] = result["short_name"].map(normalize_symbol)
    name_lookup = names.drop_duplicates("short_key").set_index("short_key")

    if "company_name_source" not in result.columns:
        result["company_name_source"] = ""

    for idx, row in result.iterrows():
        key = row["_short_key"]
        if key in name_lookup.index:
            company = fix_mojibake(name_lookup.at[key, "company_name_stockanalysis"])
            if company:
                # Current daily list wins for the displayed company/legal name.
                # Code, board and sector still come from Bursa/KLSE sources.
                result.at[idx, "company_name"] = company
                result.at[idx, "company_name_source"] = "STOCKANALYSIS_DAILY_LIST"

    return result.drop(columns=["_short_key"])


def parse_klse_universe(html: str) -> pd.DataFrame:
    if not html:
        return pd.DataFrame()
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for table in soup.find_all("table"):
        headers = [
            normalize_space(th.get_text(" ", strip=True)).lower()
            for th in table.find_all("th")
        ]
        if not {"name", "code"}.issubset(set(headers)):
            continue

        for tr in table.find_all("tr"):
            cells = [normalize_space(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            short_name, code, category = cells[:3]
            code = clean_code(code)
            short_name = re.sub(r"\s*\[s\]\s*$", "", short_name, flags=re.I).strip()
            if not code or not short_name:
                continue

            lines = [normalize_space(x) for x in re.split(r"[\n,]+", category) if normalize_space(x)]
            market = ""
            sector = ""
            subsector = ""
            for part in lines:
                p = part.lower()
                if "main market" in p:
                    market = "MAIN MARKET"
                elif "ace market" in p:
                    market = "ACE MARKET"
                elif "leap market" in p:
                    market = "LEAP MARKET"

            non_market = [x for x in lines if "market" not in x.lower()]
            # KLSE often renders category as "Subsector / Sector".
            if len(non_market) == 1 and "/" in non_market[0]:
                left, right = [normalize_space(x) for x in non_market[0].split("/", 1)]
                subsector = left.upper()
                sector = right.upper()
            elif len(non_market) >= 2:
                # Prefer the broad final category as sector and the first as subsector.
                subsector = non_market[0].upper()
                sector = non_market[-1].upper()
            elif non_market:
                sector = non_market[0].upper()

            rows.append({
                "stock_code": code,
                "short_name": fix_mojibake(short_name),
                "company_name": "",
                "market": market,
                "sector": sector,
                "subsector": subsector,
                "data_source": "KLSE_SCREENER_UNIVERSE",
            })
        if rows:
            break
    return pd.DataFrame(rows).drop_duplicates("stock_code") if rows else pd.DataFrame()


def parse_klse_profile(html: str, code: str) -> dict:
    if not html:
        return {}
    soup = BeautifulSoup(html, "html.parser")
    title = fix_mojibake(soup.title.get_text(" ", strip=True) if soup.title else "")
    text = fix_mojibake(soup.get_text(" ", strip=True))

    company_name = ""
    short_name = ""

    patterns = [
        rf"^\s*([^:|]+)\s*:\s*(.+?)\s*\(\s*{re.escape(code)}\s*\)",
        rf"(.+?)\s*\(\s*{re.escape(code)}\s*\)\s*\|\s*KLSE Screener",
    ]
    for pattern in patterns:
        match = re.search(pattern, title, flags=re.I)
        if match:
            if match.lastindex and match.lastindex >= 2:
                short_name = normalize_space(match.group(1))
                company_name = normalize_space(match.group(2))
            else:
                company_name = normalize_space(match.group(1))
            break

    if not company_name:
        summary_match = re.search(
            r"([A-Z0-9&.,'()\- ]{4,}?(?:BERHAD|BHD|LIMITED|LTD))\s+KLSE\s+Summary",
            text,
            flags=re.I,
        )
        if summary_match:
            company_name = normalize_space(summary_match.group(1))

    return {
        "company_name": fix_mojibake(company_name),
        "short_name_profile": fix_mojibake(short_name),
    }


def enrich_missing_names(frame: pd.DataFrame, config: SecurityMasterConfig) -> pd.DataFrame:
    result = frame.copy()
    missing = result[
        result["company_name"].fillna("").str.len().lt(3)
    ]["stock_code"].astype(str).tolist()

    if not missing:
        return result

    if len(missing) > config.max_profile_requests:
        missing = missing[: config.max_profile_requests]

    print(f"Resolving {len(missing)} missing company names from stock profiles...")

    def fetch(code: str) -> Tuple[str, dict]:
        url = KLSE_STOCK_URL.format(code=code)
        for attempt in range(3):
            html, error = http_get_text(url, config.request_timeout_seconds)
            if html:
                return code, parse_klse_profile(html, code)
            time.sleep(0.6 * (attempt + 1))
        return code, {}

    results: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=config.profile_workers) as executor:
        futures = {executor.submit(fetch, code): code for code in missing}
        done = 0
        for future in as_completed(futures):
            code, profile = future.result()
            results[code] = profile
            done += 1
            if done % 25 == 0 or done == len(missing):
                print(f"Name enrichment: {done}/{len(missing)}")

    for idx, row in result.iterrows():
        code = str(row["stock_code"])
        profile = results.get(code, {})
        if len(str(row.get("company_name", ""))) < 3 and profile.get("company_name"):
            result.at[idx, "company_name"] = profile["company_name"]
            result.at[idx, "company_name_source"] = "KLSE_STOCK_PROFILE"
        if not str(row.get("short_name", "")) and profile.get("short_name_profile"):
            result.at[idx, "short_name"] = profile["short_name_profile"]

    return result


def parse_klse_ipo(html: str) -> pd.DataFrame:
    if not html:
        return pd.DataFrame()
    soup = BeautifulSoup(html, "html.parser")
    rows = []

    # Determine section using visible page order.
    all_text = soup.get_text("\n", strip=True)
    past_marker = all_text.lower().find("past ipos")

    for anchor in soup.find_all("a", href=re.compile(r"/v2/stocks/view/")):
        href = anchor.get("href", "")
        code_match = re.search(r"/view/([0-9]+)", href)
        if not code_match:
            continue
        code = clean_code(code_match.group(1))
        short_name = normalize_space(anchor.get_text(" ", strip=True))
        if not code or not short_name:
            continue

        container = anchor
        for _ in range(7):
            if container.parent is None:
                break
            container = container.parent
            ctext = normalize_space(container.get_text(" ", strip=True))
            if "Board:" in ctext or "Issue Size:" in ctext:
                break
        ctext = normalize_space(container.get_text(" ", strip=True))

        board_match = re.search(r"Board:\s*(Main Market|ACE Market|LEAP Market)", ctext, re.I)
        sector_match = re.search(
            r"Sector:\s*(.+?)(?:\s+Sub sector:|\s+\d+\s+(?:day|week|month)|$)",
            ctext, re.I,
        )
        company_match = re.search(
            rf"{re.escape(short_name)}\s+(.+?(?:BERHAD|BHD|LIMITED|LTD))\b",
            ctext, re.I,
        )

        # Approximate section by source position in page HTML.
        anchor_pos = all_text.find(short_name)
        status = "NEWLY_LISTED" if past_marker >= 0 and anchor_pos > past_marker else "UPCOMING_IPO"

        rows.append({
            "stock_code": code,
            "short_name": fix_mojibake(short_name),
            "company_name": fix_mojibake(company_match.group(1)) if company_match else "",
            "market": normalize_space(board_match.group(1)).upper() if board_match else "",
            "sector": normalize_space(sector_match.group(1)).upper() if sector_match else "",
            "subsector": "",
            "ipo_status": status,
            "data_source": "KLSE_SCREENER_IPO",
        })

    return pd.DataFrame(rows).drop_duplicates(["stock_code", "ipo_status"]) if rows else pd.DataFrame()


def merge_sources(
    official: pd.DataFrame,
    klse: pd.DataFrame,
    ipo: pd.DataFrame,
    existing: pd.DataFrame,
    sync_time: str,
) -> pd.DataFrame:
    sources = []

    if not official.empty:
        off = official.copy()
        off["source_rank"] = 4
        off["ipo_status"] = "LISTED"
        sources.append(off)

    if not klse.empty:
        k = klse.copy()
        k["source_rank"] = 3
        k["ipo_status"] = "LISTED"
        sources.append(k)

    if not ipo.empty:
        i = ipo.copy()
        i["source_rank"] = 5
        sources.append(i)

    if not existing.empty:
        e = existing.copy()
        e["source_rank"] = 2
        sources.append(e)

    if not sources:
        return pd.DataFrame()

    combined = pd.concat(sources, ignore_index=True, sort=False)
    for col in [
        "stock_code", "short_name", "company_name", "market", "sector", "subsector",
        "ipo_status", "data_source", "company_name_source",
    ]:
        if col not in combined.columns:
            combined[col] = ""

    combined["stock_code"] = combined["stock_code"].map(clean_code)
    combined["short_name"] = combined["short_name"].map(fix_mojibake)
    combined["company_name"] = combined["company_name"].map(fix_mojibake)
    combined["market"] = combined["market"].map(lambda x: normalize_space(x).upper())
    combined["sector"] = combined["sector"].map(lambda x: normalize_space(x).upper())
    combined["subsector"] = combined["subsector"].map(lambda x: normalize_space(x).upper())
    combined["ipo_status"] = combined["ipo_status"].replace("", "LISTED").fillna("LISTED")

    # Select the best non-empty value per stock code, field by field.
    rows = []
    for code, group in combined[combined["stock_code"].ne("")].groupby("stock_code"):
        group = group.sort_values("source_rank", ascending=False)
        record = {"stock_code": code}
        for field in [
            "short_name", "company_name", "market", "sector", "subsector",
            "ipo_status", "data_source", "company_name_source",
        ]:
            value = ""
            for candidate in group[field]:
                candidate = normalize_space(candidate)
                if candidate and candidate.lower() not in {"nan", "none"}:
                    value = candidate
                    break
            record[field] = value
        rows.append(record)

    master = pd.DataFrame(rows)
    if master.empty:
        return master

    master["market"] = master["market"].str.upper()
    master["sector"] = master["sector"].str.upper()
    master["subsector"] = master["subsector"].str.upper()
    master["company_name"] = master["company_name"].map(fix_mojibake)

    # Preserve ordinary company counters only.
    company_mask = master.apply(is_company_security, axis=1)
    # Upcoming IPO may not yet be present in the official daily PDF but is still allowed.
    ipo_mask = master["ipo_status"].eq("UPCOMING_IPO") & master["stock_code"].str.fullmatch(r"\d{4,5}")
    master = master[company_mask | ipo_mask].copy()

    master["security_id"] = master["stock_code"].map(lambda x: f"BURSA_{x}")
    master["yahoo_ticker"] = master["stock_code"].map(lambda x: f"{x}.KL")
    master["listing_status"] = np.where(
        master["ipo_status"].eq("UPCOMING_IPO"), "UPCOMING", "LISTED"
    )
    master["is_active"] = 1
    master["schema_version"] = SCHEMA_VERSION
    master["last_verified_at"] = sync_time

    existing_first_seen = {}
    if not existing.empty and {"stock_code", "first_seen_at"}.issubset(existing.columns):
        existing_first_seen = (
            existing.drop_duplicates("stock_code")
            .set_index("stock_code")["first_seen_at"]
            .to_dict()
        )
    master["first_seen_at"] = master["stock_code"].map(existing_first_seen).fillna(sync_time)

    master["metadata_status"] = master.apply(
        lambda r: "COMPLETE"
        if (
            len(normalize_space(r["company_name"])) >= 3
            and len(normalize_space(r["market"])) >= 3
            and len(normalize_space(r["sector"])) >= 2
        )
        else "INCOMPLETE",
        axis=1,
    )

    return master.sort_values(["market", "sector", "short_name"]).reset_index(drop=True)


GENERIC_ALIAS_TERMS = {
    # Publisher / media collisions
    "STAR", "EDGE", "BERNAMA",
    # Generic English / finance / business words
    "AIR", "POWER", "REVENUE", "TIME", "FOCUS", "PRESS", "CARE", "CAPITAL",
    "MEDIA", "VISION", "TOP", "UNITED", "FRONTIER", "GROUP", "HOLDINGS",
    "GLOBAL", "PUBLIC", "ALLIANCE", "ADVANCE", "SUCCESS", "SOLUTION", "SOLUTIONS",
    "TECH", "TECHNOLOGY", "ENERGY", "RESOURCES", "INDUSTRIES", "INDUSTRY",
    "PROPERTY", "PROPERTIES", "CONSTRUCTION", "SERVICES", "SYSTEM", "SYSTEMS",
    "NETWORK", "NETWORKS", "BANK", "PLANTATION", "PLANTATIONS", "STEEL",
    # Common financial abbreviations
    "DPS", "EPS", "PE", "ROE", "NTA", "IPO", "ETF", "REIT", "NAV", "PAT",
    "SMART", "SOLID", "CLOUD", "TAKAFUL", "KLCC", "MARKET", "TRUST",
    "HEALTH", "WORLD", "FIRST", "MASTER", "COUNTRY", "ASIA", "MALAYSIAN", "PARADIGM",
}


def legal_suffix_stripped(name: str) -> str:
    value = normalize_company(name)
    suffixes = [
        " BERHAD", " BHD", " LIMITED", " LTD", " SENDIRIAN BERHAD", " SDN BHD",
    ]
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if value.endswith(suffix):
                value = value[: -len(suffix)].strip()
                changed = True
    return value



# Canonical Bursa broad sectors used to split KLSE strings such as
# "SEMICONDUCTORS TECHNOLOGY" into sector=TECHNOLOGY, subsector=SEMICONDUCTORS.
BROAD_BURSA_SECTORS = [
    "CONSUMER PRODUCTS & SERVICES",
    "INDUSTRIAL PRODUCTS & SERVICES",
    "TRANSPORTATION & LOGISTICS",
    "TELECOMMUNICATIONS & MEDIA",
    "REAL ESTATE INVESTMENT TRUSTS",
    "FINANCIAL SERVICES",
    "HEALTH CARE",
    "CONSTRUCTION",
    "ENERGY",
    "PLANTATION",
    "PROPERTY",
    "TECHNOLOGY",
    "UTILITIES",
]


def _dedupe_repeated_category(text: object) -> str:
    value = normalize_space(text).upper()
    if not value:
        return ""
    tokens = value.split()
    if len(tokens) % 2 == 0:
        half = len(tokens) // 2
        if tokens[:half] == tokens[half:]:
            return " ".join(tokens[:half])
    # Handles simple "PROPERTY PROPERTY" etc.
    parts = value.split(" ")
    if len(parts) == 2 and parts[0] == parts[1]:
        return parts[0]
    return value


def canonicalize_sector_pair(sector: object, subsector: object) -> Tuple[str, str]:
    sector_value = _dedupe_repeated_category(sector)
    subsector_value = _dedupe_repeated_category(subsector)

    if sector_value and subsector_value == sector_value:
        subsector_value = ""

    for broad in sorted(BROAD_BURSA_SECTORS, key=len, reverse=True):
        suffix = " " + broad

        # Clean a subsector such as "SEMICONDUCTORS TECHNOLOGY" even when
        # sector is already the canonical broad sector "TECHNOLOGY".
        if subsector_value.endswith(suffix):
            sub_prefix = subsector_value[:-len(suffix)].strip()
            subsector_value = sub_prefix if sub_prefix and sub_prefix != broad else ""
        elif subsector_value == broad:
            subsector_value = ""

        if sector_value == broad:
            return broad, subsector_value

        if sector_value.endswith(suffix):
            prefix = sector_value[:-len(suffix)].strip()
            if prefix and prefix != broad and not subsector_value:
                subsector_value = prefix
            return broad, subsector_value

    return sector_value, subsector_value


def canonicalize_sector_fields(master: pd.DataFrame) -> pd.DataFrame:
    if master.empty:
        return master
    result = master.copy()
    if "subsector" not in result.columns:
        result["subsector"] = ""

    cleaned = result.apply(
        lambda r: canonicalize_sector_pair(
            r.get("sector", ""), r.get("subsector", "")
        ),
        axis=1,
    )
    result["sector"] = [pair[0] for pair in cleaned]
    result["subsector"] = [pair[1] for pair in cleaned]
    return result


COMMON_NAME_TRAILING_WORDS = {
    "GROUP", "HOLDINGS", "HOLDING", "CORPORATION", "CORP",
    "INTERNATIONAL", "MARKETING", "TECHNOLOGY", "TECHNOLOGIES",
    "INDUSTRIES", "INDUSTRY", "RESOURCES", "SERVICES", "SERVICE",
    "SYSTEMS", "SYSTEM", "ALUMINIUM", "ALUMINUM",
}


def common_media_name_variants(company_name: str) -> List[str]:
    """Generate conservative media/common-name aliases automatically.

    Examples:
    Alliance Bank Malaysia Berhad -> Alliance Bank
    Sunway Construction Group Berhad -> Sunway Construction
    Eco-Shop Marketing Berhad -> Eco-Shop
    SNS Network Technology Berhad -> SNS Network
    """
    base = legal_suffix_stripped(company_name)
    if not base:
        return []

    variants = set()
    current = normalize_company(base)

    # Remove common Malaysia marker when it is the trailing qualifier.
    current = re.sub(r"\s+\(?MALAYSIA\)?$", "", current).strip()
    current = re.sub(r"\s+\(?M\)?$", "", current).strip()
    if current and current != base:
        variants.add(current)

    # Remove corporate/business descriptors one at a time, preserving distinctive names.
    working = current or base
    while True:
        tokens = working.split()
        if len(tokens) < 2 or tokens[-1] not in COMMON_NAME_TRAILING_WORDS:
            break
        candidate = " ".join(tokens[:-1]).strip()
        if not candidate:
            break
        # One-word aliases are allowed only when distinctive enough.
        one_word = len(candidate.split()) == 1
        if (
            len(candidate) >= 4
            and candidate not in GENERIC_ALIAS_TERMS
            and (not one_word or "-" in candidate)
        ):
            variants.add(candidate)
        working = candidate

    return sorted(variants, key=len, reverse=True)


def build_alias_master(master: pd.DataFrame) -> pd.DataFrame:
    """Build conservative but high-recall aliases for Bursa company entities.

    v4.6.4 additions:
    - preserve short-name punctuation such as F&N and E&O;
    - Corp <-> Corporation and Bhd <-> Berhad variants;
    - REIT abbreviation for Real Estate Investment Trust names;
    - legal-name variants are still ambiguity-scored globally.
    """
    rows = []

    def add_candidate(candidates, alias, alias_type, strength):
        alias = fix_mojibake(alias)
        normalized = normalize_company(alias)
        if normalized and len(normalized) >= 2:
            candidates.append((alias, alias_type, strength))

    for _, security in master.iterrows():
        sid = security["security_id"]
        company_raw = fix_mojibake(security.get("company_name", ""))
        company = normalize_company(company_raw)
        short_raw = fix_mojibake(security.get("short_name", ""))
        code = clean_code(security.get("stock_code", ""))
        is_active = int(pd.to_numeric(security.get("is_active", 1), errors="coerce") or 0) == 1

        candidates = []
        if company:
            add_candidate(candidates, company_raw or company, "OFFICIAL_NAME", 1.00)
            stripped = legal_suffix_stripped(company)
            if stripped and stripped != company:
                add_candidate(candidates, stripped, "LEGAL_SUFFIX_STRIPPED", 0.97)

            corp_bhd = company
            corp_bhd = re.sub(r"\bCORPORATION\b", "CORP", corp_bhd)
            corp_bhd = re.sub(r"\bBERHAD\b", "BHD", corp_bhd)
            if corp_bhd != company:
                add_candidate(candidates, corp_bhd, "LEGAL_ABBREVIATION", 0.95)
                add_candidate(candidates, legal_suffix_stripped(corp_bhd), "LEGAL_ABBREVIATION_STRIPPED", 0.94)

            corp_only = re.sub(r"\bCORPORATION\b", "CORP", stripped)
            if corp_only != stripped:
                add_candidate(candidates, corp_only, "CORP_VARIANT", 0.95)

            # Broad media/short-name aliases are generated only for currently active
            # securities. Historical-only securities retain exact legal-name aliases
            # so old news can match them without stale short names causing collisions.
            if is_active:
                reit_variant = re.sub(r"\bREAL ESTATE INVESTMENT TRUST\b", "REIT", stripped)
                if reit_variant != stripped:
                    add_candidate(candidates, reit_variant, "REIT_VARIANT", 0.96)

                reit_short = re.sub(r"\s+REIT$", "", reit_variant).strip()
                if reit_variant.endswith(" REIT") and len(reit_short.split()) >= 2 and len(reit_short) >= 6:
                    add_candidate(candidates, reit_short, "REIT_SHORT_VARIANT", 0.97)

                for common_name in common_media_name_variants(company_raw or company):
                    add_candidate(candidates, common_name, "COMMON_MEDIA_NAME", 0.95)

                media_base = legal_suffix_stripped(company)
                media_tokens = [t for t in media_base.split() if t]
                if (
                    2 <= len(media_tokens) <= 3
                    and re.fullmatch(r"[A-Z]{2,4}", media_tokens[0])
                    and all(re.fullmatch(r"[A-Z][A-Z0-9&-]*", t) for t in media_tokens[1:])
                ):
                    media_acronym = media_tokens[0] + "".join(t[0] for t in media_tokens[1:])
                    if 3 <= len(media_acronym) <= 5 and media_acronym not in GENERIC_ALIAS_TERMS:
                        add_candidate(candidates, media_acronym, "MEDIA_ACRONYM", 0.92)

        if short_raw and is_active:
            # Historical-only short names are intentionally suppressed; exact legal
            # names/stock codes remain available for conservative matching.
            add_candidate(candidates, short_raw, "SHORT_NAME", 0.98)

        if not is_active:
            for alias_value, alias_type, strength in VERIFIED_HISTORICAL_SAFE_ALIASES.get(code, []):
                add_candidate(candidates, alias_value, alias_type, strength)

        if code:
            add_candidate(candidates, code, "STOCK_CODE", 1.00)
            add_candidate(candidates, f"{code}.KL", "YAHOO_TICKER", 1.00)

        seen = set()
        for alias, alias_type, strength in candidates:
            normalized = normalize_company(alias)
            key = (normalized, alias_type)
            if not normalized or key in seen:
                continue
            seen.add(key)
            rows.append({
                "security_id": sid,
                "company_name": security.get("company_name", ""),
                "short_name": security.get("short_name", ""),
                "stock_code": code,
                "yahoo_ticker": security.get("yahoo_ticker", ""),
                "market": security.get("market", ""),
                "sector": security.get("sector", ""),
                "metadata_status": security.get("metadata_status", ""),
                "listing_status": security.get("listing_status", ""),
                "ipo_status": security.get("ipo_status", ""),
                "is_active": security.get("is_active", 1),
                "alias": alias,
                "alias_normalized": normalized,
                "alias_type": alias_type,
                "alias_strength": strength,
                "is_ambiguous": 0,
                "ambiguity_reason": "",
                "required_context": "",
                "data_source": "AUTO_GENERATED_V4_6_4",
            })

    aliases = pd.DataFrame(rows)
    if aliases.empty:
        return aliases

    counts = aliases.groupby("alias_normalized")["security_id"].nunique()
    for idx, row in aliases.iterrows():
        alias = str(row["alias_normalized"])
        alias_type = str(row["alias_type"])
        reasons = []
        if counts.get(alias, 0) > 1:
            reasons.append("shared_by_multiple_securities")
        if alias in GENERIC_ALIAS_TERMS:
            reasons.append("generic_or_financial_term")
        if len(alias.split()) == 1 and len(alias) <= 3:
            reasons.append("very_short_single_word")
        if alias_type == "STOCK_CODE":
            reasons.append("numeric_code_requires_context")

        ambiguous = bool(reasons)
        aliases.at[idx, "is_ambiguous"] = int(ambiguous)
        aliases.at[idx, "ambiguity_reason"] = ";".join(reasons)
        aliases.at[idx, "required_context"] = (
            "publisher_cleaned_and_company_context" if ambiguous else ""
        )

    return aliases.drop_duplicates(
        ["security_id", "alias_normalized", "alias_type"]
    ).reset_index(drop=True)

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
    """Append a DataFrame while adding any new v4.x columns to an old SQLite table."""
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
    config: SecurityMasterConfig,
    master: pd.DataFrame,
    aliases: pd.DataFrame,
    report: dict,
) -> None:
    if not config.save_database:
        return
    config.database_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(config.db_path) as conn:
        master.to_sql("securities_master", conn, if_exists="replace", index=False)
        aliases.to_sql("security_aliases", conn, if_exists="replace", index=False)
        run_row = pd.DataFrame([{
            "sync_run_id": report["sync_run_id"],
            "schema_version": SCHEMA_VERSION,
            "completed_at": report["completed_at"],
            "official_pdf_date": report["official_pdf_date"],
            "security_count": report["security_count"],
            "name_completeness": report["name_completeness"],
            "sector_completeness": report["sector_completeness"],
            "metadata_complete_count": report["metadata_complete_count"],
            "coverage_status": report["coverage_status"],
            "source_errors_json": json.dumps(report["source_errors"], ensure_ascii=False),
        }])
        _append_sqlite_with_schema_migration(
            conn, "security_master_runs", run_row
        )



def _recent_current_master_available(
    existing: pd.DataFrame,
    config: SecurityMasterConfig,
) -> bool:
    if existing.empty or config.force_live_refresh:
        return False
    if config.reuse_recent_master_hours <= 0:
        return False
    if "schema_version" not in existing.columns or "last_verified_at" not in existing.columns:
        return False

    versions = existing["schema_version"].fillna("").astype(str)
    if not versions.isin({"4.6.4", "4.6.5", "4.6.6"}).all():
        return False

    timestamps = pd.to_datetime(
        existing["last_verified_at"], errors="coerce", utc=True
    ).dropna()
    if timestamps.empty:
        return False

    age_hours = (
        pd.Timestamp.now(tz="UTC") - timestamps.max()
    ).total_seconds() / 3600.0
    return age_hours <= config.reuse_recent_master_hours


def _cached_security_result(
    existing: pd.DataFrame,
    config: SecurityMasterConfig,
    run_id: str,
    started_at: str,
) -> Dict[str, object]:
    """Reuse a recent master while guaranteeing verified historical issuers."""
    master = ensure_verified_historical_rows(existing.copy(), utc_string())
    master = canonicalize_sector_fields(master)
    master["schema_version"] = SCHEMA_VERSION
    master["metadata_status"] = master.apply(
        lambda r: "COMPLETE"
        if (
            len(normalize_space(r.get("company_name", ""))) >= 3
            and len(normalize_space(r.get("market", ""))) >= 3
            and len(normalize_space(r.get("sector", ""))) >= 2
        )
        else "INCOMPLETE",
        axis=1,
    )
    aliases = build_alias_master(master)

    security_count = int(len(master))
    name_complete = float(master["company_name"].fillna("").str.len().ge(3).mean())
    sector_complete = float(master["sector"].fillna("").str.len().ge(2).mean())
    market_complete = float(master["market"].fillna("").str.len().ge(3).mean())
    metadata_complete_count = int(master["metadata_status"].eq("COMPLETE").sum())
    upcoming_ipo_count = int(master["ipo_status"].eq("UPCOMING_IPO").sum())
    historical_security_count = int(pd.to_numeric(master.get("is_active", 1), errors="coerce").fillna(1).eq(0).sum()) if isinstance(master.get("is_active", 1), pd.Series) else 0

    previous_report = {}
    if config.report_path.exists():
        try:
            previous_report = json.loads(
                config.report_path.read_text(encoding="utf-8")
            )
        except Exception:
            previous_report = {}

    if (
        security_count >= config.minimum_expected_companies
        and name_complete >= config.minimum_name_completeness
        and sector_complete >= config.minimum_sector_completeness
    ):
        coverage_status = "HIGH_COVERAGE"
    elif security_count >= config.minimum_expected_companies:
        coverage_status = "UNIVERSE_OK_METADATA_GAPS"
    else:
        coverage_status = "INCOMPLETE"

    report = {
        "schema_version": SCHEMA_VERSION,
        "sync_run_id": run_id,
        "started_at": started_at,
        "completed_at": utc_string(),
        "official_pdf_url": previous_report.get("official_pdf_url", ""),
        "official_pdf_date": previous_report.get("official_pdf_date", ""),
        "official_pdf_rows": previous_report.get("official_pdf_rows", 0),
        "klse_rows": previous_report.get("klse_rows", 0),
        "stockanalysis_rows": previous_report.get("stockanalysis_rows", 0),
        "ipo_rows": previous_report.get("ipo_rows", 0),
        "security_count": security_count,
        "name_completeness": round(name_complete, 4),
        "sector_completeness": round(sector_complete, 4),
        "market_completeness": round(market_complete, 4),
        "metadata_complete_count": metadata_complete_count,
        "metadata_incomplete_count": int(security_count - metadata_complete_count),
        "upcoming_ipo_count": upcoming_ipo_count,
        "historical_security_count": historical_security_count,
        "alias_count": int(len(aliases)),
        "coverage_status": coverage_status,
        "source_errors": {
            "CACHE": (
                f"Reused recent v{SCHEMA_VERSION} master to avoid repeating "
                "network/profile enrichment after an interrupted run."
            )
        },
    }

    atomic_csv(master, config.master_path)
    atomic_csv(master, config.root() / "bursa_security_master.csv")
    atomic_csv(master, config.latest_dir / "bursa_security_master.csv")

    atomic_csv(aliases, config.alias_path)
    atomic_csv(aliases, config.root() / "company_alias_master.csv")
    atomic_csv(aliases, config.latest_dir / "company_alias_master.csv")

    gaps = master[master["metadata_status"].ne("COMPLETE")].copy()
    atomic_csv(gaps, config.root() / "security_master_gaps.csv")
    atomic_csv(gaps, config.latest_dir / "security_master_gaps.csv")

    config.report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_database(config, master, aliases, report)

    print("=" * 78)
    print("03A Bursa Security Master v4.6.6 completed from recent cache")
    print("=" * 78)
    print(f"Securities: {security_count}")
    print(f"Company-name completeness: {name_complete:.1%}")
    print(f"Sector completeness: {sector_complete:.1%}")
    print(f"Market completeness: {market_complete:.1%}")
    print(f"Metadata COMPLETE: {metadata_complete_count}/{security_count}")
    print(f"Upcoming IPO: {upcoming_ipo_count}")
    print(f"Coverage: {coverage_status}")
    print("Recent master reused; 250 profile requests were NOT repeated.")
    print("=" * 78)

    return {"master": master, "aliases": aliases, "report": report}


def sync_bursa_security_master(
    config: Optional[SecurityMasterConfig] = None,
) -> Dict[str, object]:
    config = config or SecurityMasterConfig()
    for directory in (
        config.master_dir, config.latest_dir, config.archive_dir, config.database_dir
    ):
        directory.mkdir(parents=True, exist_ok=True)

    started_at = utc_string()
    run_id = f"SECRUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    existing = read_table(config.master_path)

    if _recent_current_master_available(existing, config):
        return _cached_security_result(existing, config, run_id, started_at)

    official = pd.DataFrame()
    historical_official = pd.DataFrame()
    klse = pd.DataFrame()
    ipo = pd.DataFrame()
    stockanalysis = pd.DataFrame()
    source_errors: Dict[str, str] = {}
    official_pdf_url = ""
    official_pdf_date = ""
    historical_reference_url = ""
    historical_reference_info = ""

    if config.refresh_live:
        # Current Bursa snapshot for the active universe.
        pdf_bytes, official_pdf_url, pdf_info = find_latest_bursa_pdf(config)
        if pdf_bytes:
            official_pdf_date = pdf_info
            official = parse_bursa_pdf(pdf_bytes)
            if official.empty:
                source_errors["BURSA_OFFICIAL_PDF"] = "Current PDF found but table extraction returned no rows."
        else:
            source_errors["BURSA_OFFICIAL_PDF"] = pdf_info

        # Stable historical Bursa snapshot is fetched independently, not only as
        # a fallback. This preserves securities that were listed during the news
        # history but have since been delisted (for example AHEALTH / NPS).
        hist_bytes, historical_reference_url, historical_reference_info = fetch_official_reference_pdf(config)
        if hist_bytes:
            historical_official = parse_bursa_pdf(hist_bytes)
            if historical_official.empty:
                source_errors["BURSA_HISTORICAL_REFERENCE"] = "Historical reference PDF parsed no rows."
        else:
            source_errors["BURSA_HISTORICAL_REFERENCE"] = historical_reference_info

        if not historical_official.empty:
            historical_official = historical_official.copy()
            historical_official["data_source"] = "BURSA_HISTORICAL_REFERENCE_PDF"
            official = pd.concat([official, historical_official], ignore_index=True, sort=False) if not official.empty else historical_official.copy()

        klse_html, error = http_get_text(KLSE_UNIVERSE_URL, config.request_timeout_seconds)
        if error:
            source_errors["KLSE_UNIVERSE"] = error
        else:
            klse = parse_klse_universe(klse_html)

        stockanalysis, stockanalysis_errors = fetch_stockanalysis_names(config)
        source_errors.update(stockanalysis_errors)

        ipo_html, error = http_get_text(KLSE_IPO_URL, config.request_timeout_seconds)
        if error:
            source_errors["KLSE_IPO"] = error
        else:
            ipo = parse_klse_ipo(ipo_html)

    if official.empty and klse.empty and existing.empty:
        raise RuntimeError(
            "Unable to build the Bursa security master from live sources and no persistent "
            "master exists. Check internet access and rerun."
        )

    # Add narrowly verified historical securities before source merging. This
    # guarantees that delisted issuers already present in the news corpus remain
    # resolvable even when a current/live source no longer returns them.
    verified_historical = pd.DataFrame(VERIFIED_HISTORICAL_SECURITIES)
    if not verified_historical.empty:
        official = (
            pd.concat([official, verified_historical], ignore_index=True, sort=False)
            if not official.empty else verified_historical.copy()
        )

    sync_time = utc_string()
    master = merge_sources(official, klse, ipo, existing, sync_time)

    # Preserve historical/delisted securities for historical-news matching instead
    # of deleting them from the reference master. Current counters remain active;
    # historical-only counters are retained with an explicit inactive status.
    if not klse.empty:
        current_codes = set(klse["stock_code"].map(clean_code))
        if not ipo.empty:
            current_codes.update(ipo["stock_code"].map(clean_code))
        master["is_active"] = master["stock_code"].isin(current_codes).astype(int)
        master["listing_status"] = np.where(
            master["ipo_status"].eq("UPCOMING_IPO"),
            "UPCOMING",
            np.where(master["is_active"].eq(1), "LISTED", "HISTORICAL"),
        )
    else:
        # If the live universe is unavailable, keep existing status rather than
        # silently deleting historical references.
        if "is_active" not in master.columns:
            master["is_active"] = 1

    # Final integrity guard: even if a live/current source, historical PDF, or
    # cached master omitted the verified delisted issuers, insert them here.
    master = ensure_verified_historical_rows(master, sync_time)

    # High-recall bulk name enrichment before any per-stock requests.
    master = apply_stockanalysis_names(master, stockanalysis)

    # Individual profiles are now a small last-resort fallback only.
    if not master.empty and config.refresh_live:
        missing_before_profile = int(
            master["company_name"].fillna("").str.len().lt(3).sum()
        )
        if missing_before_profile:
            print(
                f"Remaining missing company names after bulk enrichment: "
                f"{missing_before_profile}"
            )
        master = enrich_missing_names(master, config)
        # Recompute metadata after enrichment.
        master["company_name"] = master["company_name"].map(fix_mojibake)
        master["metadata_status"] = master.apply(
            lambda r: "COMPLETE"
            if (
                len(normalize_space(r["company_name"])) >= 3
                and len(normalize_space(r["market"])) >= 3
                and len(normalize_space(r["sector"])) >= 2
            )
            else "INCOMPLETE",
            axis=1,
        )

    if master.empty:
        raise RuntimeError("Security master is empty after filtering company securities.")

    # v4.6 canonical taxonomy: keep sector broad and subsector specific.
    master = canonicalize_sector_fields(master)
    master["metadata_status"] = master.apply(
        lambda r: "COMPLETE"
        if (
            len(normalize_space(r.get("company_name", ""))) >= 3
            and len(normalize_space(r.get("market", ""))) >= 3
            and len(normalize_space(r.get("sector", ""))) >= 2
        )
        else "INCOMPLETE",
        axis=1,
    )

    aliases = build_alias_master(master)

    security_count = len(master)
    name_complete = float(master["company_name"].fillna("").str.len().ge(3).mean())
    sector_complete = float(master["sector"].fillna("").str.len().ge(2).mean())
    market_complete = float(master["market"].fillna("").str.len().ge(3).mean())
    metadata_complete_count = int(master["metadata_status"].eq("COMPLETE").sum())
    upcoming_ipo_count = int(master["ipo_status"].eq("UPCOMING_IPO").sum())
    historical_security_count = int(pd.to_numeric(master.get("is_active", 1), errors="coerce").fillna(1).eq(0).sum()) if isinstance(master.get("is_active", 1), pd.Series) else 0

    if (
        security_count >= config.minimum_expected_companies
        and name_complete >= config.minimum_name_completeness
        and sector_complete >= config.minimum_sector_completeness
    ):
        coverage_status = "HIGH_COVERAGE"
    elif security_count >= config.minimum_expected_companies:
        coverage_status = "UNIVERSE_OK_METADATA_GAPS"
    else:
        coverage_status = "INCOMPLETE"

    report = {
        "schema_version": SCHEMA_VERSION,
        "sync_run_id": run_id,
        "started_at": started_at,
        "completed_at": utc_string(),
        "official_pdf_url": official_pdf_url,
        "official_pdf_date": official_pdf_date,
        "official_pdf_rows": int(len(official)),
        "klse_rows": int(len(klse)),
        "stockanalysis_rows": int(len(stockanalysis)),
        "ipo_rows": int(len(ipo)),
        "security_count": int(security_count),
        "name_completeness": round(name_complete, 4),
        "sector_completeness": round(sector_complete, 4),
        "market_completeness": round(market_complete, 4),
        "metadata_complete_count": metadata_complete_count,
        "metadata_incomplete_count": int(security_count - metadata_complete_count),
        "upcoming_ipo_count": upcoming_ipo_count,
        "historical_security_count": historical_security_count,
        "alias_count": int(len(aliases)),
        "coverage_status": coverage_status,
        "source_errors": source_errors,
    }

    atomic_csv(master, config.master_path)
    atomic_csv(master, config.root() / "bursa_security_master.csv")
    atomic_csv(master, config.latest_dir / "bursa_security_master.csv")
    atomic_csv(master, config.archive_dir / f"{run_id}_bursa_security_master.csv")

    atomic_csv(aliases, config.alias_path)
    atomic_csv(aliases, config.root() / "company_alias_master.csv")
    atomic_csv(aliases, config.latest_dir / "company_alias_master.csv")
    atomic_csv(aliases, config.archive_dir / f"{run_id}_company_alias_master.csv")

    gaps = master[master["metadata_status"].ne("COMPLETE")].copy()
    if not gaps.empty:
        gaps["missing_fields"] = gaps.apply(
            lambda r: ";".join(
                field for field, ok in [
                    ("company_name", len(normalize_space(r.get("company_name", ""))) >= 3),
                    ("market", len(normalize_space(r.get("market", ""))) >= 3),
                    ("sector", len(normalize_space(r.get("sector", ""))) >= 2),
                ] if not ok
            ),
            axis=1,
        )
    atomic_csv(gaps, config.root() / "security_master_gaps.csv")
    atomic_csv(gaps, config.latest_dir / "security_master_gaps.csv")

    config.report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_database(config, master, aliases, report)

    print("=" * 78)
    print("03A Bursa Security Master v4.6.6 completed")
    print("=" * 78)
    print(f"Securities: {security_count}")
    print(f"Company-name completeness: {name_complete:.1%}")
    print(f"Sector completeness: {sector_complete:.1%}")
    print(f"Market completeness: {market_complete:.1%}")
    print(f"Metadata COMPLETE: {metadata_complete_count}/{security_count}")
    print(f"Upcoming IPO: {upcoming_ipo_count}")
    print(f"Coverage: {coverage_status}")
    if official_pdf_date:
        print(f"Official Bursa PDF date: {official_pdf_date}")
    if source_errors:
        print("Source warnings:")
        for key, value in source_errors.items():
            print(f"- {key}: {value}")
    print("=" * 78)

    return {"master": master, "aliases": aliases, "report": report}


if __name__ == "__main__":
    sync_bursa_security_master(SecurityMasterConfig())
