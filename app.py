# ============================================================
# QFA PRIME EQUITY STRATEGY LAB v5
# Institutional Streamlit + Colab-Compatible Equity Analytics Platform
#
# Custom 20-name equity universe requested by MK FinTECH LabGEN
# Yahoo Finance only. No synthetic fallback data.
#
# Core modules:
# - Custom equity universe registry with original user symbols + Yahoo tickers
# - Benchmark analytics: S&P 500, Nasdaq-100, QQQ, XLK, SOXX, IBB, XLV
# - Daily adjusted-close data engine with robust Yahoo retry logic
# - Strict aligned daily return matrix preparation
# - Portfolio strategies:
#   Equal Weight, User Custom Weights, Inverse Volatility,
#   Max Sharpe, Min Volatility, Composite Alpha Tilt
# - PyPortfolioOpt optimization with Ledoit-Wolf covariance when available
# - Advanced performance metrics and benchmark-relative analytics
# - Rolling beta, Kalman beta, rolling tracking error, rolling Sharpe
# - Historical VaR/CVaR 95% and 99%, Cornish-Fisher VaR/CVaR
# - Asset and sector risk contribution
# - Tail / VaR contribution diagnostics
# - Signal engine: momentum, mean reversion, volatility quality, composite alpha
# - Signal validation and Information Coefficient decay
# - Scenario stress testing
# - GARCH volatility lab optional module
# - QuantStats optional export
# - Full institutional HTML report export + CSV outputs + ZIP package
#
# Run locally:
#   streamlit run QFA_Prime_Equity_Strategy_Lab_v5.py
#
# Run in Colab:
#   !pip install streamlit yfinance plotly PyPortfolioOpt quantstats arch scipy scikit-learn pandas numpy matplotlib tabulate curl_cffi pyngrok -q
#   !streamlit run QFA_Prime_Equity_Strategy_Lab_v5.py --server.port 8501
# ============================================================

from __future__ import annotations

import os
import io
import sys
import math
import html
import time
import shutil
import zipfile
import warnings
import datetime as dt
import subprocess
import importlib.util
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings("ignore")

# ============================================================
# PACKAGE PREFLIGHT
# ============================================================

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "streamlit": "streamlit",
    "yfinance": "yfinance",
    "plotly": "plotly",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "tabulate": "tabulate",
    "curl_cffi": "curl_cffi",
}
OPTIONAL_PACKAGES = {
    "pypfopt": "PyPortfolioOpt",
    "quantstats": "quantstats",
    "arch": "arch",
}


def _pkg_available(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def ensure_required_packages(auto_install: bool = True, include_optional: bool = False) -> List[str]:
    pkg_map = dict(REQUIRED_PACKAGES)
    if include_optional:
        pkg_map.update(OPTIONAL_PACKAGES)
    missing = [pip for imp, pip in pkg_map.items() if not _pkg_available(imp)]
    if missing and auto_install:
        print("[QFA PREFLIGHT] Missing packages:", ", ".join(missing))
        print("[QFA PREFLIGHT] Installing missing packages...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", *missing])
        except Exception as exc:
            print(f"[QFA PREFLIGHT WARNING] Auto-install failed: {exc}")
    still_missing = [pip for imp, pip in pkg_map.items() if not _pkg_available(imp)]
    if still_missing:
        print("[QFA PREFLIGHT WARNING] Still missing:", ", ".join(still_missing))
    else:
        print("[QFA PREFLIGHT] Package check passed.")
    return still_missing


# In deployment, prefer requirements.txt. In Colab, this helps first-run setup.
MISSING_PACKAGES = ensure_required_packages(auto_install=True, include_optional=False)

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy import stats as st_stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

try:
    from pypfopt import EfficientFrontier, expected_returns, risk_models
    PYPFOPT_AVAILABLE = True
except Exception:
    PYPFOPT_AVAILABLE = False

try:
    import quantstats as qs
    QS_AVAILABLE = True
except Exception:
    QS_AVAILABLE = False

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except Exception:
    ARCH_AVAILABLE = False

# ============================================================
# APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="QFA Prime Equity Strategy Lab v5",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

VERSION = "QFA Prime Equity Strategy Lab v5.0 — Institutional Equity Universe"
TRADING_DAYS = 252
DEFAULT_RF = 0.045
DEFAULT_START = dt.date(2019, 1, 1)
DEFAULT_END = dt.date.today()
MIN_OBSERVATIONS = 100
DEFAULT_MIN_VALID_RATIO = 0.70
DEFAULT_FFILL_LIMIT = 3
OUTPUT_DIR = "qfa_equity_strategy_lab_v5_output"
BRAND_SIGNATURE = "By MK FinTECH LabGEN@2026 Istanbul"

BENCHMARK_REGISTRY: Dict[str, Dict[str, str]] = {
    "^GSPC": {"name": "S&P 500 Daily Index", "asset_class": "Broad US Equity"},
    "^NDX": {"name": "Nasdaq-100 Index", "asset_class": "Growth / Technology"},
    "QQQ": {"name": "Invesco QQQ Trust", "asset_class": "Nasdaq-100 ETF Proxy"},
    "XLK": {"name": "Technology Select Sector SPDR", "asset_class": "US Technology Sector"},
    "SOXX": {"name": "iShares Semiconductor ETF", "asset_class": "Semiconductor ETF"},
    "IBB": {"name": "iShares Biotechnology ETF", "asset_class": "Biotechnology ETF"},
    "XLV": {"name": "Health Care Select Sector SPDR", "asset_class": "US Healthcare Sector"},
}
DEFAULT_BENCHMARK = "^GSPC"

# ============================================================
# CUSTOM EQUITY UNIVERSE REGISTRY
# ============================================================

EQUITY_UNIVERSE: Dict[str, Dict[str, str]] = {
    "ADI":  {"company": "Analog Devices Inc.", "user_symbol": "ADI.US", "sector": "Semiconductors", "theme": "Analog / Mixed Signal", "country": "United States"},
    "AMAT": {"company": "Applied Materials Inc.", "user_symbol": "AMAT.US", "sector": "Semiconductor Equipment", "theme": "Wafer Fabrication Equipment", "country": "United States"},
    "AMZN": {"company": "Amazon.com Inc.", "user_symbol": "AMZN.US", "sector": "Mega-cap Technology", "theme": "Cloud / E-Commerce", "country": "United States"},
    "AVGO": {"company": "Broadcom Inc.", "user_symbol": "AVGO", "sector": "Semiconductors", "theme": "Connectivity / AI Infrastructure", "country": "United States"},
    "BABA": {"company": "Alibaba Group Holding Ltd", "user_symbol": "BABA.US", "sector": "China ADR / E-Commerce", "theme": "China Internet / Cloud", "country": "China ADR"},
    "BMY":  {"company": "Bristol-Myers Squibb Company", "user_symbol": "BMY.US", "sector": "Healthcare / Pharma", "theme": "Large-cap Pharma", "country": "United States"},
    "GOOGL":{"company": "Alphabet Inc.", "user_symbol": "GOOGL", "sector": "Mega-cap Technology", "theme": "Search / AI / Cloud", "country": "United States"},
    "IXC":  {"company": "iShares Global Energy ETF", "user_symbol": "IXC.US", "sector": "Energy ETF", "theme": "Global Energy Exposure", "country": "Global ETF"},
    "JPM":  {"company": "JPMorgan Chase & Co.", "user_symbol": "JPM.US", "sector": "Financials", "theme": "Money Center Bank", "country": "United States"},
    "LLY":  {"company": "Eli Lilly and Company", "user_symbol": "LLY.US", "sector": "Healthcare / Pharma", "theme": "Obesity / Diabetes / Pharma Growth", "country": "United States"},
    "LRCX": {"company": "Lam Research Corp.", "user_symbol": "LRCX.US", "sector": "Semiconductor Equipment", "theme": "Etch / Deposition Equipment", "country": "United States"},
    "META": {"company": "Meta Platforms Inc.", "user_symbol": "META", "sector": "Mega-cap Technology", "theme": "Social / AI / Advertising", "country": "United States"},
    "MSFT": {"company": "Microsoft Corporation", "user_symbol": "MSFT", "sector": "Mega-cap Technology", "theme": "Cloud / AI / Enterprise Software", "country": "United States"},
    "MU":   {"company": "Micron Technology Inc.", "user_symbol": "MU.US", "sector": "Semiconductors", "theme": "Memory / HBM", "country": "United States"},
    "NVDA": {"company": "NVIDIA Corporation", "user_symbol": "NVDA", "sector": "Semiconductors", "theme": "AI Accelerators / GPUs", "country": "United States"},
    "NXPI": {"company": "NXP Semiconductors", "user_symbol": "NXPI.US", "sector": "Semiconductors", "theme": "Automotive / Industrial Chips", "country": "Netherlands / US-listed"},
    "ON":   {"company": "ON Semiconductor Corporation", "user_symbol": "ON.US", "sector": "Semiconductors", "theme": "Power / Automotive Chips", "country": "United States"},
    "ORCL": {"company": "Oracle Corp.", "user_symbol": "ORCL.US", "sector": "Enterprise Software", "theme": "Database / Cloud Infrastructure", "country": "United States"},
    "REGN": {"company": "Regeneron Pharmaceuticals Inc.", "user_symbol": "REGN.US", "sector": "Healthcare / Biotech", "theme": "Biotechnology / Specialty Pharma", "country": "United States"},
    "ZS":   {"company": "Zscaler Inc.", "user_symbol": "ZS.US", "sector": "Cybersecurity", "theme": "Zero Trust Security", "country": "United States"},
}

DEFAULT_TICKERS = list(EQUITY_UNIVERSE.keys())

# ============================================================
# MUTED INSTITUTIONAL COLOR SYSTEM
# ============================================================

QFA_COLORS = {
    "navy": "#0f172a",
    "slate": "#334155",
    "steel": "#475569",
    "muted_blue": "#1e3a8a",
    "muted_gold": "#b08900",
    "charcoal": "#111827",
    "gray": "#6b7280",
    "light_gray": "#e5e7eb",
    "risk_red": "#991b1b",
    "amber": "#92400e",
    "green": "#166534",
    "purple": "#4c1d95",
}

QFA_SEQUENCE = [
    QFA_COLORS["navy"], QFA_COLORS["steel"], QFA_COLORS["muted_gold"],
    QFA_COLORS["charcoal"], QFA_COLORS["gray"], QFA_COLORS["muted_blue"],
    QFA_COLORS["green"], QFA_COLORS["amber"], QFA_COLORS["purple"], QFA_COLORS["risk_red"],
]

STRATEGY_COLORS = {
    "Equal Weight": QFA_COLORS["navy"],
    "Inverse Volatility": QFA_COLORS["steel"],
    "User Custom Weights": QFA_COLORS["muted_gold"],
    "Max Sharpe": QFA_COLORS["charcoal"],
    "Min Volatility": QFA_COLORS["gray"],
    "Composite Alpha Tilt": QFA_COLORS["green"],
}


def color_for_name(name: str, idx: int = 0) -> str:
    return STRATEGY_COLORS.get(name, QFA_SEQUENCE[idx % len(QFA_SEQUENCE)])

# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>
        html, body, [class*="css"] {
            font-family: "DejaVu Sans", "Inter", "Segoe UI", sans-serif !important;
        }
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 3rem;
            max-width: 100% !important;
        }
        .qfa-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0f172a, #1e293b);
            color: white;
            padding: 28px 34px;
            border-radius: 24px;
            border-bottom: 5px solid #c9a227;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.22);
            margin-bottom: 18px;
        }
        .qfa-hero::after {
            content: "";
            position: absolute;
            right: -90px;
            top: -90px;
            width: 240px;
            height: 240px;
            background: rgba(201, 162, 39, 0.10);
            border-radius: 50%;
            pointer-events: none;
        }
        .qfa-hero-eyebrow {
            color: #c9a227;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: .16em;
            font-weight: 900;
            margin-bottom: 8px;
        }
        .qfa-hero h1 {
            margin: 0;
            font-size: 34px;
            font-weight: 900;
            letter-spacing: .2px;
        }
        .qfa-hero-subtitle {
            color: #cbd5e1;
            font-size: 15px;
            margin: 7px 0 0;
            font-weight: 600;
        }
        .qfa-signature {
            color: #9CA3AF !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            margin-top: 8px !important;
            letter-spacing: .02em !important;
            display: block !important;
        }
        .qfa-version-chip {
            display: inline-block;
            margin-top: 12px;
            padding: 5px 10px;
            border-radius: 999px;
            border: 1px solid rgba(203, 213, 225, .35);
            color: #cbd5e1;
            background: rgba(255,255,255,.05);
            font-size: 11px;
            font-weight: 800;
        }
        .qfa-exec-note {
            background: #f8fafc;
            border-left: 5px solid #334155;
            padding: 14px 16px;
            border-radius: 10px;
            color: #334155;
            line-height: 1.55;
            margin: 12px 0 18px;
        }
        .qfa-note {
            background: #fff7ed;
            border-left: 5px solid #f59e0b;
            padding: 14px 16px;
            border-radius: 10px;
            color: #78350f;
            line-height: 1.55;
            margin: 12px 0 18px;
        }
        .kpi-card {
            background: white;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 16px 17px;
            min-height: 112px;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
        }
        .kpi-label {
            font-size: 11px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: .08em;
            font-weight: 800;
        }
        .kpi-value {
            font-size: 25px;
            font-weight: 900;
            color: #0f172a;
            margin-top: 8px;
        }
        .kpi-sub {
            color: #64748b;
            font-size: 12px;
            margin-top: 6px;
        }
        .kpi-good { border-left: 6px solid #166534; }
        .kpi-warn { border-left: 6px solid #92400e; }
        .kpi-bad  { border-left: 6px solid #991b1b; }
        .kpi-neutral { border-left: 6px solid #334155; }
        .small-muted { color: #64748b; font-size: 12px; }
        .qfa-section-title {
            font-size: 18px;
            font-weight: 900;
            color: #0f172a;
            margin: 12px 0 6px;
            letter-spacing: .01em;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
        .stTabs [data-baseweb="tab"] {
            background: #ffffff;
            border-radius: 12px;
            border: 1px solid #e5e7eb;
            padding: 10px 16px;
            font-weight: 800;
        }
        .qfa-progress-panel {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 14px 16px;
            margin: 10px 0 18px;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# UI HELPERS
# ============================================================


def safe_chart(fig: go.Figure, height: Optional[int] = None):
    if height:
        fig.update_layout(height=height)
    fig.update_layout(template="plotly_white", font=dict(family="DejaVu Sans, Arial, sans-serif", size=12))
    st.plotly_chart(fig, use_container_width=True, config={"responsive": True, "displaylogo": False})


def safe_df(df: pd.DataFrame, hide_index: bool = True):
    st.dataframe(df, use_container_width=True, hide_index=hide_index)


def fmt_pct(x: float) -> str:
    return "N/A" if pd.isna(x) else f"{x:.2%}"


def fmt_num(x: float) -> str:
    return "N/A" if pd.isna(x) else f"{x:.2f}"


def fmt_currency(x: float) -> str:
    return "N/A" if pd.isna(x) else f"${x:,.2f}"


def tone_for_return(x: float) -> str:
    if pd.isna(x): return "neutral"
    if x > 0.10: return "good"
    if x > 0.00: return "warn"
    return "bad"


def tone_for_drawdown(x: float) -> str:
    if pd.isna(x): return "neutral"
    if x > -0.15: return "good"
    if x > -0.35: return "warn"
    return "bad"


def tone_for_sharpe(x: float) -> str:
    if pd.isna(x): return "neutral"
    if x > 1.0: return "good"
    if x > 0.3: return "warn"
    return "bad"


def kpi_card(label: str, value: str, sub: str = "", tone: str = "neutral"):
    st.markdown(
        f"""
        <div class="kpi-card kpi-{tone}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


class QFAProgressTracker:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.current = 0
        self.status_box = None
        self.progress_bar = None
        self.caption_box = None
        if self.enabled:
            st.markdown(
                """
                <div class="qfa-progress-panel">
                    <b>Execution Progress</b><br>
                    <span style="color:#64748b;font-size:12px;">QFA is running data preparation, benchmark alignment, strategies, alpha engine, risk analytics and report rendering.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            self.status_box = st.empty()
            self.progress_bar = st.progress(0)
            self.caption_box = st.empty()

    def update(self, pct: int, stage: str, detail: str = ""):
        pct = int(max(0, min(100, pct)))
        self.current = max(self.current, pct)
        if not self.enabled:
            return
        self.status_box.markdown(f"<b>{self.current}% — {html.escape(stage)}</b>", unsafe_allow_html=True)
        self.progress_bar.progress(self.current)
        if detail:
            self.caption_box.caption(detail)

    def complete(self, detail: str = "All analytics are ready."):
        self.update(100, "Completed", detail)

# ============================================================
# DATA ENGINE
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def _download_yahoo_batch(tickers: Tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return yf.download(
        tickers=list(tickers),
        start=start,
        end=end,
        auto_adjust=False,
        group_by="column",
        progress=False,
        threads=False,
        ignore_tz=True,
        repair=True,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _download_yahoo_single(ticker: str, start: str, end: str) -> pd.Series:
    raw = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,
        ignore_tz=True,
        repair=True,
    )
    if raw is None or raw.empty:
        raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=False, repair=True)
    if raw is None or raw.empty:
        raise ValueError(f"{ticker}: Yahoo returned no data.")
    if "Adj Close" in raw.columns:
        s = raw["Adj Close"].copy()
    elif "Close" in raw.columns:
        s = raw["Close"].copy()
    else:
        raise ValueError(f"{ticker}: Yahoo output has no Adj Close or Close.")
    s.name = ticker
    return pd.to_numeric(s, errors="coerce")


def _extract_adjclose_from_batch(raw: pd.DataFrame, tickers: Tuple[str, ...]) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if "Adj Close" in level0:
            px = raw["Adj Close"].copy()
        elif "Close" in level0:
            px = raw["Close"].copy()
        else:
            return pd.DataFrame()
    else:
        if "Adj Close" in raw.columns:
            px = raw[["Adj Close"]].copy()
            px.columns = list(tickers)[:1]
        elif "Close" in raw.columns:
            px = raw[["Close"]].copy()
            px.columns = list(tickers)[:1]
        else:
            return pd.DataFrame()
    return px


def download_yahoo_prices(tickers: Tuple[str, ...], start: str, end: str) -> Tuple[pd.DataFrame, List[str]]:
    problems: List[str] = []
    frames: List[pd.Series] = []
    try:
        batch_raw = _download_yahoo_batch(tickers, start, end)
        batch_px = _extract_adjclose_from_batch(batch_raw, tickers)
    except Exception as exc:
        batch_px = pd.DataFrame()
        problems.append(f"Batch download failed: {exc}")

    if batch_px is not None and not batch_px.empty:
        batch_px.index = pd.to_datetime(batch_px.index).tz_localize(None) if getattr(batch_px.index, "tz", None) is not None else pd.to_datetime(batch_px.index)
        batch_px = batch_px.sort_index()
        for t in tickers:
            if t in batch_px.columns and batch_px[t].notna().sum() >= MIN_OBSERVATIONS:
                frames.append(batch_px[t].rename(t))
            elif t in batch_px.columns:
                problems.append(f"{t}: insufficient observations in batch result")

    done = {s.name for s in frames}
    for t in tickers:
        if t in done:
            continue
        try:
            time.sleep(0.25)
            s = _download_yahoo_single(t, start, end)
            if s.notna().sum() >= MIN_OBSERVATIONS:
                frames.append(s)
            else:
                problems.append(f"{t}: insufficient observations after retry")
        except Exception as exc:
            problems.append(f"{t}: {exc}")

    if not frames:
        raise ValueError("Yahoo Finance returned no usable data. Details: " + " | ".join(problems[:12]))

    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    px.index = pd.to_datetime(px.index)
    try:
        px.index = px.index.tz_localize(None)
    except Exception:
        pass
    px = px[~px.index.duplicated(keep="last")]
    px = px.sort_index().replace([np.inf, -np.inf], np.nan)
    for col in px.columns:
        px[col] = pd.to_numeric(px[col], errors="coerce")
    ordered = [t for t in tickers if t in px.columns]
    px = px[ordered] if ordered else px
    px = px.dropna(axis=1, how="all")
    if px.shape[1] == 0:
        raise ValueError("No usable Yahoo price series after robust retry engine.")
    return px, problems


def prepare_price_matrix(prices: pd.DataFrame, min_valid_ratio: float, ffill_limit: int, allow_single: bool = False) -> pd.DataFrame:
    px = prices.copy()
    px.index = pd.to_datetime(px.index)
    try:
        px.index = px.index.tz_localize(None)
    except Exception:
        pass
    px = px[~px.index.duplicated(keep="last")].sort_index().replace([np.inf, -np.inf], np.nan)
    valid_ratio = px.notna().mean()
    keep = valid_ratio[valid_ratio >= min_valid_ratio].index.tolist()
    px = px[keep]
    if px.shape[1] == 0:
        raise ValueError("No instruments passed minimum valid-data ratio.")
    px = px.ffill(limit=ffill_limit)
    px = px.dropna(axis=0, how="any")
    if px.shape[0] < MIN_OBSERVATIONS:
        raise ValueError(f"Aligned price matrix has fewer than {MIN_OBSERVATIONS} observations.")
    if (not allow_single) and px.shape[1] < 2:
        raise ValueError("At least two aligned instruments are required.")
    return px


def prepare_returns(prices: pd.DataFrame) -> pd.DataFrame:
    r = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if r.shape[0] < MIN_OBSERVATIONS:
        raise ValueError(f"Aligned return matrix has fewer than {MIN_OBSERVATIONS} observations.")
    return r


def align_two(a: pd.Series, b: pd.Series, name_a: str = "A", name_b: str = "B") -> Tuple[pd.Series, pd.Series]:
    df = pd.concat([a.rename(name_a), b.rename(name_b)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < max(30, min(MIN_OBSERVATIONS, 80)):
        raise ValueError(f"{name_a} and {name_b} cannot be aligned with enough observations.")
    return df[name_a], df[name_b]


def data_quality_report(raw: pd.DataFrame, aligned: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in raw.columns:
        meta = EQUITY_UNIVERSE.get(col, {})
        rows.append({
            "Yahoo Ticker": col,
            "User Symbol": meta.get("user_symbol", col),
            "Company": meta.get("company", col),
            "Sector": meta.get("sector", "N/A"),
            "Theme": meta.get("theme", "N/A"),
            "Raw Observations": int(raw[col].notna().sum()),
            "Raw Missing %": float(raw[col].isna().mean()),
            "Aligned Price Obs": int(aligned[col].notna().sum()) if col in aligned.columns else 0,
            "Aligned Return Obs": int(returns[col].notna().sum()) if col in returns.columns else 0,
            "First Date": aligned.index.min().strftime("%Y-%m-%d") if col in aligned.columns and not aligned.empty else "",
            "Last Date": aligned.index.max().strftime("%Y-%m-%d") if col in aligned.columns and not aligned.empty else "",
        })
    return pd.DataFrame(rows)


def universe_table(tickers: List[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        m = EQUITY_UNIVERSE.get(t, {})
        rows.append({
            "Yahoo Ticker": t,
            "User Symbol": m.get("user_symbol", t),
            "Company": m.get("company", t),
            "Sector": m.get("sector", "N/A"),
            "Theme": m.get("theme", "N/A"),
            "Country": m.get("country", "N/A"),
        })
    return pd.DataFrame(rows)

# ============================================================
# METRICS
# ============================================================


def clean_returns(r: pd.Series) -> pd.Series:
    x = pd.to_numeric(r.copy(), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    x.index = pd.to_datetime(x.index)
    try:
        x.index = x.index.tz_localize(None)
    except Exception:
        pass
    x = x[~x.index.duplicated(keep="last")].sort_index()
    return x


def annualized_return(r: pd.Series) -> float:
    x = clean_returns(r)
    return (1 + x).prod() ** (TRADING_DAYS / len(x)) - 1 if len(x) else np.nan


def annualized_volatility(r: pd.Series) -> float:
    x = clean_returns(r)
    return x.std() * np.sqrt(TRADING_DAYS) if len(x) else np.nan


def cagr(r: pd.Series) -> float:
    x = clean_returns(r)
    if len(x) == 0:
        return np.nan
    years = max((x.index[-1] - x.index[0]).days / 365.25, 1e-9)
    return (1 + x).prod() ** (1 / years) - 1


def sharpe_ratio(r: pd.Series, rf: float) -> float:
    vol = annualized_volatility(r)
    return np.nan if pd.isna(vol) or vol == 0 else (annualized_return(r) - rf) / vol


def sortino_ratio(r: pd.Series, rf: float) -> float:
    x = clean_returns(r)
    downside = x[x < 0].std() * np.sqrt(TRADING_DAYS)
    return np.nan if pd.isna(downside) or downside == 0 else (annualized_return(x) - rf) / downside


def max_drawdown(r: pd.Series) -> float:
    x = clean_returns(r)
    if len(x) == 0:
        return np.nan
    eq = (1 + x).cumprod()
    dd = eq / eq.cummax() - 1
    return dd.min()


def drawdown_series(r: pd.Series) -> pd.Series:
    x = clean_returns(r)
    eq = (1 + x).cumprod()
    return (eq / eq.cummax() - 1).rename("Drawdown")


def historical_var(r: pd.Series, level: float) -> float:
    x = clean_returns(r)
    return x.quantile(1 - level) if len(x) else np.nan


def historical_cvar(r: pd.Series, level: float) -> float:
    x = clean_returns(r)
    if len(x) == 0:
        return np.nan
    v = x.quantile(1 - level)
    tail = x[x <= v]
    return tail.mean() if len(tail) else np.nan


def cornish_fisher_var(r: pd.Series, level: float = 0.95) -> float:
    x = clean_returns(r)
    if len(x) < 30:
        return historical_var(x, level)
    z = st_stats.norm.ppf(1 - level)
    s = x.skew()
    k = x.kurtosis()
    z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3*z) * k / 24 - (2*z**3 - 5*z) * (s**2) / 36
    return x.mean() + x.std() * z_cf


def cornish_fisher_cvar(r: pd.Series, level: float = 0.95) -> float:
    x = clean_returns(r)
    if len(x) < 30:
        return historical_cvar(x, level)
    threshold = cornish_fisher_var(x, level)
    tail = x[x <= threshold]
    if len(tail) < max(5, int(len(x) * (1 - level) * 0.25)):
        return historical_cvar(x, level)
    return tail.mean()


def tracking_error(p: pd.Series, b: pd.Series) -> float:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    return (p - b).std() * np.sqrt(TRADING_DAYS)


def beta_to_benchmark(p: pd.Series, b: pd.Series) -> float:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    return p.cov(b) / b.var() if b.var() != 0 else np.nan


def information_ratio(p: pd.Series, b: pd.Series) -> float:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    te = tracking_error(p, b)
    return np.nan if pd.isna(te) or te == 0 else (annualized_return(p) - annualized_return(b)) / te


def alpha_annualized(p: pd.Series, b: pd.Series, rf: float) -> float:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    beta = beta_to_benchmark(p, b)
    rp = annualized_return(p)
    rb = annualized_return(b)
    return rp - (rf + beta * (rb - rf)) if pd.notna(beta) else np.nan


def gain_loss_ratio(r: pd.Series) -> float:
    x = clean_returns(r)
    pos_mean = x[x > 0].mean()
    neg_mean = abs(x[x < 0].mean())
    return np.nan if pd.isna(neg_mean) or neg_mean == 0 else pos_mean / neg_mean


def pain_index(r: pd.Series) -> float:
    x = clean_returns(r)
    if len(x) == 0:
        return np.nan
    eq = (1 + x).cumprod()
    dd = (eq / eq.cummax() - 1) * 100
    return np.sqrt(np.mean(dd ** 2))


def pain_ratio(r: pd.Series, rf: float) -> float:
    pi = pain_index(r)
    return np.nan if pd.isna(pi) or pi == 0 else (cagr(r) - rf) / (pi / 100)


def martin_ratio(r: pd.Series, rf: float) -> float:
    return pain_ratio(r, rf)


def kappa_3_ratio(r: pd.Series, threshold: float = 0.0) -> float:
    x = clean_returns(r)
    if len(x) == 0:
        return np.nan
    excess = (threshold - x).clip(lower=0)
    lpm3 = np.mean(excess ** 3) ** (1 / 3)
    return np.nan if lpm3 == 0 else (np.mean(x) - threshold) / lpm3


def stutzer_index(r: pd.Series, max_theta: float = 10.0, steps: int = 80) -> float:
    x = clean_returns(r)
    if len(x) < 10:
        return np.nan
    best_value = -np.inf
    for theta in np.linspace(0.01, max_theta, steps):
        val = np.mean(np.exp(-theta * x))
        if val > 0:
            v = np.log(val) / theta
            best_value = max(best_value, v)
    return -best_value if best_value != -np.inf else np.nan


def capture_ratios(portfolio: pd.Series, benchmark: pd.Series) -> Dict[str, float]:
    p, b = align_two(portfolio, benchmark, "Portfolio", "Benchmark")
    up = b > 0
    down = b < 0
    up_capture = p[up].sum() / b[up].sum() if b[up].sum() != 0 else np.nan
    down_capture = p[down].sum() / b[down].sum() if b[down].sum() != 0 else np.nan
    return {
        "Up Capture Ratio": up_capture,
        "Down Capture Ratio": down_capture,
        "Capture Ratio": up_capture / down_capture if pd.notna(down_capture) and down_capture != 0 else np.nan,
    }


def appraisal_ratio(portfolio: pd.Series, benchmark: pd.Series, rf: float = 0.0) -> float:
    p, b = align_two(portfolio, benchmark, "Portfolio", "Benchmark")
    beta = p.cov(b) / b.var() if b.var() != 0 else np.nan
    if pd.isna(beta):
        return np.nan
    alpha_daily = p.mean() - beta * b.mean() - rf / TRADING_DAYS
    residual = p - beta * b - alpha_daily
    residual_vol = residual.std() * np.sqrt(TRADING_DAYS)
    return np.nan if residual_vol == 0 else alpha_daily * TRADING_DAYS / residual_vol


def rolling_tracking_error(p: pd.Series, b: pd.Series, window: int) -> pd.Series:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    return ((p - b).rolling(window).std() * np.sqrt(TRADING_DAYS)).rename("Rolling Tracking Error")


def rolling_beta(p: pd.Series, b: pd.Series, window: int) -> pd.Series:
    p, b = align_two(p, b, "Portfolio", "Benchmark")
    return (p.rolling(window).cov(b) / b.rolling(window).var()).rename("Rolling Beta")


def kalman_beta(portfolio: pd.Series, benchmark: pd.Series, delta: float = 1e-5) -> pd.Series:
    p, b = align_two(portfolio, benchmark, "Portfolio", "Benchmark")
    n = len(p)
    beta_hat = np.zeros(n)
    P = np.ones(n)
    beta_hat[0] = p.iloc[0] / b.iloc[0] if b.iloc[0] != 0 else 1.0
    P[0] = 1.0
    for i in range(1, n):
        beta_pred = beta_hat[i - 1]
        P_pred = P[i - 1] + delta
        y = p.iloc[i]
        x = b.iloc[i]
        if x != 0:
            K = P_pred * x / (x * P_pred * x + 1e-6)
            beta_hat[i] = beta_pred + K * (y - x * beta_pred)
            P[i] = (1 - K * x) * P_pred
        else:
            beta_hat[i] = beta_pred
            P[i] = P_pred
    return pd.Series(beta_hat, index=p.index, name="Kalman Beta")


def rolling_sharpe(r: pd.Series, rf: float, window: int) -> pd.Series:
    x = clean_returns(r)
    daily_rf = rf / TRADING_DAYS
    excess = x - daily_rf
    return (excess.rolling(window).mean() / excess.rolling(window).std() * np.sqrt(TRADING_DAYS)).rename("Rolling Sharpe")


def rolling_var_cvar(r: pd.Series, window: int) -> pd.DataFrame:
    x = clean_returns(r)
    out = pd.DataFrame(index=x.index)
    for level in [0.95, 0.99]:
        q = 1 - level
        out[f"VaR {int(level*100)}%"] = x.rolling(window).quantile(q)
        out[f"CVaR {int(level*100)}%"] = x.rolling(window).apply(
            lambda z: np.mean(np.array(z)[np.array(z) <= np.quantile(np.array(z), q)]) if len(z) >= 20 else np.nan,
            raw=True,
        )
    return out


def metrics_for_returns(return_map: Dict[str, pd.Series], benchmark: pd.Series, rf: float) -> pd.DataFrame:
    rows = []
    for name, r in return_map.items():
        try:
            p, b = align_two(r, benchmark, name, "Benchmark")
            cap = capture_ratios(p, b)
            rows.append({
                "Strategy / Instrument": name,
                "Annual Return": annualized_return(p),
                "Annual Volatility": annualized_volatility(p),
                "Sharpe": sharpe_ratio(p, rf),
                "Sortino": sortino_ratio(p, rf),
                "Max Drawdown": max_drawdown(p),
                "VaR 95% Daily": historical_var(p, 0.95),
                "CVaR 95% Daily": historical_cvar(p, 0.95),
                "VaR 99% Daily": historical_var(p, 0.99),
                "CVaR 99% Daily": historical_cvar(p, 0.99),
                "Cornish-Fisher VaR 95%": cornish_fisher_var(p, 0.95),
                "Cornish-Fisher CVaR 95%": cornish_fisher_cvar(p, 0.95),
                "Tracking Error vs Benchmark": tracking_error(p, b),
                "Beta vs Benchmark": beta_to_benchmark(p, b),
                "Annual Alpha vs Benchmark": alpha_annualized(p, b, rf),
                "Information Ratio": information_ratio(p, b),
                "Skew": p.skew(),
                "Kurtosis": p.kurtosis(),
                "Gain-Loss Ratio": gain_loss_ratio(p),
                "Martin Ratio": martin_ratio(p, rf),
                "Pain Index": pain_index(p),
                "Pain Ratio": pain_ratio(p, rf),
                "Kappa 3": kappa_3_ratio(p, 0),
                "Stutzer Index": stutzer_index(p),
                "Up Capture Ratio": cap.get("Up Capture Ratio", np.nan),
                "Down Capture Ratio": cap.get("Down Capture Ratio", np.nan),
                "Appraisal Ratio": appraisal_ratio(p, b, rf),
            })
        except Exception as exc:
            rows.append({"Strategy / Instrument": name, "Error": str(exc)})
    return pd.DataFrame(rows)

# ============================================================
# STRATEGY ENGINE
# ============================================================


def equal_weight(returns: pd.DataFrame) -> Tuple[pd.Series, Dict[str, float]]:
    w = pd.Series(1 / returns.shape[1], index=returns.columns)
    return returns.dot(w).rename("Equal Weight"), w.to_dict()


def inverse_vol(returns: pd.DataFrame) -> Tuple[pd.Series, Dict[str, float]]:
    vol = returns.std().replace(0, np.nan)
    inv = 1 / vol
    w = (inv / inv.sum()).fillna(0)
    return returns.dot(w).rename("Inverse Volatility"), w.to_dict()


def custom_weight_strategy(returns: pd.DataFrame, weights: Dict[str, float]) -> Tuple[pd.Series, Dict[str, float]]:
    w = pd.Series(weights).reindex(returns.columns).fillna(0)
    if w.sum() <= 0:
        w = pd.Series(1 / returns.shape[1], index=returns.columns)
    else:
        w = w / w.sum()
    return returns.dot(w).rename("User Custom Weights"), w.to_dict()


def optimize_strategies(prices: pd.DataFrame, returns: pd.DataFrame, rf: float, max_weight: float) -> Tuple[Dict[str, pd.Series], Dict[str, Dict[str, float]], pd.DataFrame]:
    strategy_returns: Dict[str, pd.Series] = {}
    weights: Dict[str, Dict[str, float]] = {}
    perf_rows: List[Dict[str, Any]] = []
    if not PYPFOPT_AVAILABLE:
        return strategy_returns, weights, pd.DataFrame([{"Strategy": "PyPortfolioOpt", "Error": "PyPortfolioOpt package unavailable"}])
    if not _pkg_available("sklearn"):
        return strategy_returns, weights, pd.DataFrame([{"Strategy": "PyPortfolioOpt", "Error": "scikit-learn missing"}])
    try:
        mu = expected_returns.mean_historical_return(prices, frequency=TRADING_DAYS)
        S = risk_models.CovarianceShrinkage(prices, frequency=TRADING_DAYS).ledoit_wolf()
    except Exception as exc:
        return strategy_returns, weights, pd.DataFrame([{"Strategy": "PyPortfolioOpt", "Error": f"Preparation failed: {exc}"}])
    try:
        ef = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
        ef.max_sharpe(risk_free_rate=rf)
        clean = ef.clean_weights()
        perf = ef.portfolio_performance(risk_free_rate=rf, verbose=False)
        w = pd.Series(clean).reindex(returns.columns).fillna(0)
        if w.sum() > 0:
            w = w / w.sum()
        strategy_returns["Max Sharpe"] = returns.dot(w).rename("Max Sharpe")
        weights["Max Sharpe"] = w.to_dict()
        perf_rows.append({"Strategy": "Max Sharpe", "Expected Return": perf[0], "Expected Volatility": perf[1], "Expected Sharpe": perf[2]})
    except Exception as exc:
        perf_rows.append({"Strategy": "Max Sharpe", "Error": str(exc)})
    try:
        ef = EfficientFrontier(mu, S, weight_bounds=(0, max_weight))
        ef.min_volatility()
        clean = ef.clean_weights()
        perf = ef.portfolio_performance(risk_free_rate=rf, verbose=False)
        w = pd.Series(clean).reindex(returns.columns).fillna(0)
        if w.sum() > 0:
            w = w / w.sum()
        strategy_returns["Min Volatility"] = returns.dot(w).rename("Min Volatility")
        weights["Min Volatility"] = w.to_dict()
        perf_rows.append({"Strategy": "Min Volatility", "Expected Return": perf[0], "Expected Volatility": perf[1], "Expected Sharpe": perf[2]})
    except Exception as exc:
        perf_rows.append({"Strategy": "Min Volatility", "Error": str(exc)})
    return strategy_returns, weights, pd.DataFrame(perf_rows)

# ============================================================
# ALPHA ENGINE
# ============================================================


def zscore_frame(df: pd.DataFrame, window: int) -> pd.DataFrame:
    mu = df.rolling(window).mean()
    sig = df.rolling(window).std().replace(0, np.nan)
    return (df - mu) / sig


def cross_sectional_rank_score(df: pd.DataFrame, higher_is_better: bool = True) -> pd.DataFrame:
    ranks = df.rank(axis=1, pct=True, ascending=not higher_is_better)
    return (ranks - 0.5) * 2.0


def build_alpha_signals(returns: pd.DataFrame, prices: pd.DataFrame, momentum_short: int = 63, momentum_long: int = 126, meanrev_window: int = 63, vol_window: int = 63) -> Dict[str, pd.DataFrame]:
    px = prices.reindex(returns.index).dropna(how="any")
    r = returns.reindex(px.index).dropna(how="any")
    mom_short = px.pct_change(momentum_short)
    mom_long = px.pct_change(momentum_long)
    momentum_score = 0.5 * cross_sectional_rank_score(mom_short, True) + 0.5 * cross_sectional_rank_score(mom_long, True)
    price_z = zscore_frame(np.log(px), meanrev_window)
    meanrev_score = cross_sectional_rank_score(-price_z, True)
    realized_vol = r.rolling(vol_window).std() * np.sqrt(TRADING_DAYS)
    vol_quality_score = cross_sectional_rank_score(-realized_vol, True)
    composite = (momentum_score.reindex(r.index).fillna(0) + meanrev_score.reindex(r.index).fillna(0) + vol_quality_score.reindex(r.index).fillna(0)) / 3.0
    return {
        "Momentum": momentum_score.dropna(how="all"),
        "Mean Reversion": meanrev_score.dropna(how="all"),
        "Volatility Quality": vol_quality_score.dropna(how="all"),
        "Composite Alpha": composite.dropna(how="all"),
    }


def alpha_tilt_weights(signal: pd.Series, base_weight: pd.Series, tilt_strength: float, max_weight: float) -> pd.Series:
    s = signal.reindex(base_weight.index).fillna(0.0)
    raw = base_weight * (1 + tilt_strength * s)
    raw = raw.clip(lower=0.0)
    if raw.sum() <= 0:
        raw = base_weight.copy()
    w = raw / raw.sum()
    for _ in range(20):
        capped = w.clip(upper=max_weight)
        excess = w.sum() - capped.sum()
        w = capped
        uncapped = w[w < max_weight]
        if excess <= 1e-10 or len(uncapped) == 0:
            break
        w.loc[uncapped.index] += excess * (w.loc[uncapped.index] / w.loc[uncapped.index].sum())
        w = w / w.sum()
    return w / w.sum()


def composite_alpha_strategy(returns: pd.DataFrame, signals: Dict[str, pd.DataFrame], tilt_strength: float, max_weight: float, rebalance_freq: str = "M") -> Tuple[pd.Series, Dict[str, float], pd.DataFrame]:
    composite = signals.get("Composite Alpha", pd.DataFrame()).reindex(returns.index).ffill()
    base = pd.Series(1 / returns.shape[1], index=returns.columns)
    out_returns = []
    weight_rows = []
    current_w = base.copy()
    last_period = None
    for date, row in returns.iterrows():
        period = date.to_period("M") if rebalance_freq == "M" else date.to_period("Q")
        if last_period is None or period != last_period:
            if date in composite.index:
                current_w = alpha_tilt_weights(composite.loc[date], base, tilt_strength, max_weight)
            last_period = period
        out_returns.append(float(np.dot(row.reindex(returns.columns).fillna(0).values, current_w.values)))
        d = {"Date": date}
        d.update(current_w.to_dict())
        weight_rows.append(d)
    r = pd.Series(out_returns, index=returns.index, name="Composite Alpha Tilt")
    w_last = current_w.to_dict()
    w_hist = pd.DataFrame(weight_rows).set_index("Date") if weight_rows else pd.DataFrame()
    return r, w_last, w_hist


def forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    return (1 + returns).rolling(horizon).apply(lambda x: np.prod(x) - 1, raw=True).shift(-horizon)


def information_coefficient(signal: pd.DataFrame, returns: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    fwd = forward_returns(returns, horizon)
    common_idx = signal.index.intersection(fwd.index)
    rows = []
    for d in common_idx:
        s = signal.loc[d]
        f = fwd.loc[d]
        df = pd.concat([s.rename("Signal"), f.rename("Forward Return")], axis=1).dropna()
        if len(df) >= 3:
            rows.append({"Date": d, "IC Spearman": df["Signal"].corr(df["Forward Return"], method="spearman"), "IC Pearson": df["Signal"].corr(df["Forward Return"], method="pearson")})
    return pd.DataFrame(rows).set_index("Date") if rows else pd.DataFrame()


def information_coefficient_decay(signals: Dict[str, pd.DataFrame], returns: pd.DataFrame, max_lag: int = 10) -> pd.DataFrame:
    rows = []
    for name, sig in signals.items():
        for lag in range(1, max_lag + 1):
            ic = information_coefficient(sig, returns, horizon=lag)
            if not ic.empty:
                rows.append({"Signal": name, "Lag (Days)": lag, "Mean IC Spearman": ic["IC Spearman"].mean(), "IC Hit Rate": (ic["IC Spearman"] > 0).mean(), "Observations": len(ic)})
    return pd.DataFrame(rows)


def latest_signal_table(signals: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, sig in signals.items():
        if sig.empty:
            continue
        latest = sig.dropna(how="all").iloc[-1]
        for t, v in latest.items():
            meta = EQUITY_UNIVERSE.get(t, {})
            rows.append({"Signal Family": name, "Ticker": t, "Company": meta.get("company", t), "Sector": meta.get("sector", "N/A"), "Score": v})
    return pd.DataFrame(rows)

# ============================================================
# RISK ATTRIBUTION AND SCENARIOS
# ============================================================


def variance_risk_contribution(returns: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    w = pd.Series(weights).reindex(returns.columns).fillna(0.0)
    if w.sum() != 0:
        w = w / w.sum()
    cov = returns.cov() * TRADING_DAYS
    port_var = float(w.T @ cov @ w)
    mrc = cov @ w
    rc = w * mrc
    pct = rc / port_var if port_var != 0 else rc * np.nan
    rows = []
    for t in returns.columns:
        meta = EQUITY_UNIVERSE.get(t, {})
        rows.append({
            "Ticker": t,
            "Company": meta.get("company", t),
            "Sector": meta.get("sector", "N/A"),
            "Weight": w.get(t, 0.0),
            "Component Vol Contribution": rc.get(t, np.nan),
            "Risk Contribution %": pct.get(t, np.nan),
            "Standalone Volatility": returns[t].std() * np.sqrt(TRADING_DAYS),
        })
    return pd.DataFrame(rows).sort_values("Risk Contribution %", ascending=False)


def tail_contribution(returns: pd.DataFrame, weights: Dict[str, float], level: float = 0.95) -> pd.DataFrame:
    w = pd.Series(weights).reindex(returns.columns).fillna(0.0)
    if w.sum() != 0:
        w = w / w.sum()
    port = returns.dot(w)
    var = port.quantile(1 - level)
    tail = returns.loc[port <= var]
    avg_tail_asset = tail.mean()
    contribution = w * avg_tail_asset
    total_tail = contribution.sum()
    pct = contribution / total_tail if total_tail != 0 else contribution * np.nan
    rows = []
    for t in returns.columns:
        meta = EQUITY_UNIVERSE.get(t, {})
        rows.append({
            "Ticker": t,
            "Company": meta.get("company", t),
            "Sector": meta.get("sector", "N/A"),
            "Weight": w.get(t, 0.0),
            f"Tail Contribution CVaR {int(level*100)}%": contribution.get(t, np.nan),
            "Tail Contribution %": pct.get(t, np.nan),
        })
    return pd.DataFrame(rows).sort_values("Tail Contribution %", ascending=False)


def sector_exposure_table(weights: Dict[str, float]) -> pd.DataFrame:
    rows = []
    for t, w in weights.items():
        meta = EQUITY_UNIVERSE.get(t, {})
        rows.append({"Sector": meta.get("sector", "N/A"), "Weight": w})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.groupby("Sector", as_index=False)["Weight"].sum().sort_values("Weight", ascending=False)


def scenario_definitions() -> Dict[str, Tuple[str, str]]:
    return {
        "COVID Crash": ("2020-02-19", "2020-03-23"),
        "Post-COVID Recovery": ("2020-03-24", "2020-12-31"),
        "2022 Inflation / Rate Shock": ("2022-01-03", "2022-10-14"),
        "2023 Banking Stress": ("2023-03-01", "2023-05-15"),
        "AI / Mega-cap Concentration Regime": ("2023-01-03", "2024-12-31"),
        "Recent 1Y Window": ((dt.date.today() - dt.timedelta(days=365)).strftime("%Y-%m-%d"), dt.date.today().strftime("%Y-%m-%d")),
    }


def scenario_stress_table(strategy_returns: Dict[str, pd.Series], benchmark: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scen, (s, e) in scenario_definitions().items():
        start = pd.to_datetime(s)
        end = pd.to_datetime(e)
        for name, r in strategy_returns.items():
            sr = clean_returns(r)
            period = sr.loc[(sr.index >= start) & (sr.index <= end)]
            if len(period) < 5:
                continue
            bench_period = clean_returns(benchmark).loc[(clean_returns(benchmark).index >= start) & (clean_returns(benchmark).index <= end)]
            rows.append({
                "Scenario": scen,
                "Start": start.strftime("%Y-%m-%d"),
                "End": end.strftime("%Y-%m-%d"),
                "Strategy": name,
                "Cumulative Return": (1 + period).prod() - 1,
                "Annualized Volatility": annualized_volatility(period),
                "Max Drawdown": max_drawdown(period),
                "Benchmark Return": (1 + bench_period).prod() - 1 if len(bench_period) >= 5 else np.nan,
                "Observations": len(period),
            })
    return pd.DataFrame(rows)

# ============================================================
# OPTIONAL GARCH AND QUANTSTATS
# ============================================================


def run_garch_one(r: pd.Series, ticker: str) -> Dict[str, Any]:
    if not ARCH_AVAILABLE:
        return {"Ticker": ticker, "Error": "arch package unavailable"}
    x = clean_returns(r) * 100
    if len(x) < 250:
        return {"Ticker": ticker, "Error": "Too few observations for GARCH"}
    try:
        model = arch_model(x, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
        res = model.fit(disp="off")
        cond_vol = res.conditional_volatility / 100
        return {
            "Ticker": ticker,
            "AIC": res.aic,
            "BIC": res.bic,
            "Latest Conditional Vol Daily": cond_vol.iloc[-1],
            "Latest Conditional Vol Annual": cond_vol.iloc[-1] * np.sqrt(TRADING_DAYS),
            "Conditional Vol Series": cond_vol,
        }
    except Exception as exc:
        return {"Ticker": ticker, "Error": str(exc)}


def quantstats_html(r: pd.Series, benchmark: Optional[pd.Series], title: str, output_path: str) -> Optional[str]:
    if not QS_AVAILABLE:
        return None
    try:
        x = clean_returns(r)
        b = clean_returns(benchmark) if benchmark is not None else None
        qs.reports.html(x, benchmark=b, title=title, output=output_path, download_filename=output_path)
        return output_path if os.path.exists(output_path) else None
    except Exception as exc:
        st.warning(f"QuantStats export failed for {title}: {exc}")
        return None

# ============================================================
# CHART BUILDERS
# ============================================================


def chart_cumulative_returns(return_map: Dict[str, pd.Series], benchmark: Optional[pd.Series] = None) -> go.Figure:
    fig = go.Figure()
    for i, (name, r) in enumerate(return_map.items()):
        x = clean_returns(r)
        eq = (1 + x).cumprod()
        fig.add_trace(go.Scatter(x=eq.index, y=eq, mode="lines", name=name, line=dict(color=color_for_name(name, i), width=2)))
    if benchmark is not None:
        b = clean_returns(benchmark)
        eqb = (1 + b).cumprod()
        fig.add_trace(go.Scatter(x=eqb.index, y=eqb, mode="lines", name="Benchmark", line=dict(color="#64748b", width=2, dash="dash")))
    fig.update_layout(title="Cumulative Return Comparison", xaxis_title="Date", yaxis_title="Growth of $1", height=620, legend=dict(orientation="h", y=-0.2))
    return fig


def chart_drawdowns(return_map: Dict[str, pd.Series]) -> go.Figure:
    fig = go.Figure()
    for i, (name, r) in enumerate(return_map.items()):
        dd = drawdown_series(r)
        fig.add_trace(go.Scatter(x=dd.index, y=dd, mode="lines", name=name, line=dict(color=color_for_name(name, i), width=1.8)))
    fig.update_layout(title="Drawdown Comparison", xaxis_title="Date", yaxis_title="Drawdown", height=560, yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.2))
    return fig


def chart_weights(weights: Dict[str, Dict[str, float]]) -> go.Figure:
    if not weights:
        return go.Figure()
    wdf = pd.DataFrame(weights).fillna(0)
    fig = go.Figure()
    for i, strategy in enumerate(wdf.columns):
        fig.add_trace(go.Bar(x=wdf.index, y=wdf[strategy], name=strategy, marker_color=color_for_name(strategy, i)))
    fig.update_layout(title="Portfolio Weights by Strategy", barmode="group", xaxis_title="Ticker", yaxis_title="Weight", height=620, yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.2))
    return fig


def chart_sector_exposure(sector_df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    if not sector_df.empty:
        fig.add_trace(go.Bar(x=sector_df["Sector"], y=sector_df["Weight"], marker_color=QFA_COLORS["navy"], name="Sector Weight"))
    fig.update_layout(title=title, xaxis_title="Sector", yaxis_title="Weight", height=500, yaxis_tickformat=".0%")
    return fig


def chart_risk_return(metrics: pd.DataFrame) -> go.Figure:
    df = metrics.copy()
    df = df.dropna(subset=["Annual Volatility", "Annual Return"])
    fig = px.scatter(df, x="Annual Volatility", y="Annual Return", text="Strategy / Instrument", size=np.maximum(df.get("Sharpe", pd.Series(0, index=df.index)).abs(), 0.2), color="Sharpe", color_continuous_scale="gray")
    fig.update_traces(textposition="top center")
    fig.update_layout(title="Risk / Return Map", xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=600)
    return fig


def chart_rolling_beta(strategy_returns: Dict[str, pd.Series], benchmark: pd.Series, selected: List[str], window: int) -> go.Figure:
    fig = go.Figure()
    for i, name in enumerate(selected):
        if name in strategy_returns:
            try:
                rb = rolling_beta(strategy_returns[name], benchmark, window)
                fig.add_trace(go.Scatter(x=rb.index, y=rb, mode="lines", name=f"{name} Rolling Beta", line=dict(color=color_for_name(name, i), width=2)))
                kb = kalman_beta(strategy_returns[name], benchmark)
                fig.add_trace(go.Scatter(x=kb.index, y=kb, mode="lines", name=f"{name} Kalman Beta", line=dict(color=color_for_name(name, i), width=1.5, dash="dot")))
            except Exception:
                continue
    fig.add_hline(y=1.0, line_dash="dash", line_color="#64748b")
    fig.update_layout(title=f"Rolling Beta and Kalman Beta vs Benchmark ({window}D)", xaxis_title="Date", yaxis_title="Beta", height=560, legend=dict(orientation="h", y=-0.2))
    return fig


def chart_rolling_te(strategy_returns: Dict[str, pd.Series], benchmark: pd.Series, selected: List[str], window: int) -> go.Figure:
    fig = go.Figure()
    for i, name in enumerate(selected):
        if name in strategy_returns:
            try:
                te = rolling_tracking_error(strategy_returns[name], benchmark, window)
                fig.add_trace(go.Scatter(x=te.index, y=te, mode="lines", name=name, line=dict(color=color_for_name(name, i), width=2)))
            except Exception:
                continue
    fig.update_layout(title=f"Rolling Tracking Error vs Benchmark ({window}D)", xaxis_title="Date", yaxis_title="Tracking Error", yaxis_tickformat=".0%", height=560, legend=dict(orientation="h", y=-0.2))
    return fig


def chart_ic_decay(ic_decay: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not ic_decay.empty:
        for i, sig in enumerate(ic_decay["Signal"].unique()):
            d = ic_decay[ic_decay["Signal"] == sig]
            fig.add_trace(go.Scatter(x=d["Lag (Days)"], y=d["Mean IC Spearman"], mode="lines+markers", name=sig, line=dict(color=QFA_SEQUENCE[i % len(QFA_SEQUENCE)])))
    fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
    fig.update_layout(title="Information Coefficient Decay", xaxis_title="Forward Lag (Days)", yaxis_title="Mean Spearman IC", height=520)
    return fig


def chart_correlation(returns: pd.DataFrame) -> go.Figure:
    corr = returns.corr()
    fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale="RdBu", zmid=0, colorbar=dict(title="Corr")))
    fig.update_layout(title="Daily Return Correlation Matrix", height=700)
    return fig


def chart_risk_contribution(rc: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    if not rc.empty:
        fig.add_trace(go.Bar(x=rc["Ticker"], y=rc["Risk Contribution %"], marker_color=QFA_COLORS["risk_red"], name="Risk Contribution"))
        fig.add_trace(go.Scatter(x=rc["Ticker"], y=rc["Weight"], mode="lines+markers", name="Weight", line=dict(color=QFA_COLORS["navy"]), yaxis="y"))
    fig.update_layout(title=title, xaxis_title="Ticker", yaxis_title="Contribution / Weight", yaxis_tickformat=".0%", height=560)
    return fig


def chart_price_panel(prices: pd.DataFrame, selected: List[str]) -> go.Figure:
    fig = go.Figure()
    for i, t in enumerate(selected):
        if t in prices.columns:
            s = prices[t] / prices[t].dropna().iloc[0]
            fig.add_trace(go.Scatter(x=s.index, y=s, name=t, line=dict(color=QFA_SEQUENCE[i % len(QFA_SEQUENCE)], width=1.8)))
    fig.update_layout(title="Normalized Price Panel", xaxis_title="Date", yaxis_title="Normalized Price", height=620, legend=dict(orientation="h", y=-0.2))
    return fig

# ============================================================
# REPORT EXPORT ENGINE
# ============================================================


def df_to_html_table(df: pd.DataFrame, title: str, max_rows: int = 200) -> str:
    if df is None or df.empty:
        return f"<h3>{html.escape(title)}</h3><p>No data available.</p>"
    d = df.copy().head(max_rows)
    for col in d.columns:
        if pd.api.types.is_float_dtype(d[col]):
            d[col] = d[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    return f"<h3>{html.escape(title)}</h3>" + d.to_html(index=False, classes="qfa-table", border=0, escape=False)


def fig_to_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})


def build_full_html_report(
    title: str,
    benchmark_name: str,
    universe_df: pd.DataFrame,
    metrics: pd.DataFrame,
    data_quality: pd.DataFrame,
    weights: Dict[str, Dict[str, float]],
    strategy_returns: Dict[str, pd.Series],
    benchmark_returns: pd.Series,
    risk_contrib: Dict[str, pd.DataFrame],
    scenario_df: pd.DataFrame,
    signal_latest: pd.DataFrame,
    ic_decay: pd.DataFrame,
    charts: Dict[str, go.Figure],
) -> str:
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    best = metrics.dropna(subset=["Sharpe"]).sort_values("Sharpe", ascending=False).head(1)
    best_name = best["Strategy / Instrument"].iloc[0] if not best.empty else "N/A"
    best_sharpe = best["Sharpe"].iloc[0] if not best.empty else np.nan
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>",
        """
        <style>
        body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:0;background:#f8fafc;color:#0f172a;}
        .hero{background:linear-gradient(135deg,#0f172a,#1e293b);color:white;padding:34px 42px;border-bottom:5px solid #c9a227;}
        .hero h1{margin:0;font-size:32px}.hero p{color:#cbd5e1;margin:7px 0 0}.chip{display:inline-block;margin-top:12px;padding:5px 10px;border:1px solid rgba(203,213,225,.35);border-radius:999px;color:#cbd5e1;font-size:11px;font-weight:800}.wrap{padding:28px 36px}.card{background:white;border:1px solid #e5e7eb;border-radius:18px;padding:18px;margin:16px 0;box-shadow:0 8px 22px rgba(15,23,42,.06)}
        .grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.kpi{background:white;border:1px solid #e5e7eb;border-left:6px solid #334155;border-radius:16px;padding:16px}.label{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.08em;font-weight:800}.value{font-size:24px;font-weight:900;margin-top:7px}.qfa-table{border-collapse:collapse;width:100%;font-size:12px}.qfa-table th{background:#0f172a;color:white;padding:8px;text-align:left}.qfa-table td{border-bottom:1px solid #e5e7eb;padding:7px}.nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #e5e7eb;padding:10px 36px;z-index:10}.nav a{margin-right:14px;color:#334155;text-decoration:none;font-weight:800;font-size:12px}h2{margin-top:34px;border-bottom:1px solid #e5e7eb;padding-bottom:8px}h3{color:#334155}.note{background:#fff7ed;border-left:5px solid #f59e0b;padding:14px;border-radius:10px;color:#78350f}
        </style>
        """,
        "</head><body>",
        f"<div class='hero'><div style='color:#c9a227;font-size:12px;letter-spacing:.16em;font-weight:900'>INSTITUTIONAL EQUITY STRATEGY LAB</div><h1>{html.escape(title)}</h1><p>Custom 20-name equity universe • Yahoo Finance only • Benchmark: {html.escape(benchmark_name)}</p><p>{html.escape(BRAND_SIGNATURE)}</p><span class='chip'>{html.escape(VERSION)} • Generated {generated}</span></div>",
        "<div class='nav'><a href='#exec'>Executive</a><a href='#charts'>Charts</a><a href='#metrics'>Metrics</a><a href='#risk'>Risk Attribution</a><a href='#alpha'>Alpha</a><a href='#scenarios'>Scenarios</a><a href='#data'>Data Quality</a></div>",
        "<div class='wrap'>",
        "<section id='exec'><h2>Executive Summary</h2>",
        "<div class='grid'>",
        f"<div class='kpi'><div class='label'>Best Sharpe Strategy</div><div class='value'>{html.escape(str(best_name))}</div><p>{'' if pd.isna(best_sharpe) else f'Sharpe {best_sharpe:.2f}'}</p></div>",
        f"<div class='kpi'><div class='label'>Benchmark</div><div class='value'>{html.escape(benchmark_name)}</div><p>Default institutional benchmark layer</p></div>",
        f"<div class='kpi'><div class='label'>Universe Size</div><div class='value'>{len(universe_df)}</div><p>Aligned daily equity universe</p></div>",
        f"<div class='kpi'><div class='label'>Data Source</div><div class='value'>Yahoo</div><p>No synthetic fallback data</p></div>",
        "</div>",
        "<div class='note'>This report is a quantitative decision-support artifact, not investment advice. All results depend on Yahoo Finance data availability, selected lookback window, portfolio constraints and transaction cost assumptions.</div>",
        "</section>",
    ]
    html_parts.append("<section id='charts'><h2>Interactive Figures</h2>")
    for name, fig in charts.items():
        html_parts.append(f"<div class='card'><h3>{html.escape(name)}</h3>{fig_to_html(fig)}</div>")
    html_parts.append("</section>")
    html_parts.append("<section id='metrics'><h2>Performance Metrics</h2><div class='card'>")
    html_parts.append(df_to_html_table(metrics, "Strategy Metrics", 200))
    html_parts.append("</div></section>")
    html_parts.append("<section id='risk'><h2>Risk Attribution</h2>")
    for name, rc in risk_contrib.items():
        html_parts.append("<div class='card'>" + df_to_html_table(rc, f"{name} — Volatility Risk Contribution", 200) + "</div>")
    html_parts.append("</section>")
    html_parts.append("<section id='alpha'><h2>Alpha and Signal Diagnostics</h2><div class='card'>")
    html_parts.append(df_to_html_table(signal_latest, "Latest Signal Scores", 400))
    html_parts.append("</div><div class='card'>")
    html_parts.append(df_to_html_table(ic_decay, "Information Coefficient Decay", 200))
    html_parts.append("</div></section>")
    html_parts.append("<section id='scenarios'><h2>Scenario Stress Testing</h2><div class='card'>")
    html_parts.append(df_to_html_table(scenario_df, "Scenario Stress Table", 300))
    html_parts.append("</div></section>")
    html_parts.append("<section id='data'><h2>Universe and Data Quality</h2><div class='card'>")
    html_parts.append(df_to_html_table(universe_df, "Universe Registry", 100))
    html_parts.append("</div><div class='card'>")
    html_parts.append(df_to_html_table(data_quality, "Data Quality Report", 100))
    html_parts.append("</div></section>")
    html_parts.append("</div></body></html>")
    return "\n".join(html_parts)


def write_outputs(
    output_dir: str,
    universe_df: pd.DataFrame,
    metrics: pd.DataFrame,
    data_quality: pd.DataFrame,
    weights: Dict[str, Dict[str, float]],
    strategy_returns: Dict[str, pd.Series],
    benchmark_returns: pd.Series,
    risk_contrib: Dict[str, pd.DataFrame],
    tail_contrib: Dict[str, pd.DataFrame],
    scenario_df: pd.DataFrame,
    signal_latest: pd.DataFrame,
    ic_decay: pd.DataFrame,
    charts: Dict[str, go.Figure],
    html_report: str,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    files = {}
    def save_csv(df: pd.DataFrame, name: str):
        path = os.path.join(output_dir, name)
        df.to_csv(path, index=True if df.index.name or not isinstance(df.index, pd.RangeIndex) else False)
        files[name] = path
    save_csv(universe_df, "universe_registry.csv")
    save_csv(metrics, "strategy_metrics.csv")
    save_csv(data_quality, "data_quality_report.csv")
    save_csv(pd.DataFrame(weights).fillna(0), "strategy_weights.csv")
    save_csv(pd.DataFrame(strategy_returns), "strategy_daily_returns.csv")
    save_csv(benchmark_returns.rename("Benchmark Return").to_frame(), "benchmark_returns.csv")
    save_csv(scenario_df, "scenario_stress_testing.csv")
    save_csv(signal_latest, "latest_signal_scores.csv")
    save_csv(ic_decay, "information_coefficient_decay.csv")
    for name, rc in risk_contrib.items():
        save_csv(rc, f"risk_contribution_{name.replace(' ', '_')}.csv")
    for name, tc in tail_contrib.items():
        save_csv(tc, f"tail_contribution_{name.replace(' ', '_')}.csv")
    charts_dir = os.path.join(output_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    for name, fig in charts.items():
        fname = name.lower().replace(" ", "_").replace("/", "_") + ".html"
        path = os.path.join(charts_dir, fname)
        fig.write_html(path, include_plotlyjs="cdn", full_html=True, config={"displaylogo": False})
        files[f"charts/{fname}"] = path
    html_path = os.path.join(output_dir, "QFA_Prime_Equity_Strategy_Lab_v5_Report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_report)
    files["QFA_Prime_Equity_Strategy_Lab_v5_Report.html"] = html_path
    zip_path = output_dir.rstrip("/") + ".zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)
    shutil.make_archive(output_dir, "zip", output_dir)
    files["ZIP Package"] = zip_path
    return files

# ============================================================
# EDUCATIONAL / GOVERNANCE TABLES
# ============================================================


def strategy_notes_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"Strategy": "Equal Weight", "Objective": "Neutral baseline", "Method": "1/N allocation", "Governance Use": "Benchmark for model value-add and simplicity test"},
        {"Strategy": "User Custom Weights", "Objective": "Investment committee view", "Method": "Sidebar weights normalized to 100%", "Governance Use": "Tests discretionary target allocation"},
        {"Strategy": "Inverse Volatility", "Objective": "Risk-aware defensive allocation", "Method": "Weights proportional to 1 / historical volatility", "Governance Use": "Conservative risk-budget proxy"},
        {"Strategy": "Max Sharpe", "Objective": "Maximize expected excess return per unit risk", "Method": "PyPortfolioOpt + Ledoit-Wolf covariance + max weight cap", "Governance Use": "Requires robustness and concentration review"},
        {"Strategy": "Min Volatility", "Objective": "Capital preservation candidate", "Method": "Minimum covariance-based variance under constraints", "Governance Use": "Defensive optimizer benchmark"},
        {"Strategy": "Composite Alpha Tilt", "Objective": "Blend trend, reversion and volatility quality", "Method": "Monthly/quarterly alpha-score tilt around equal weight", "Governance Use": "Transparent alpha model requiring IC validation"},
    ])


def metric_dictionary() -> pd.DataFrame:
    return pd.DataFrame([
        {"Metric": "Annual Return", "Meaning": "Compounded annual return", "How to Read": "Higher is better only if risk is acceptable"},
        {"Metric": "Annual Volatility", "Meaning": "Annualized standard deviation", "How to Read": "Higher means rougher return path"},
        {"Metric": "Sharpe", "Meaning": "Excess return per unit volatility", "How to Read": "Above 1 is strong, below 0 is weak"},
        {"Metric": "Sortino", "Meaning": "Excess return per downside volatility", "How to Read": "Focuses on harmful volatility"},
        {"Metric": "Max Drawdown", "Meaning": "Worst peak-to-trough loss", "How to Read": "Capital pain measure"},
        {"Metric": "VaR/CVaR", "Meaning": "Tail-loss diagnostics", "How to Read": "CVaR is average loss beyond VaR"},
        {"Metric": "Tracking Error", "Meaning": "Active risk vs benchmark", "How to Read": "High TE means portfolio behaves differently than benchmark"},
        {"Metric": "Information Ratio", "Meaning": "Active return per unit active risk", "How to Read": "Higher is better vs benchmark"},
        {"Metric": "Beta", "Meaning": "Benchmark sensitivity", "How to Read": "1 means market-like; above 1 means high sensitivity"},
        {"Metric": "Appraisal Ratio", "Meaning": "Alpha per residual risk", "How to Read": "Active management efficiency"},
        {"Metric": "IC Decay", "Meaning": "Signal predictive quality over future lags", "How to Read": "Positive and persistent IC is preferable"},
    ])

# ============================================================
# MAIN APP
# ============================================================


def main():
    st.markdown(
        f"""
        <div class="qfa-hero">
            <div class="qfa-hero-eyebrow">Institutional Equity Strategy Lab</div>
            <h1>QFA Prime Equity Strategy Lab v5</h1>
            <div class="qfa-hero-subtitle">Custom 20-name equity universe • benchmark-relative analytics • risk attribution • alpha validation • HTML report export</div>
            <div class="qfa-signature">{html.escape(BRAND_SIGNATURE)}</div>
            <span class="qfa-version-chip">{html.escape(VERSION)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="qfa-exec-note">
        This platform uses Yahoo Finance data only and does not generate synthetic fallback price series. It is designed for daily aligned portfolio diagnostics, benchmark-relative analysis, institutional risk reporting and management-ready HTML output.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("QFA Controls")
        st.caption("Universe, benchmark, model and report configuration")
        if st.button("Clear Streamlit Cache"):
            st.cache_data.clear()
            st.success("Cache cleared. Rerun the app.")
        selected_tickers = st.multiselect("Investment Universe", options=DEFAULT_TICKERS, default=DEFAULT_TICKERS)
        benchmark_ticker = st.selectbox("Benchmark", options=list(BENCHMARK_REGISTRY.keys()), index=list(BENCHMARK_REGISTRY.keys()).index(DEFAULT_BENCHMARK), format_func=lambda x: f"{x} — {BENCHMARK_REGISTRY[x]['name']}")
        start_date = st.date_input("Start Date", value=DEFAULT_START)
        end_date = st.date_input("End Date", value=DEFAULT_END)
        rf = st.number_input("Risk-Free Rate", min_value=0.0, max_value=0.20, value=DEFAULT_RF, step=0.005, format="%.3f")
        min_valid_ratio = st.slider("Minimum Valid Data Ratio", 0.50, 1.00, DEFAULT_MIN_VALID_RATIO, 0.05)
        ffill_limit = st.slider("Forward-Fill Limit", 0, 10, DEFAULT_FFILL_LIMIT, 1)
        rolling_window = st.slider("Rolling Window", 21, 252, 63, 21)
        max_weight_floor = 1 / max(len(selected_tickers), 1)
        max_weight = st.slider("Max Single-Name Weight Cap", float(max_weight_floor), 0.80, max(float(max_weight_floor), 0.25), 0.01)
        alpha_tilt = st.slider("Composite Alpha Tilt Strength", 0.0, 1.0, 0.35, 0.05)
        alpha_rebalance = st.selectbox("Alpha Tilt Rebalance", ["M", "Q"], format_func=lambda x: "Monthly" if x == "M" else "Quarterly")
        st.subheader("Heavy Modules")
        enable_garch = st.checkbox("Enable GARCH Lab", value=False)
        enable_quantstats = st.checkbox("Enable QuantStats Export", value=False)
        enable_progress = st.checkbox("Show Progress Bar", value=True)
        run_button = st.button("Run QFA Equity Analysis", type="primary")

        st.subheader("Custom Weights")
        st.caption("Only applied to User Custom Weights strategy. Values are normalized automatically.")
        custom_weights: Dict[str, float] = {}
        default_w = 1.0 / max(len(selected_tickers), 1)
        for t in selected_tickers:
            custom_weights[t] = st.number_input(f"{t}", min_value=0.0, max_value=1.0, value=float(default_w), step=0.01, key=f"cw_{t}")

    if not selected_tickers:
        st.warning("Select at least two tickers.")
        return
    if len(selected_tickers) < 2:
        st.warning("At least two selected tickers are required for portfolio analysis.")
        return
    if not run_button:
        st.info("Configure the sidebar and click **Run QFA Equity Analysis**.")
        safe_df(universe_table(DEFAULT_TICKERS))
        return

    tracker = QFAProgressTracker(enable_progress)
    try:
        tracker.update(5, "Preparing universe", f"{len(selected_tickers)} tickers selected")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        universe_df = universe_table(selected_tickers)
        tracker.update(10, "Downloading equity prices", "Yahoo Finance adjusted close data")
        raw_prices, data_problems = download_yahoo_prices(tuple(selected_tickers), str(start_date), str(end_date + dt.timedelta(days=1)))
        tracker.update(22, "Cleaning and aligning price matrix")
        prices = prepare_price_matrix(raw_prices, min_valid_ratio, ffill_limit, allow_single=False)
        returns = prepare_returns(prices)
        actual_tickers = list(prices.columns)
        universe_df = universe_table(actual_tickers)
        tracker.update(30, "Downloading benchmark", benchmark_ticker)
        bench_raw, bench_problems = download_yahoo_prices((benchmark_ticker,), str(start_date), str(end_date + dt.timedelta(days=1)))
        bench_prices = prepare_price_matrix(bench_raw, min_valid_ratio=0.50, ffill_limit=ffill_limit, allow_single=True)
        bench_returns = prepare_returns(bench_prices)[benchmark_ticker]
        # Align benchmark and asset return matrix.
        aligned_panel = pd.concat([returns, bench_returns.rename("Benchmark")], axis=1).dropna()
        returns = aligned_panel[actual_tickers]
        bench_returns = aligned_panel["Benchmark"]
        prices = prices.reindex(returns.index).ffill().dropna(how="any")
        data_quality = data_quality_report(raw_prices, prices, returns)

        tracker.update(42, "Building strategy set")
        strategy_returns: Dict[str, pd.Series] = {}
        strategy_weights: Dict[str, Dict[str, float]] = {}
        ew_r, ew_w = equal_weight(returns)
        strategy_returns["Equal Weight"] = ew_r
        strategy_weights["Equal Weight"] = ew_w
        iv_r, iv_w = inverse_vol(returns)
        strategy_returns["Inverse Volatility"] = iv_r
        strategy_weights["Inverse Volatility"] = iv_w
        cw_r, cw_w = custom_weight_strategy(returns, custom_weights)
        strategy_returns["User Custom Weights"] = cw_r
        strategy_weights["User Custom Weights"] = cw_w
        opt_r, opt_w, opt_perf = optimize_strategies(prices, returns, rf, max_weight)
        strategy_returns.update(opt_r)
        strategy_weights.update(opt_w)

        tracker.update(52, "Building alpha signals")
        alpha_signals = build_alpha_signals(returns, prices)
        alpha_r, alpha_w, alpha_w_hist = composite_alpha_strategy(returns, alpha_signals, tilt_strength=alpha_tilt, max_weight=max_weight, rebalance_freq=alpha_rebalance)
        strategy_returns["Composite Alpha Tilt"] = alpha_r
        strategy_weights["Composite Alpha Tilt"] = alpha_w
        signal_latest = latest_signal_table(alpha_signals)
        ic_decay = information_coefficient_decay(alpha_signals, returns, max_lag=21)

        tracker.update(64, "Calculating benchmark-relative metrics")
        return_map = dict(strategy_returns)
        for t in actual_tickers:
            return_map[f"{t} Buy & Hold"] = returns[t].rename(f"{t} Buy & Hold")
        metrics = metrics_for_returns(return_map, bench_returns, rf)
        strategy_metrics = metrics[metrics["Strategy / Instrument"].isin(strategy_returns.keys())].copy()

        tracker.update(73, "Risk attribution and stress scenarios")
        risk_contrib = {name: variance_risk_contribution(returns, w) for name, w in strategy_weights.items()}
        tail_contrib = {name: tail_contribution(returns, w, level=0.95) for name, w in strategy_weights.items()}
        scenario_df = scenario_stress_table(strategy_returns, bench_returns, returns)

        tracker.update(82, "Building charts")
        chart_subset_names = [n for n in ["Equal Weight", "Inverse Volatility", "User Custom Weights", "Max Sharpe", "Min Volatility", "Composite Alpha Tilt"] if n in strategy_returns]
        chart_subset = {k: strategy_returns[k] for k in chart_subset_names}
        charts: Dict[str, go.Figure] = {
            "Cumulative Return Comparison": chart_cumulative_returns(chart_subset, bench_returns),
            "Drawdown Comparison": chart_drawdowns(chart_subset),
            "Portfolio Weights": chart_weights(strategy_weights),
            "Risk / Return Map": chart_risk_return(strategy_metrics),
            "Return Correlation Matrix": chart_correlation(returns),
            "Rolling Beta": chart_rolling_beta(strategy_returns, bench_returns, chart_subset_names[:4], rolling_window),
            "Rolling Tracking Error": chart_rolling_te(strategy_returns, bench_returns, chart_subset_names[:4], rolling_window),
            "IC Decay": chart_ic_decay(ic_decay),
            "Normalized Prices": chart_price_panel(prices, actual_tickers[:10]),
        }
        if "Equal Weight" in risk_contrib:
            charts["Equal Weight Risk Contribution"] = chart_risk_contribution(risk_contrib["Equal Weight"], "Equal Weight — Risk Contribution")
        if "Composite Alpha Tilt" in strategy_weights:
            charts["Composite Alpha Sector Exposure"] = chart_sector_exposure(sector_exposure_table(strategy_weights["Composite Alpha Tilt"]), "Composite Alpha Tilt — Sector Exposure")

        garch_rows = []
        if enable_garch:
            tracker.update(88, "Running optional GARCH module")
            for t in actual_tickers:
                res = run_garch_one(returns[t], t)
                garch_rows.append({k: v for k, v in res.items() if k != "Conditional Vol Series"})
        garch_df = pd.DataFrame(garch_rows)

        tracker.update(92, "Building HTML report and outputs")
        benchmark_name = BENCHMARK_REGISTRY.get(benchmark_ticker, {}).get("name", benchmark_ticker)
        html_report = build_full_html_report(
            title="QFA Prime Equity Strategy Lab v5",
            benchmark_name=benchmark_name,
            universe_df=universe_df,
            metrics=strategy_metrics,
            data_quality=data_quality,
            weights=strategy_weights,
            strategy_returns=strategy_returns,
            benchmark_returns=bench_returns,
            risk_contrib=risk_contrib,
            scenario_df=scenario_df,
            signal_latest=signal_latest,
            ic_decay=ic_decay,
            charts=charts,
        )
        files = write_outputs(
            OUTPUT_DIR,
            universe_df,
            strategy_metrics,
            data_quality,
            strategy_weights,
            strategy_returns,
            bench_returns,
            risk_contrib,
            tail_contrib,
            scenario_df,
            signal_latest,
            ic_decay,
            charts,
            html_report,
        )
        if enable_quantstats and QS_AVAILABLE:
            qs_dir = os.path.join(OUTPUT_DIR, "quantstats")
            os.makedirs(qs_dir, exist_ok=True)
            for name in chart_subset_names:
                path = os.path.join(qs_dir, f"quantstats_{name.replace(' ', '_')}.html")
                quantstats_html(strategy_returns[name], bench_returns, f"{name} vs {benchmark_name}", path)
            shutil.make_archive(OUTPUT_DIR, "zip", OUTPUT_DIR)
            files["ZIP Package"] = OUTPUT_DIR + ".zip"
        tracker.complete("All analytics, charts, tables, HTML and ZIP exports are ready.")

        # ============================================================
        # DISPLAY OUTPUTS
        # ============================================================
        best_row = strategy_metrics.dropna(subset=["Sharpe"]).sort_values("Sharpe", ascending=False).head(1)
        best_name = best_row["Strategy / Instrument"].iloc[0] if not best_row.empty else "N/A"
        best_ret = best_row["Annual Return"].iloc[0] if not best_row.empty else np.nan
        best_sharpe = best_row["Sharpe"].iloc[0] if not best_row.empty else np.nan
        best_dd = best_row["Max Drawdown"].iloc[0] if not best_row.empty else np.nan

        st.subheader("Executive Dashboard")
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi_card("Best Strategy", str(best_name), f"Sharpe {fmt_num(best_sharpe)}", tone_for_sharpe(best_sharpe))
        with c2: kpi_card("Best Annual Return", fmt_pct(best_ret), "Annualized", tone_for_return(best_ret))
        with c3: kpi_card("Best Strategy Max DD", fmt_pct(best_dd), "Worst drawdown", tone_for_drawdown(best_dd))
        with c4: kpi_card("Benchmark", benchmark_ticker, benchmark_name, "neutral")

        if data_problems or bench_problems:
            with st.expander("Yahoo Download Diagnostics"):
                for p in (data_problems + bench_problems)[:80]:
                    st.caption(p)

        tabs = st.tabs([
            "Executive Charts", "Strategy Metrics", "Risk Attribution", "Alpha Engine",
            "Scenarios", "Universe & Data Quality", "GARCH Lab", "Model Governance", "Exports"
        ])

        with tabs[0]:
            safe_chart(charts["Cumulative Return Comparison"])
            safe_chart(charts["Drawdown Comparison"])
            safe_chart(charts["Risk / Return Map"])
            safe_chart(charts["Portfolio Weights"])
            safe_chart(charts["Normalized Prices"])

        with tabs[1]:
            st.markdown("### Strategy Metrics")
            safe_df(strategy_metrics)
            st.markdown("### Optimization Diagnostics")
            safe_df(opt_perf)
            st.markdown("### Strategy Methodology")
            safe_df(strategy_notes_table())
            st.markdown("### Metric Dictionary")
            safe_df(metric_dictionary())

        with tabs[2]:
            st.markdown("### Asset-Level Risk Contribution")
            strat = st.selectbox("Risk Contribution Strategy", list(risk_contrib.keys()))
            safe_chart(chart_risk_contribution(risk_contrib[strat], f"{strat} — Volatility Risk Contribution"))
            safe_df(risk_contrib[strat])
            st.markdown("### Tail Contribution / CVaR Attribution")
            safe_df(tail_contrib[strat])
            st.markdown("### Sector Exposure")
            safe_chart(chart_sector_exposure(sector_exposure_table(strategy_weights[strat]), f"{strat} — Sector Exposure"))
            safe_df(sector_exposure_table(strategy_weights[strat]))

        with tabs[3]:
            st.markdown("### Latest Signal Scores")
            safe_df(signal_latest.sort_values(["Signal Family", "Score"], ascending=[True, False]) if not signal_latest.empty else signal_latest)
            safe_chart(charts["IC Decay"])
            st.markdown("### Information Coefficient Decay")
            safe_df(ic_decay)
            if not alpha_w_hist.empty:
                st.markdown("### Composite Alpha Tilt Weight History — Last 12 Rows")
                safe_df(alpha_w_hist.tail(12).reset_index())

        with tabs[4]:
            st.markdown("### Scenario Stress Testing")
            safe_df(scenario_df)
            if not scenario_df.empty:
                fig_scen = px.bar(scenario_df, x="Scenario", y="Cumulative Return", color="Strategy", barmode="group", color_discrete_sequence=QFA_SEQUENCE)
                fig_scen.update_layout(title="Scenario Cumulative Return by Strategy", yaxis_tickformat=".0%", height=620)
                safe_chart(fig_scen)

        with tabs[5]:
            st.markdown("### Universe Registry")
            safe_df(universe_df)
            st.markdown("### Data Quality Report")
            safe_df(data_quality)
            safe_chart(charts["Return Correlation Matrix"])

        with tabs[6]:
            st.markdown("### GARCH Volatility Lab")
            if enable_garch:
                safe_df(garch_df)
            else:
                st.info("Enable GARCH Lab in the sidebar and rerun the analysis. This is intentionally optional because it can be slow for 20 names.")

        with tabs[7]:
            st.markdown("### Model Governance")
            st.markdown(
                """
                - Data source: Yahoo Finance only; no synthetic or fallback price series are generated.
                - All portfolio and benchmark analytics use aligned daily returns.
                - Optimized portfolios are constrained by the selected max single-name weight cap.
                - PyPortfolioOpt results depend on historical return estimates and Ledoit-Wolf covariance assumptions.
                - Alpha signals are transparent rank-based models; IC decay should be reviewed before relying on alpha tilt outputs.
                - GARCH and QuantStats are optional heavy modules for deeper validation.
                - This dashboard is an analytical decision-support system, not investment advice.
                """
            )
            st.markdown("### Data Coverage")
            st.write(f"Aligned observations: **{len(returns):,}**")
            st.write(f"First date: **{returns.index.min().date()}**")
            st.write(f"Last date: **{returns.index.max().date()}**")

        with tabs[8]:
            st.markdown("### Download Outputs")
            html_path = files.get("QFA_Prime_Equity_Strategy_Lab_v5_Report.html")
            zip_path = files.get("ZIP Package")
            if html_path and os.path.exists(html_path):
                with open(html_path, "rb") as f:
                    st.download_button("Download Full Institutional HTML Report", f, file_name="QFA_Prime_Equity_Strategy_Lab_v5_Report.html", mime="text/html")
            if zip_path and os.path.exists(zip_path):
                with open(zip_path, "rb") as f:
                    st.download_button("Download Full Output ZIP Package", f, file_name="qfa_equity_strategy_lab_v5_output.zip", mime="application/zip")
            st.markdown("### Output Files")
            safe_df(pd.DataFrame([{"File": k, "Path": v} for k, v in files.items()]))

    except Exception as exc:
        st.error(f"QFA analysis failed: {exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()
