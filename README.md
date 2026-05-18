# QFA Prime Equity Strategy Lab v5

Institutional Streamlit equity strategy analytics platform for the custom 20-name investment universe.

## Main file

```bash
streamlit run app.py
```

## Universe

The built-in universe uses Yahoo Finance-compatible tickers while preserving user/display symbols in the report:

ADI, AMAT, AMZN, AVGO, BABA, BMY, GOOGL, IXC, JPM, LLY, LRCX, META, MSFT, MU, NVDA, NXPI, ON, ORCL, REGN, ZS.

## Core features

- Yahoo Finance only; no synthetic fallback data.
- Daily adjusted-close data preparation.
- Benchmark-relative analytics against ^GSPC and other selectable benchmarks.
- Equal Weight, User Custom Weights, Inverse Volatility, Max Sharpe, Min Volatility, Composite Alpha Tilt.
- PyPortfolioOpt optimization with Ledoit-Wolf covariance when available.
- VaR / CVaR 95% and 99%, Cornish-Fisher VaR / CVaR.
- Tracking Error, Information Ratio, alpha, beta, rolling beta, Kalman beta.
- Risk contribution by ticker and sector.
- Alpha engine, signal validation and IC decay.
- Optional GARCH and QuantStats modules.
- Institutional HTML report, CSV exports and ZIP package.

## Streamlit Cloud deployment

1. Upload these files to GitHub:
   - `app.py`
   - `requirements.txt`
   - `.gitignore`
   - `README.md`
   - optional: `packages.txt`
2. In Streamlit Cloud, choose the repository and set the main file path to:

```text
app.py
```

## Render deployment

Use this start command:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

## Colab execution

```python
!pip install -r requirements.txt -q
!streamlit run app.py --server.port 8501
```

For public Colab access, use pyngrok or localtunnel.

## Notes

The app downloads live Yahoo Finance data. Yahoo throttling can occur. If that happens, reduce the selected universe, clear cache from the sidebar, or retry later.
