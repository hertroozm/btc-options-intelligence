
import time
import re
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

API = "https://www.deribit.com/api/v2"

st.set_page_config(page_title="BTC Options Intelligence", page_icon="₿", layout="wide")

@st.cache_data(ttl=60, show_spinner=False)
def api_get(method, params):
    url = f"{API}/{method}"
    last_error = None
    max_attempts = 5
    attempts_used = 0
    for attempt in range(max_attempts):
        attempts_used = attempt + 1
        try:
            r = requests.get(url, params=params, timeout=20,
                             headers={"User-Agent": "BTC-Options-Intelligence/1.0"})
            if r.status_code == 403:
                last_error = requests.HTTPError("HTTP 403 Forbidden", response=r)
                break  # Access-denied responses are not transient; do not retry.
            if r.status_code == 429:
                last_error = requests.HTTPError("HTTP 429 Too Many Requests", response=r)
                if attempt < max_attempts - 1:
                    time.sleep(min(2 ** (attempt + 1), 20))
                    continue
                break
            r.raise_for_status()
            data = r.json()
            if data.get("error"):
                raise RuntimeError(f"Deribit JSON-RPC error: {data['error']}")
            return data["result"]
        except requests.HTTPError as e:
            last_error = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500:
                break  # Do not retry permanent client errors.
            if attempt < max_attempts - 1:
                time.sleep(min(1.5 * (attempt + 1), 8))
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = e
            if attempt < max_attempts - 1:
                time.sleep(min(1.5 * (attempt + 1), 8))
        except Exception as e:
            last_error = e
            if attempt < max_attempts - 1:
                time.sleep(min(1.5 * (attempt + 1), 8))

    error_type = type(last_error).__name__ if last_error is not None else "UnknownError"
    response = getattr(last_error, "response", None)
    status = getattr(response, "status_code", None)
    response_text = ""
    if response is not None:
        try:
            response_text = (response.text or "")[:500].replace("\\n", " ").replace("\\r", " ")
        except Exception:
            response_text = "[response body unavailable]"
    detail = str(last_error) if last_error is not None else "No exception object was captured"
    raise RuntimeError(
        f"Deribit API request failed ({method}); attempts={attempts_used}; "
        f"error_type={error_type}; http_status={status}; "
        f"message={detail}; response_body={response_text or '[empty or unavailable]'}"
    )

def classify_ticker_error(error):
    """Return a stable category, HTTP status, and exception type."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    message = str(error)
    status_match = re.search(r"http_status=(\d+)", message)
    if status is None and status_match:
        status = int(status_match.group(1))

    type_match = re.search(r"error_type=([^;]+)", message)
    error_type = type_match.group(1) if type_match else type(error).__name__

    if status == 403:
        category = "HTTP 403 - Forbidden"
    elif status == 429:
        category = "HTTP 429 - Rate limited"
    elif status is not None:
        category = f"HTTP {status} - API response"
    elif "Timeout" in error_type or "timed out" in message.lower():
        category = "Network - Timeout"
    elif "Connection" in error_type:
        category = "Network - Connection error"
    elif "Request" in error_type:
        category = "Network - Request error"
    elif "JSONDecode" in error_type:
        category = "API response - Invalid JSON"
    elif "RuntimeError" in error_type:
        category = "Deribit API - Application error"
    else:
        category = "Other - Unexpected error"

    return category, status, error_type


def fetch_ticker(name):
    result = api_get("public/ticker", {"instrument_name": name})
    greeks = result.get("greeks") or {}
    return {
        "instrument_name": name,
        "delta": greeks.get("delta"),
        "gamma": greeks.get("gamma"),
        "vega": greeks.get("vega"),
        "theta": greeks.get("theta"),
        "oi_ticker": result.get("open_interest"),
        "underlying": result.get("underlying_price"),
        "mark_iv_ticker": result.get("mark_iv"),
        "timestamp": result.get("timestamp"),
    }

@st.cache_data(ttl=60, show_spinner=False)
def load_market(max_contracts, expiry_days, band_pct):
    instruments = api_get("public/get_instruments",
                           {"currency": "BTC", "kind": "option", "expired": "false"})
    summaries = api_get("public/get_book_summary_by_currency",
                        {"currency": "BTC", "kind": "option"})
    inst = pd.DataFrame(instruments)
    summ = pd.DataFrame(summaries)
    if inst.empty or summ.empty:
        raise RuntimeError("Deribit returned an empty instrument or summary dataset.")

    inst = inst[inst["is_active"] == True].copy()
    cols = [c for c in ["instrument_name", "open_interest", "mark_iv",
                         "underlying_price", "volume", "volume_usd",
                         "bid_price", "ask_price"] if c in summ.columns]
    df = inst.merge(summ[cols], on="instrument_name", how="inner",
                    suffixes=("", "_summary"))
    now_ms = int(time.time() * 1000)
    df["days_to_expiry"] = (pd.to_numeric(df["expiration_timestamp"]) - now_ms) / 86400000
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["oi_summary"] = pd.to_numeric(df["open_interest"], errors="coerce")
    spot = pd.to_numeric(df["underlying_price"], errors="coerce").median()
    if not np.isfinite(spot):
        raise RuntimeError("Could not determine BTC reference price.")

    band = band_pct / 100
    chosen = df[
        (df["days_to_expiry"] > 0) &
        (df["days_to_expiry"] <= expiry_days) &
        (df["strike"] >= spot * (1-band)) &
        (df["strike"] <= spot * (1+band))
    ].copy()

    # Prioritize contracts near spot, nearer expiries, and with positive OI.
    chosen["priority"] = (
        np.log1p(chosen["oi_summary"].clip(lower=0)) * 0.25
        - np.abs(chosen["strike"] / spot - 1) * 8
        - chosen["days_to_expiry"] / max(expiry_days, 1)
    )
    chosen = chosen.sort_values("priority", ascending=False).head(max_contracts)
    names = chosen["instrument_name"].tolist()

    rows, errors = [], []
    # Keep concurrency deliberately low to reduce 429 risk.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(fetch_ticker, n): n for n in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                rows.append(future.result())
            except Exception as e:
                error_category, http_status, error_type = classify_ticker_error(e)
                errors.append({
                    "instrument_name": name,
                    "error_category": error_category,
                    "error_type": error_type,
                    "http_status": http_status,
                    "error": str(e)
                })

    tickers = pd.DataFrame(rows)
    if tickers.empty:
        raise RuntimeError("No ticker records were retrieved.")
    out = chosen.merge(tickers, on="instrument_name", how="inner")
    out["oi"] = pd.to_numeric(out["oi_ticker"], errors="coerce")
    # Summary OI is a fallback only if ticker OI is missing, not if it is zero.
    out["oi"] = out["oi"].where(out["oi"].notna(),
                                pd.to_numeric(out["oi_summary"], errors="coerce"))
    out["spot"] = pd.to_numeric(out["underlying"], errors="coerce")
    out["spot"] = out["spot"].fillna(spot)
    out["gamma"] = pd.to_numeric(out["gamma"], errors="coerce")
    out["delta"] = pd.to_numeric(out["delta"], errors="coerce")
    out["iv"] = pd.to_numeric(out["mark_iv_ticker"], errors="coerce")
    out["iv"] = out["iv"].fillna(pd.to_numeric(out["mark_iv"], errors="coerce"))
    out["option_type"] = out["instrument_name"].str[-1]
    out["expiry"] = out["instrument_name"].str.extract(r"BTC-(\d{1,2}[A-Z]{3}\d{2})-")
    # Deribit BTC inverse-option OI is expressed in BTC (underlying units).
    # Do not multiply by contract_size again: that would double-count size.
    # contract_size is retained as an instrument-specification quality check.
    out["contract_size"] = pd.to_numeric(out["contract_size"], errors="coerce")
    out["gex_1pct_usd"] = (
        out["gamma"] * out["oi"] * (out["spot"] ** 2) * 0.01
    )
    out["timestamp_utc"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
    valid = out[
        (out["oi"] > 0) & out["gamma"].notna() & out["spot"].notna() &
        out["gex_1pct_usd"].notna() & (out["gex_1pct_usd"] >= 0)
    ].copy()
    return out, valid, spot, pd.DataFrame(errors), len(names), len(tickers), len(inst), len(summ)

st.title("₿ BTC Options Intelligence")
st.caption("Deribit public options data · Snapshot analytics · 24–72h research dashboard")

with st.sidebar:
    st.header("Analysis settings")
    max_contracts = st.slider("Maximum contracts for Greeks", 50, 500, 260, 10)
    expiry_days = st.slider("Maximum days to expiry", 3, 45, 14)
    band_pct = st.slider("Strike band around spot (%)", 10, 50, 30, 5)
    st.caption("Data refresh cache: 60 seconds")
    run = st.button("🔄 Fetch data & analyse", type="primary", use_container_width=True)
    st.divider()
    st.caption("No API key required. Public Deribit endpoints are used.")

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if run:
    st.cache_data.clear()
    with st.spinner("Fetching Deribit instruments, market summaries and option Greeks..."):
        try:
            st.session_state.analysis = load_market(max_contracts, expiry_days, band_pct)
        except Exception as e:
            st.error(str(e))

if st.session_state.analysis is None:
    st.info("برای شروع، تنظیمات را در ستون کناری انتخاب کنید و روی «Fetch data & analyse» بزنید.")
    st.markdown("""
    **این نسخه چه چیزی نشان می‌دهد؟**
    - Open Interest و نسبت Put/Call
    - Gross Gamma Exposure و تمرکز Strikeها
    - توزیع GEX بر اساس سررسید
    - Implied Volatility و مقایسه Call/Put
    - کیفیت و پوشش داده‌ها

    توجه: احتمال‌های صعود/نزول/خنثی تا زمان ساخت دیتاست تاریخی و اعتبارسنجی خارج از نمونه نمایش داده نمی‌شوند.
    """)
    st.stop()

raw, valid, spot, errors, n_selected, n_ticker_success, n_inst, n_summ = st.session_state.analysis
if valid.empty:
    st.error("No valid contracts with positive OI and Gamma in this snapshot.")
    st.stop()

call_oi = raw.loc[raw.option_type == "C", "oi"].sum()
put_oi = raw.loc[raw.option_type == "P", "oi"].sum()
pc = put_oi / call_oi if call_oi else np.nan
gross_gex = valid["gex_1pct_usd"].sum()
coverage = n_ticker_success / max(n_selected, 1) * 100
snapshot_start = valid["timestamp_utc"].min()
snapshot_end = valid["timestamp_utc"].max()

c1,c2,c3,c4 = st.columns(4)
c1.metric("BTC reference", f"${spot:,.0f}")
c2.metric("Gross GEX (USD / 1% move, est.)", f"${gross_gex/1e6:,.2f}M")
c3.metric("Put / Call OI", f"{pc:.3f}" if np.isfinite(pc) else "N/A")
c4.metric("Ticker coverage", f"{coverage:.1f}%")

st.caption(f"Snapshot UTC: {snapshot_start:%Y-%m-%d %H:%M:%S} → {snapshot_end:%H:%M:%S} · "
           f"Selected: {n_selected} · Successful tickers: {n_ticker_success} · "
           f"Valid GEX contracts: {len(valid)} · Active instruments: {n_inst}")
st.info("Important: Deribit public open-interest data is delayed by approximately 8 hours; ticker timestamps do not represent OI freshness.")

gex_strike = valid.pivot_table(index="strike", columns="option_type",
                               values="gex_1pct_usd", aggfunc="sum", fill_value=0)
for col in ["C","P"]:
    if col not in gex_strike.columns:
        gex_strike[col] = 0.0
gex_strike["total"] = gex_strike["C"] + gex_strike["P"]
top_strikes = gex_strike.sort_values("total", ascending=False).head(20).sort_index()

gex_expiry = valid.groupby("expiry")["gex_1pct_usd"].sum().sort_values(ascending=False)
gex_expiry_share = (gex_expiry / gex_expiry.sum() * 100).rename("Share (%)")

oi_strike = raw.pivot_table(index="strike", columns="option_type",
                            values="oi", aggfunc="sum", fill_value=0)
for col in ["C","P"]:
    if col not in oi_strike.columns:
        oi_strike[col] = 0.0
oi_strike["Total"] = oi_strike["C"] + oi_strike["P"]

tab1,tab2,tab3,tab4 = st.tabs(["Gamma exposure", "Open interest", "Volatility", "Data quality"])

with tab1:
    st.subheader("Gross GEX by strike and option type")
    fig = px.bar(top_strikes.reset_index(), x="strike", y=["C","P"],
                 barmode="stack", labels={"value":"Gross GEX (USD per 1% move; estimate)",
                 "strike":"Strike (USD)", "variable":"Option type"})
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Top GEX concentrations")
    top = valid.groupby(["strike","option_type"])["gex_1pct_usd"].sum().unstack(fill_value=0)
    top["Total"] = top.sum(axis=1)
    st.dataframe(top.sort_values("Total", ascending=False).head(20).round(2),
                 use_container_width=True)
    st.subheader("Gross GEX by expiry")
    st.plotly_chart(px.bar(gex_expiry_share.reset_index(), x="expiry", y="Share (%)"),
                    use_container_width=True)
    st.dataframe(gex_expiry_share.to_frame().round(2), use_container_width=True)

with tab2:
    st.subheader("Open interest by strike")
    st.plotly_chart(px.bar(oi_strike.reset_index(), x="strike", y=["C","P"],
                           barmode="stack", labels={"value":"Open interest",
                           "strike":"Strike (USD)", "variable":"Option type"}),
                    use_container_width=True)
    st.metric("Call OI", f"{call_oi:,.2f}")
    st.metric("Put OI", f"{put_oi:,.2f}")
    st.dataframe(oi_strike.sort_values("Total", ascending=False).head(25).round(2),
                 use_container_width=True)

with tab3:
    st.subheader("Implied volatility")
    iv = raw.dropna(subset=["iv"]).copy()
    if not iv.empty:
        iv_summary = iv.groupby("option_type")["iv"].agg(["count","median","mean"])
        st.dataframe(iv_summary.round(2), use_container_width=True)
        fig_iv = px.scatter(iv, x="strike", y="iv", color="option_type",
                            hover_data=["instrument_name","expiry"],
                            labels={"iv":"Mark IV (%)","strike":"Strike (USD)"})
        st.plotly_chart(fig_iv, use_container_width=True)
        st.caption("Deribit mark_iv is expressed in percentage points (e.g. 70 means 70% IV).")
    else:
        st.warning("No valid IV records in this snapshot.")

with tab4:
    st.subheader("Snapshot quality")
    quality = pd.DataFrame({
        "Metric":["Active instruments","Market summary records","Selected contracts",
                  "Successful ticker records","Ticker errors","Ticker coverage",
                  "Contracts with positive OI and valid Gamma/GEX",
                  "Contracts missing contract size","Open-interest data delay","Snapshot start UTC","Snapshot end UTC"],
        "Value":[n_inst,n_summ,n_selected,n_ticker_success,len(errors),f"{coverage:.1f}%",
                 len(valid),int(raw["contract_size"].isna().sum()),"Approximately 8 hours",
                 str(snapshot_start),str(snapshot_end)]
    })
    st.dataframe(quality, use_container_width=True, hide_index=True)
    if not errors.empty:
        st.warning("Some ticker requests failed. Categories below distinguish access/rate-limit responses from network failures.")
        error_counts = (errors["error_category"].value_counts()
                        .rename_axis("Error category").reset_index(name="Count"))
        st.dataframe(error_counts, use_container_width=True, hide_index=True)
        st.dataframe(errors.head(50), use_container_width=True, hide_index=True)
    st.subheader("Export")
    st.download_button("Download analysed contracts (CSV)",
                       raw.to_csv(index=False).encode("utf-8"),
                       file_name="btc_options_snapshot.csv", mime="text/csv")
    st.download_button("Download valid GEX contracts (CSV)",
                       valid.to_csv(index=False).encode("utf-8"),
                       file_name="btc_options_gex.csv", mime="text/csv")

st.divider()
st.subheader("Interpretation guardrails")
st.warning("""
Gross GEX is an estimate based on Gamma × OI(BTC) × Spot² × 1%.
Deribit BTC inverse-option OI is expressed in BTC; contract_size is retained
as instrument metadata and is not multiplied again. The displayed estimate
is USD exposure for a 1% underlying move. It does not identify whether
dealers are net long or short gamma. Deribit's public OI is delayed by 8 hours. Put/Call OI
does not independently establish market direction. This dashboard analyses a
selected contract subset; it is not necessarily the full options chain.
No calibrated bullish/bearish/neutral probabilities are produced in this version.
""")
