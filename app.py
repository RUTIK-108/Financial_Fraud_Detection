"""FraudGuard: Streamlit dashboard for the financial fraud detection model.

Runs the calibrated XGBoost pipeline and the SQLite store in-process, so the app deploys as a
single Streamlit service. Set FRAUD_API_URL to use the separate FastAPI backend (src/main.py)
instead.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import math
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="FraudGuard", page_icon=":material/policy:", layout="wide",
                   initial_sidebar_state="expanded")

PROJECT_DIR = Path(__file__).resolve().parent
API_URL = os.getenv("FRAUD_API_URL", "").rstrip("/")
FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
STATUSES = ["Pending", "Under Review", "Confirmed Fraud", "False Alarm"]
DEMO_SEED_ROWS = (225, 25)  # normal, fraud rows stored when a fresh database is empty
MAX_BATCH = 1000

# Palette: shared with FinDoc Intelligence (warm ledger paper, iron-gall ink, oxblood accent).
INK, INK2, MUTED, RULE, CARD = "#1F1B16", "#4A4238", "#7A6F61", "#D6CBB8", "#FBF8F2"
OX, OCHRE, OLIVE, PLUM = "#8A2D1F", "#9A6A12", "#56602A", "#6B3A57"
CLASS_COLORS = {"Normal": OLIVE, "Fraud alert": OX}
STATUS_COLORS = {"Pending": OCHRE, "Under Review": PLUM, "Confirmed Fraud": OX, "False Alarm": OLIVE}


# ================================================================ styling
def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg)


def _guilloche_svg() -> str:
    """Engraved, banknote-style interference waves for the masthead."""
    lines = []
    for k in range(16):
        pts = " ".join(
            f"{x},{60 + 30 * math.sin(x / 34 + k * 0.38) * math.cos(x / 160 - k * 0.21):.1f}"
            for x in range(0, 601, 5)
        )
        lines.append(f"<polyline points='{pts}'/>")
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 120' preserveAspectRatio='none'>"
            "<g fill='none' stroke='#8A2D1F' stroke-opacity='.20' stroke-width='.7'>"
            + "".join(lines) + "</g></svg>")


_GRAIN_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'>"
    "<filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/>"
    "<feColorMatrix values='0 0 0 0 .35  0 0 0 0 .28  0 0 0 0 .2  0 0 0 .07 0'/></filter>"
    "<rect width='100%' height='100%' filter='url(#n)'/></svg>"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --paper: #F4EFE6; --paper-2: #EBE4D6; --card: #FBF8F2;
  --ink: #1F1B16; --ink-2: #4A4238; --muted: #7A6F61; --rule: #D6CBB8;
  --ox: #8A2D1F; --ox-soft: rgba(138,45,31,.08); --ochre: #9A6A12; --olive: #56602A; --plum: #6B3A57;
  --serif: 'Newsreader', Georgia, serif; --sans: 'IBM Plex Sans', system-ui, sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, monospace;
}
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; max-width: 1180px;}

.stApp {font-family: var(--sans); color: var(--ink);
  background-color: var(--paper);
  background-image:
    url("GRAIN_URI"),
    repeating-linear-gradient(180deg, transparent 0 31px, rgba(122,111,97,.13) 31px 32px);
  background-attachment: fixed;
}
[data-testid="stMain"] {
  background-image: linear-gradient(90deg, transparent 38px, rgba(138,45,31,.28) 38px 39px,
                                    transparent 39px 42px, rgba(138,45,31,.28) 42px 43px, transparent 43px);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: var(--serif); font-weight: 600; color: var(--ink);
  letter-spacing: -.01em;}
code {font-family: var(--mono); background: var(--paper-2); color: var(--ox);}

[data-testid="stSidebar"] {background: var(--paper-2); border-right: 1px solid var(--rule);}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {background: var(--card);
  border-radius: 3px;}

.stButton button, .stDownloadButton button, .stFormSubmitButton button {border-radius: 3px;
  font-family: var(--sans); font-weight: 500; border: 1px solid var(--rule); background: var(--card);
  color: var(--ink);}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
  border-color: var(--ox); color: var(--ox);}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primaryFormSubmit"] {
  background: var(--ox); border-color: var(--ox); color: #FBF8F2;}
.stButton button[kind="primary"]:hover, .stFormSubmitButton button[kind="primaryFormSubmit"]:hover {
  background: #6F2318; color: #FBF8F2;}
[data-testid="stExpander"] details {border-radius: 3px; border-color: var(--rule); background: var(--card);}
[data-testid="stForm"] {border-radius: 3px; border-color: var(--rule); background: var(--card);}
[data-testid="stDataFrame"] {border: 1px solid var(--rule); border-radius: 3px;}
[data-testid="stFileUploaderDropzone"] {background: var(--card); border-radius: 3px;}
[data-testid="stSidebar"] [role="radiogroup"] label p {font-size: .92rem;}

.brand {font-family: var(--serif); font-size: 1.35rem; font-weight: 600; line-height: 1.1;
  border-bottom: 3px double var(--ink); padding-bottom: .45rem; margin-bottom: .6rem;}
.brand span {display: block; font-family: var(--mono); font-size: .62rem; font-weight: 400;
  letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-top: .3rem;}
.side-h {font-family: var(--mono); font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: .9rem 0 .4rem; border-bottom: 1px solid var(--rule); padding-bottom: .25rem;}
.status {font-family: var(--mono); font-size: .7rem; color: var(--muted); margin-bottom: .35rem;}
.dot {height: 7px; width: 7px; border-radius: 50%; display: inline-block; margin-right: .4rem;}
.dot.ok {background: var(--olive);} .dot.bad {background: var(--ox);}

.masthead {position: relative; padding: .2rem 0 1.1rem; margin-bottom: .2rem;
  border-bottom: 3px double var(--ink);
  background: url("GUILLOCHE_URI") right center / 52% 100% no-repeat;}
.kicker {font-family: var(--mono); font-size: .7rem; letter-spacing: .16em; text-transform: uppercase;
  color: var(--ox);}
.masthead h1 {font-size: 2.6rem; line-height: 1.05; margin: .35rem 0 .5rem; padding: 0; max-width: 18ch;}
.masthead p {margin: 0; color: var(--ink-2); font-size: 1rem; max-width: 60ch; line-height: 1.55;}
.stack {margin-top: .8rem; font-family: var(--mono); font-size: .7rem; color: var(--muted);
  letter-spacing: .04em;}
.stack b {color: var(--ink-2); font-weight: 500;}

.ticker {display: grid; grid-template-columns: repeat(var(--cols, 4), 1fr); border-bottom: 1px solid var(--ink);
  margin-bottom: 1.4rem;}
.ticker > div {padding: .7rem 1rem .75rem; border-left: 1px solid var(--rule); min-width: 0;}
.ticker > div:first-child {border-left: none; padding-left: 0;}
.ticker .label {font-family: var(--mono); font-size: .64rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted);}
.ticker .value {font-family: var(--serif); font-size: 1.9rem; font-weight: 600; color: var(--ink);
  line-height: 1.1; font-variant-numeric: tabular-nums; overflow-wrap: anywhere;}
.ticker .value.alert {color: var(--ox);}
.ticker .sub {font-family: var(--mono); font-size: .64rem; color: var(--muted); margin-top: .15rem;}

.section {margin: 1.6rem 0 .6rem; border-bottom: 1px solid var(--rule); padding-bottom: .3rem;}
.section h3 {font-size: 1.35rem; margin: .15rem 0 0; padding: 0;}
.note {font-family: var(--mono); font-size: .68rem; color: var(--muted); margin: .35rem 0 .8rem;
  letter-spacing: .02em;}

.verdict {border: 1px solid var(--rule); border-left: 4px solid var(--olive); background: var(--card);
  border-radius: 2px; padding: 1rem 1.2rem; margin: .4rem 0 1rem;}
.verdict.fraud {border-left-color: var(--ox); background: linear-gradient(90deg, var(--ox-soft), var(--card) 60%);}
.verdict .kicker {color: var(--olive);}
.verdict.fraud .kicker {color: var(--ox);}
.verdict h3 {font-size: 1.6rem; margin: .2rem 0 .25rem; padding: 0;}
.verdict p {margin: 0; color: var(--ink-2); font-size: .92rem;}

.chips {display: flex; gap: .4rem; flex-wrap: wrap; margin: .3rem 0 .8rem;}
.chip {font-size: .76rem; padding: .2rem .55rem; border-radius: 2px; color: var(--ink-2);
  background: var(--card); border: 1px solid var(--rule);}
.chip b {font-family: var(--mono); color: var(--ox); margin-right: .35rem; font-weight: 500;}

.colophon {margin-top: 2.5rem; padding-top: .7rem; border-top: 3px double var(--ink);
  font-family: var(--mono); font-size: .66rem; color: var(--muted); letter-spacing: .04em;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem;}
</style>
""".replace("GRAIN_URI", _svg_uri(_GRAIN_SVG)).replace("GUILLOCHE_URI", _svg_uri(_guilloche_svg()))


# ================================================================ backends
class LocalBackend:
    """Calls the prediction pipeline and SQLite store directly (single-process deployment)."""

    label = "In-process"

    def __init__(self) -> None:
        from src import database, predictor
        self.db, self.predictor = database, predictor
        database.initialize_database()
        predictor.load_model()

    def health(self) -> dict:
        self.predictor.load_model()
        with self.db.get_connection() as conn:
            conn.execute("SELECT 1").fetchone()
        return {"status": "healthy"}

    def model_info(self) -> dict:
        return self.predictor.get_model_info()

    def dashboard(self) -> dict:
        return self.db.get_dashboard_summary()

    def transactions(self, limit=100, offset=0, predicted_class=None) -> list[dict]:
        return self.db.get_transactions(limit=limit, offset=offset, predicted_class=predicted_class)

    def alerts(self, limit=100) -> list[dict]:
        return self.db.get_fraud_alerts(limit=limit)

    def investigations(self) -> list[dict]:
        return self.db.get_investigation_statistics()

    def daily(self) -> list[dict]:
        return self.db.get_daily_statistics()

    def stored_metrics(self) -> dict:
        return self.db.get_model_statistics()

    def update_investigation(self, prediction_id: int, status: str, notes: str) -> dict:
        return self.db.update_investigation(prediction_id, status, notes)

    def predict_batch(self, payloads: list[dict]) -> dict:
        features = [{k: v for k, v in p.items() if k != "actual_class"} for p in payloads]
        predictions = self.predictor.predict_batch(features)
        results = []
        for feats, pred, payload in zip(features, predictions, payloads):
            stored = self.db.save_transaction_prediction(
                features=feats, fraud_probability=pred["fraud_probability"], threshold=pred["threshold"],
                model_name=pred["model_name"], actual_class=payload.get("actual_class"),
            )
            results.append({**pred, **stored})
        total = len(results)
        fraud = sum(r["predicted_class"] for r in results)
        return {"total_transactions": total, "normal_transactions": total - fraud, "fraud_alerts": fraud,
                "fraud_alert_rate": fraud / total * 100 if total else 0.0, "results": results}

    def predict(self, payload: dict) -> dict:
        return self.predict_batch([payload])["results"][0]


class ApiBackend:
    """Talks to the FastAPI service in src/main.py over HTTP."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.label = f"API · {base_url}"

    def _call(self, endpoint, method="GET", payload=None, params=None, timeout=60):
        import requests
        try:
            resp = requests.request(method, f"{self.base_url}{endpoint}", json=payload, params=params,
                                    timeout=timeout)
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"Cannot reach the FastAPI backend at {self.base_url}: {exc}") from exc
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise RuntimeError(f"API error {resp.status_code}: {detail}")
        return resp.json()

    def health(self):
        return self._call("/health", timeout=5)

    def model_info(self):
        return self._call("/model/info")

    def dashboard(self):
        return self._call("/dashboard")

    def transactions(self, limit=100, offset=0, predicted_class=None):
        params = {"limit": limit, "offset": offset}
        if predicted_class is not None:
            params["predicted_class"] = predicted_class
        return self._call("/transactions", params=params)["transactions"]

    def alerts(self, limit=100):
        return self._call("/alerts", params={"limit": limit})["alerts"]

    def investigations(self):
        return self._call("/investigations")["investigations"]

    def daily(self):
        return self._call("/analytics/daily")["daily_statistics"]

    def stored_metrics(self):
        return self._call("/analytics/model")

    def update_investigation(self, prediction_id, status, notes):
        return self._call(f"/investigations/{prediction_id}", method="PATCH",
                          payload={"status": status, "notes": notes})

    def predict_batch(self, payloads):
        return self._call("/predict/batch", method="POST", payload={"transactions": payloads}, timeout=300)

    def predict(self, payload):
        return self._call("/predict", method="POST", payload=payload)


@st.cache_resource(show_spinner="Loading the fraud model and database...")
def get_backend():
    return ApiBackend(API_URL) if API_URL else LocalBackend()


# ================================================================ data helpers
@st.cache_data(show_spinner="Loading benchmark transactions...")
def load_demo_dataset() -> pd.DataFrame:
    """Full benchmark CSV when present locally, otherwise the bundled 5,000-row sample."""
    for name in ("creditcard.csv", "credit.csv", "demo_transactions.csv"):
        path = PROJECT_DIR / "data" / name
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("No transaction data found in data/ (expected demo_transactions.csv).")


def prepare_payloads(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        raise ValueError("The transaction dataset is empty.")
    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    X = df[FEATURE_NAMES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Transaction features contain missing or infinite values.")
    if (X["Amount"] < 0).any() or (X["Time"] < 0).any():
        raise ValueError("Amount and Time cannot be negative.")
    payloads = [{f: float(v) for f, v in zip(FEATURE_NAMES, row)} for row in X.itertuples(index=False)]

    label_col = "Class" if "Class" in df.columns else "actual_class" if "actual_class" in df.columns else None
    if label_col:
        for record, label in zip(payloads, df[label_col]):
            if pd.isna(label):
                record["actual_class"] = None
            elif float(label) in (0, 1):
                record["actual_class"] = int(label)
            else:
                raise ValueError("Class labels must be 0 or 1.")
    return payloads


def demo_sample(n_normal: int, n_fraud: int, seed: int = 42) -> pd.DataFrame:
    df = load_demo_dataset()
    normal = df[df["Class"] == 0].sample(n=n_normal, random_state=seed)
    fraud = df[df["Class"] == 1].sample(n=n_fraud, random_state=seed)
    return pd.concat([normal, fraud]).sample(frac=1, random_state=seed).reset_index(drop=True)


@st.cache_resource(show_spinner="Seeding the demo ledger...")
def seed_if_empty(_backend) -> int:
    """A fresh deployment starts with an empty database: store a small labelled demo batch."""
    if not isinstance(_backend, LocalBackend) or _backend.dashboard()["total_transactions"] > 0:
        return 0
    return _backend.predict_batch(prepare_payloads(demo_sample(*DEMO_SEED_ROWS)))["total_transactions"]


# ================================================================ UI helpers
def esc(value) -> str:
    return html.escape(str(value), quote=False).replace("$", "&#36;")


def masthead(kicker: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="masthead"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{text}</p>'
        '<div class="stack"><b>Calibrated XGBoost</b> · Cost-optimised threshold · SQLite case ledger · '
        'Streamlit</div></div>',
        unsafe_allow_html=True,
    )


def ticker(cells: list[tuple], cols: int | None = None) -> None:
    """cells: (label, value[, sub][, alert])."""
    parts = []
    for cell in cells:
        label, value = cell[0], cell[1]
        sub = cell[2] if len(cell) > 2 else ""
        alert = " alert" if len(cell) > 3 and cell[3] else ""
        parts.append(f'<div><div class="label">{esc(label)}</div><div class="value{alert}">{esc(value)}</div>'
                     + (f'<div class="sub">{esc(sub)}</div>' if sub else "") + "</div>")
    st.markdown(f'<div class="ticker" style="--cols:{cols or len(cells)}">{"".join(parts)}</div>',
                unsafe_allow_html=True)


def section(kicker: str, title: str) -> None:
    st.markdown(f'<div class="section"><div class="kicker">{kicker}</div><h3>{title}</h3></div>',
                unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{esc(text)}</div>', unsafe_allow_html=True)


def style_chart(fig: go.Figure, height: int = 340, title: str | None = None, left: int = 64) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=17, color=INK), x=0,
                   xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD, height=height,
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=INK2, size=12),
        # Explicit margins: Plotly measures labels before the web fonts load and would clip them.
        margin=dict(l=left, r=16, t=56 if title else 15, b=56),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    title=None),
        hoverlabel=dict(bgcolor=CARD, bordercolor=RULE, font=dict(color=INK, family="IBM Plex Mono, monospace")),
    )
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=MUTED, title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=MUTED, title_font=dict(size=11, color=MUTED))
    return fig


def show_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def records_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    if "predicted_class" in df:
        df["prediction"] = df["predicted_class"].map({0: "Normal", 1: "Fraud alert"})
    if "fraud_probability" in df:
        df["risk_pct"] = df["fraud_probability"] * 100
    if "actual_class" in df:
        df["actual"] = df["actual_class"].map({0: "Normal", 1: "Fraud"})
    return df


TABLE_COLUMNS = {
    "prediction_id": st.column_config.NumberColumn("ID", format="#%d"),
    "prediction": st.column_config.TextColumn("Prediction"),
    "risk_pct": st.column_config.NumberColumn("Fraud risk", format="%.4f%%"),
    "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
    "actual": st.column_config.TextColumn("Actual label"),
    "status": st.column_config.TextColumn("Case status"),
    "investigation_status": st.column_config.TextColumn("Case status"),
    "notes": st.column_config.TextColumn("Notes"),
    "transaction_time": st.column_config.NumberColumn("Time (s)", format="%d"),
    "predicted_at": st.column_config.TextColumn("Scored at"),
    "transaction_id": st.column_config.TextColumn("Transaction"),
}


def show_table(df: pd.DataFrame, height: int | None = None) -> None:
    if df.empty:
        st.info("No records yet.", icon=":material/inbox:")
        return
    cols = [c for c in TABLE_COLUMNS if c in df.columns]
    st.dataframe(df[cols], hide_index=True, width="stretch", column_config=TABLE_COLUMNS,
                 height=height or "auto")


def csv_button(df: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=filename,
                       mime="text/csv", key=key, icon=":material/download:")


def money(x: float) -> str:
    return f"{x:,.2f}"


# ================================================================ pages
def overview_page(api) -> None:
    masthead("Transaction monitoring · Case review · Risk analytics", "Fraud Intelligence Overview",
             "Every transaction scored by the model is stored in the ledger. Flagged ones open a review "
             "case for an analyst. A flag is a recommendation to review, not proof of fraud.")
    s = api.dashboard()
    ticker([
        ("Transactions scored", f"{s['total_transactions']:,}"),
        ("Fraud alerts", f"{s['fraud_alerts']:,}", f"{s['fraud_alert_rate']:.2f}% alert rate", True),
        ("Flagged amount", money(s["flagged_amount"]), f"of {money(s['total_amount'])} total"),
        ("Open cases", f"{s['pending_investigations']:,}", "pending + under review"),
    ])

    left, right = st.columns(2, gap="large")
    with left:
        if s["total_transactions"]:
            dist = pd.DataFrame({"Class": ["Normal", "Fraud alert"],
                                 "Count": [s["normal_transactions"], s["fraud_alerts"]]})
            fig = px.pie(dist, names="Class", values="Count", hole=0.68, color="Class",
                         color_discrete_map=CLASS_COLORS)
            fig.update_traces(textinfo="value", textfont=dict(family="IBM Plex Mono", color=CARD),
                              marker=dict(line=dict(color=CARD, width=2)))
            show_chart(style_chart(fig, title="Prediction mix"))
        else:
            st.info("No predictions stored yet.")
    with right:
        inv = pd.DataFrame(api.investigations())
        if not inv.empty:
            fig = px.bar(inv, x="status", y="total_cases", color="status", color_discrete_map=STATUS_COLORS,
                         labels={"status": "", "total_cases": "Cases"})
            fig.update_layout(showlegend=False)
            show_chart(style_chart(fig, title="Case status"))
        else:
            st.info("No review cases yet.")

    section("Ledger", "Most recent transactions")
    show_table(records_frame(api.transactions(limit=10)))
    section("Priority", "Highest-risk alerts")
    show_table(records_frame(api.alerts(limit=5)))


def single_prediction_page(api) -> None:
    masthead("Score one transaction", "Single Transaction Check",
             "Pick a labelled transaction from the benchmark dataset or enter the 30 features by hand. The "
             "result is stored in the ledger, and a flag opens a review case.")

    source = st.segmented_control("Transaction source", ["Dataset sample", "Manual input"],
                                  default="Dataset sample", label_visibility="collapsed")
    payload, submitted = None, False

    if source == "Manual input":
        st.caption("V1–V28 are anonymised PCA components of the benchmark dataset; ordinary card details "
                   "can't be converted into them.")
        with st.form("manual_transaction_form", border=True):
            payload = {}
            c1, c2 = st.columns(2)
            payload["Time"] = c1.number_input("Time (seconds since first transaction)", min_value=0.0, value=0.0)
            payload["Amount"] = c2.number_input("Amount", min_value=0.0, value=100.0)
            cols = st.columns(4)
            for i in range(1, 29):
                payload[f"V{i}"] = cols[(i - 1) % 4].number_input(f"V{i}", value=0.0, format="%.6f",
                                                                  key=f"manual_v{i}")
            payload["actual_class"] = None
            submitted = st.form_submit_button("Score transaction", type="primary", icon=":material/policy:")
    else:
        df = load_demo_dataset()
        c1, c2 = st.columns([2, 1])
        kind = c1.radio("Sample category", ["Normal transaction", "Fraudulent transaction"], horizontal=True)
        target = 0 if kind.startswith("Normal") else 1
        samples = df[df["Class"] == target]
        position = c2.number_input(f"Sample index (0–{len(samples) - 1})", min_value=0,
                                   max_value=len(samples) - 1, value=0, step=1)
        sample = samples.iloc[[int(position)]]
        payload = prepare_payloads(sample)[0]
        ticker([("Amount", money(payload["Amount"])), ("Elapsed time", f"{payload['Time']:,.0f} s"),
                ("Actual label", "Fraud" if target else "Normal", "", bool(target))], cols=3)
        with st.expander("All 30 input features", icon=":material/table_rows:"):
            st.dataframe(sample[FEATURE_NAMES], hide_index=True, width="stretch")
        submitted = st.button("Score transaction", type="primary", icon=":material/policy:")

    if submitted:
        with st.spinner("Scoring transaction..."):
            st.session_state["single_result"] = api.predict(payload)

    result = st.session_state.get("single_result")
    if not result:
        return

    prob, threshold, flagged = result["fraud_probability"], result["threshold"], result["predicted_class"] == 1
    section("Result", f"Prediction #{result['prediction_id']}")
    if flagged:
        st.markdown('<div class="verdict fraud"><div class="kicker">Fraud alert</div><h3>Manual review '
                    'recommended</h3><p>The estimated fraud probability is above the cost-optimised threshold. '
                    'A pending review case has been opened.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict"><div class="kicker">Cleared</div><h3>Not flagged</h3><p>The estimated '
                    'fraud probability is below the decision threshold.</p></div>', unsafe_allow_html=True)
    ticker([("Fraud probability", f"{prob * 100:.4f}%", "", flagged),
            ("Decision threshold", f"{threshold * 100:.4f}%"),
            ("Risk vs threshold", f"{prob / threshold:,.1f}×" if threshold else "n/a")], cols=3)

    # Probabilities span many orders of magnitude, so plot them on a log axis.
    floor = 1e-6
    fig = go.Figure(go.Bar(x=[max(prob, floor)], y=["Fraud probability"], orientation="h", width=0.45,
                           marker_color=OX if flagged else OLIVE,
                           hovertemplate="%{x:.6%}<extra></extra>"))
    fig.add_vline(x=threshold, line=dict(color=OCHRE, width=3, dash="dot"),
                  annotation_text=f"threshold {threshold:.4%}", annotation_position="top",
                  annotation_font=dict(family="IBM Plex Mono", size=11, color=OCHRE))
    fig.update_xaxes(type="log", range=[math.log10(floor), 0], tickformat=".4~%", title="log scale")
    fig.update_yaxes(showticklabels=False)
    show_chart(style_chart(fig, height=200, left=16))
    note("Probabilities are calibrated with sigmoid scaling. The low threshold reflects the hypothetical "
         "cost of a missed fraud (5,000) versus a false alarm (100).")
    with st.expander("Raw prediction record", icon=":material/data_object:"):
        st.json(result)


def batch_prediction_page(api) -> None:
    masthead("Score a file", "Batch Transaction Analysis",
             f"Upload a CSV with the columns Time, V1–V28 and Amount (Class is optional). Up to "
             f"{MAX_BATCH:,} rows are scored and stored per run.")

    c1, c2, c3 = st.columns(3)
    c1.download_button("CSV template", pd.DataFrame(columns=FEATURE_NAMES + ["Class"]).to_csv(index=False),
                       file_name="transaction_template.csv", mime="text/csv", width="stretch",
                       icon=":material/description:")
    c2.download_button("100 sample transactions", demo_sample(90, 10).to_csv(index=False),
                       file_name="sample_transactions.csv", mime="text/csv", width="stretch",
                       icon=":material/download:")
    use_sample = c3.button("Score the 100-row sample", width="stretch", icon=":material/play_arrow:")

    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif use_sample:
        df = demo_sample(90, 10)

    if df is not None:
        ticker([("Rows", f"{len(df):,}"), ("Columns", len(df.columns)),
                ("Labelled", "Yes" if "Class" in df.columns else "No")], cols=3)
        with st.expander("Preview (first 10 rows)", icon=":material/table_rows:"):
            st.dataframe(df.head(10), hide_index=True, width="stretch")
        if len(df) > MAX_BATCH:
            st.error(f"At most {MAX_BATCH:,} rows per run; this file has {len(df):,}.")
            return
        if use_sample or st.button("Run batch scoring", type="primary", icon=":material/policy:"):
            payloads = prepare_payloads(df)
            with st.spinner(f"Scoring {len(payloads):,} transactions..."):
                result = api.predict_batch(payloads)
            preds = pd.DataFrame(result["results"])[["prediction_id", "fraud_probability", "predicted_class",
                                                    "prediction", "threshold"]]
            st.session_state["batch_result"] = result
            st.session_state["batch_output"] = pd.concat([df.reset_index(drop=True), preds], axis=1)

    if "batch_result" not in st.session_state:
        return
    result, output = st.session_state["batch_result"], st.session_state["batch_output"]
    section("Result", "Latest batch in this session")
    ticker([("Processed", f"{result['total_transactions']:,}"), ("Normal", f"{result['normal_transactions']:,}"),
            ("Fraud alerts", f"{result['fraud_alerts']:,}", "", True),
            ("Alert rate", f"{result['fraud_alert_rate']:.2f}%")])

    left, right = st.columns([1, 2], gap="large")
    with left:
        mix = pd.DataFrame({"Class": ["Normal", "Fraud alert"],
                            "Count": [result["normal_transactions"], result["fraud_alerts"]]})
        fig = px.pie(mix, names="Class", values="Count", hole=0.68, color="Class",
                     color_discrete_map=CLASS_COLORS)
        fig.update_traces(textinfo="value", textfont=dict(family="IBM Plex Mono", color=CARD))
        show_chart(style_chart(fig, title="Batch mix"))
    with right:
        if "Class" in output.columns:
            cm = pd.crosstab(output["Class"].map({0: "Actual normal", 1: "Actual fraud"}),
                             output["prediction"].map({"Normal": "Predicted normal", "Fraud": "Predicted fraud"}))
            st.markdown("**Against the labels in this file**")
            st.dataframe(cm, width="stretch")
            note("Demo samples can include rows used in training, so this is not an independent test.")
    show = output.copy()
    show["risk_pct"] = show["fraud_probability"] * 100
    st.dataframe(show, hide_index=True, width="stretch", height=360,
                 column_config={"risk_pct": st.column_config.NumberColumn("Fraud risk", format="%.4f%%")})
    csv_button(output, "batch_fraud_predictions.csv", "batch_download")


def history_page(api) -> None:
    masthead("Ledger", "Transaction History", "Browse, filter and export every stored prediction.")
    c1, c2, c3 = st.columns(3)
    cls = c1.selectbox("Classification", ["All", "Normal", "Fraud alert"])
    limit = c2.selectbox("Rows per page", [20, 50, 100, 500, 1000], index=2)
    page_no = c3.number_input("Page", min_value=1, value=1, step=1)
    predicted_class = {"All": None, "Normal": 0, "Fraud alert": 1}[cls]
    df = records_frame(api.transactions(limit=limit, offset=(int(page_no) - 1) * limit,
                                        predicted_class=predicted_class))
    if df.empty:
        st.info("No matching transactions.")
        return
    search = st.text_input("Search by transaction or prediction ID", placeholder="e.g. 412 or 3f9c...")
    if search:
        df = df[df["transaction_id"].astype(str).str.contains(search, case=False, regex=False)
                | df["prediction_id"].astype(str).str.contains(search, regex=False)]
    note(f"Showing {len(df):,} rows")
    show_table(df, height=520)
    csv_button(df, "transaction_history.csv", "history_download")


def alerts_page(api) -> None:
    masthead("Flagged transactions", "Fraud Alert Monitoring",
             "All transactions above the decision threshold, ranked by estimated fraud probability.")
    alerts = records_frame(api.alerts(limit=1000))
    if alerts.empty:
        st.success("No fraud alerts.", icon=":material/verified:")
        return
    ticker([("Alerts", f"{len(alerts):,}", "", True), ("Flagged amount", money(alerts["amount"].sum())),
            ("Mean fraud probability", f"{alerts['fraud_probability'].mean() * 100:.2f}%"),
            ("Confirmed fraud", f"{(alerts['status'] == 'Confirmed Fraud').sum():,}")])

    c1, c2 = st.columns([1, 2])
    min_risk = c1.slider("Minimum fraud probability (%)", 0.0, 100.0, 0.0, 0.1)
    statuses = c2.multiselect("Case status", STATUSES, default=sorted(alerts["status"].unique()))
    filtered = alerts[(alerts["risk_pct"] >= min_risk) & alerts["status"].isin(statuses)]

    if not filtered.empty:
        top = filtered.head(15).copy()
        top["Prediction"] = "#" + top["prediction_id"].astype(str)
        fig = px.bar(top, x="Prediction", y="amount", color="risk_pct",
                     color_continuous_scale=[[0, OCHRE], [1, OX]],
                     labels={"amount": "Amount", "risk_pct": "Risk %", "Prediction": ""})
        fig.update_layout(coloraxis_colorbar=dict(thickness=10, title=dict(text="Risk %", font=dict(size=11))))
        show_chart(style_chart(fig, title="Top 15 alerts by probability: amount at stake"))
    section("Queue", "Flagged transactions")
    show_table(filtered, height=480)
    csv_button(filtered, "fraud_alerts.csv", "alerts_download")


def investigations_page(api) -> None:
    masthead("Case review", "Investigation Desk",
             "Every fraud alert opens a case. Record the analyst's decision and notes here.")
    counts = {r["status"]: r["total_cases"] for r in api.investigations()}
    ticker([(s, f"{counts.get(s, 0):,}", "", s == "Confirmed Fraud") for s in STATUSES])

    alerts = api.alerts(limit=1000)
    if not alerts:
        st.info("No cases to review.")
        return
    by_id = {a["prediction_id"]: a for a in alerts}

    if msg := st.session_state.pop("investigation_message", None):
        st.success(msg, icon=":material/check_circle:")

    left, right = st.columns([1, 1], gap="large")
    with left:
        pid = st.selectbox("Case", list(by_id),
                           format_func=lambda v: f"#{v} · {by_id[v]['status']} · "
                                                 f"{by_id[v]['fraud_probability'] * 100:.2f}% risk")
        case = by_id[pid]
        actual = {0: "Normal", 1: "Fraud"}.get(case.get("actual_class"), "Unlabelled")
        st.markdown(
            '<div class="chips">'
            f'<span class="chip"><b>AMT</b>{money(case["amount"])}</span>'
            f'<span class="chip"><b>RISK</b>{case["fraud_probability"] * 100:.4f}%</span>'
            f'<span class="chip"><b>LABEL</b>{actual}</span>'
            f'<span class="chip"><b>STATUS</b>{esc(case["status"])}</span>'
            f'<span class="chip"><b>SCORED</b>{esc(case["predicted_at"])}</span></div>',
            unsafe_allow_html=True)
    with right, st.form(f"investigation_form_{pid}"):
        status = st.selectbox("Update status", STATUSES, index=STATUSES.index(case["status"]))
        notes = st.text_area("Analyst notes", value=case.get("notes") or "", max_chars=1000)
        if st.form_submit_button("Save case", type="primary", icon=":material/save:"):
            api.update_investigation(pid, status, notes)
            st.session_state["investigation_message"] = f"Case #{pid} updated to {status}."
            st.rerun()

    section("Register", "All cases")
    show_table(records_frame(alerts), height=420)


def model_page(api) -> None:
    info = api.model_info()
    m = info.get("test_metrics", {})
    masthead("Held-out test set", "Model Performance",
             f"{esc(info['model_name'])}, calibrated with {esc(info.get('calibration_method') or 'n/a')} scaling "
             f"over {info['number_of_features']} features. Threshold {info['threshold']:.4%}, chosen on "
             "validation data to minimise 100 × FP + 5,000 × FN.")

    def pct(key):
        return f"{float(m[key]) * 100:.2f}%" if key in m else "n/a"

    ticker([("Precision", pct("Precision")), ("Recall", pct("Recall")), ("F1 score", pct("F1_Score"))], cols=3)
    ticker([("ROC-AUC", pct("ROC_AUC")), ("Avg precision", pct("Average_Precision")),
            ("Accuracy", pct("Accuracy"), "inflated by 99.8% normal class")], cols=3)

    left, right = st.columns(2, gap="large")
    with left:
        if all(k in m for k in ("TN", "FP", "FN", "TP")):
            z = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]
            fig = go.Figure(go.Heatmap(
                z=[[0.15, 1], [1, 0.6]], x=["Predicted normal", "Predicted fraud"],
                y=["Actual normal", "Actual fraud"], text=[[f"{v:,}" for v in row] for row in z],
                texttemplate="%{text}", textfont=dict(family="Newsreader, serif", size=26, color=INK),
                colorscale=[[0, CARD], [0.6, "#E5C9B6"], [1, "#D9A894"]], showscale=False, hoverinfo="skip",
                xgap=3, ygap=3))
            fig.update_yaxes(autorange="reversed")
            show_chart(style_chart(fig, title="Confusion matrix (test set)", left=110))
            if "Total_Cost" in m:
                note(f"Total hypothetical cost on test: {m['Total_Cost']:,} = 100 × {m['FP']} FP + "
                     f"5,000 × {m['FN']} FN")
    with right:
        perf = pd.DataFrame([{"Metric": label, "Score": float(m[k])} for label, k in [
            ("Precision", "Precision"), ("Recall", "Recall"), ("F1", "F1_Score"), ("ROC-AUC", "ROC_AUC"),
            ("Avg precision", "Average_Precision")] if k in m])
        if not perf.empty:
            fig = px.bar(perf, x="Score", y="Metric", orientation="h", range_x=[0, 1], text="Score",
                         color_discrete_sequence=[OX])
            fig.update_traces(texttemplate="%{text:.3f}", textposition="inside",
                              textfont=dict(family="IBM Plex Mono", color=CARD))
            fig.update_yaxes(categoryorder="total ascending", title=None)
            show_chart(style_chart(fig, title="Test metrics", left=110))

    comparison = PROJECT_DIR / "reports" / "all_models_comparison.csv"
    if comparison.exists():
        section("Experiments", "All nine model configurations (validation, threshold 0.5)")
        st.dataframe(pd.read_csv(comparison), hide_index=True, width="stretch")

    section("Tuning", "Optimised hyperparameters")
    params = pd.DataFrame([{"Parameter": k.replace("model__", ""), "Value": str(v)}
                           for k, v in info.get("best_parameters", {}).items()])
    st.dataframe(params, hide_index=True, width="stretch")

    section("Live ledger", "Performance on stored labelled records")
    sm = api.stored_metrics()
    ticker([("Labelled records", f"{sm['labelled_transactions']:,}"), ("Precision", f"{sm['precision']:.2%}"),
            ("Recall", f"{sm['recall']:.2%}"), ("F1 score", f"{sm['f1_score']:.2%}")])
    note("Computed from labelled transactions in the database. Demo rows can overlap the training data, so "
         "these figures are not a substitute for the test metrics above.")


def analytics_page(api) -> None:
    masthead("Risk analytics", "Fraud Analytics",
             "Prediction activity, risk distributions and amounts across the stored ledger.")
    s = api.dashboard()
    ticker([("Total amount", money(s["total_amount"])), ("Flagged amount", money(s["flagged_amount"]), "", True),
            ("Mean fraud probability", f"{s['average_fraud_probability'] * 100:.4f}%")], cols=3)

    daily = pd.DataFrame(api.daily())
    if not daily.empty:
        long = daily.melt(id_vars="date", value_vars=["normal_predictions", "fraud_alerts"], var_name="Class",
                          value_name="Predictions")
        long["Class"] = long["Class"].map({"normal_predictions": "Normal", "fraud_alerts": "Fraud alert"})
        fig = px.bar(long, x="date", y="Predictions", color="Class", color_discrete_map=CLASS_COLORS,
                     labels={"date": ""})
        fig.update_xaxes(type="category")
        show_chart(style_chart(fig, title="Predictions per day"))
        note("Dates are when predictions were made, not the original transaction dates.")

    df = records_frame(api.transactions(limit=1000))
    if df.empty:
        st.info("Score some transactions to populate the analytics.")
        return
    left, right = st.columns(2, gap="large")
    with left:
        df["log_risk"] = np.log10(df["fraud_probability"].clip(lower=1e-7))
        fig = px.histogram(df, x="log_risk", color="prediction", nbins=40, color_discrete_map=CLASS_COLORS,
                           labels={"log_risk": "log₁₀ fraud probability", "prediction": ""}, barmode="overlay",
                           opacity=0.85)
        thr = df["threshold"].iloc[0]
        fig.add_vline(x=math.log10(thr), line=dict(color=OCHRE, width=2, dash="dot"))
        fig.update_yaxes(title="Transactions")
        show_chart(style_chart(fig, title="Risk distribution"))
    with right:
        fig = px.scatter(df, x="amount", y="fraud_probability", color="prediction", log_y=True,
                         color_discrete_map=CLASS_COLORS, hover_data=["prediction_id"],
                         labels={"amount": "Amount", "fraud_probability": "Fraud probability", "prediction": ""})
        fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color=CARD)))
        show_chart(style_chart(fig, title="Amount vs risk"))
    note(f"Charts use the latest {len(df):,} stored predictions.")

    section("Amounts", "By predicted class")
    summary = df.groupby("prediction", as_index=False).agg(
        Transactions=("amount", "count"), Total=("amount", "sum"), Mean=("amount", "mean"), Max=("amount", "max"))
    st.dataframe(summary.rename(columns={"prediction": "Prediction"}).round(2), hide_index=True, width="stretch")
    csv_button(df.drop(columns=["log_risk"]), "fraud_analytics.csv", "analytics_download")


PAGES = {
    "Overview": overview_page,
    "Single check": single_prediction_page,
    "Batch scoring": batch_prediction_page,
    "Transaction history": history_page,
    "Fraud alerts": alerts_page,
    "Investigations": investigations_page,
    "Model performance": model_page,
    "Analytics": analytics_page,
}


# ================================================================ app
st.markdown(CSS, unsafe_allow_html=True)

backend, backend_error = None, None
try:
    backend = get_backend()
    backend.health()
    seeded = seed_if_empty(backend)
except Exception as exc:  # show setup problems in the UI rather than as a stack trace
    backend_error = exc

with st.sidebar:
    st.markdown('<div class="brand">FraudGuard<span>Fraud review desk</span></div>', unsafe_allow_html=True)
    if backend_error is None:
        st.markdown(f'<div class="status"><span class="dot ok"></span>Model loaded · '
                    f'<code>XGBoost</code></div><div class="status"><span class="dot ok"></span>'
                    f'Ledger connected · {esc(backend.label)}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status"><span class="dot bad"></span>Backend unavailable</div>',
                    unsafe_allow_html=True)

    st.markdown('<div class="side-h">Desk</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")

    st.divider()
    if st.button("Refresh", icon=":material/refresh:", width="stretch"):
        st.rerun()
    st.markdown('<div class="side-h">About</div>', unsafe_allow_html=True)
    st.caption("Educational prototype trained on the public Credit Card Fraud Detection benchmark "
               "(284,807 transactions, 0.17% fraud). Not a production banking service.")

if backend_error is not None:
    masthead("Setup", "Backend unavailable", "The model or database could not be loaded.")
    st.error(str(backend_error), icon=":material/error:")
    if API_URL:
        st.code(r".\.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000",
                language="powershell")
    st.stop()

try:
    PAGES[page](backend)
except Exception as exc:
    st.error(f"Something went wrong: {exc}", icon=":material/error:")

st.markdown('<div class="colophon"><span>FraudGuard · Machine-learning fraud detection</span>'
            '<span>XGBoost · scikit-learn · SQLite · FastAPI · Streamlit</span></div>', unsafe_allow_html=True)
