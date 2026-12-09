"""Streamlit dashboard: a guided, plain-English view of the AI CI/CD Failure Predictor.

Pages: Overview (what the system does + live status of every pipeline step), Predict (risk + SHAP reasons),
Models (comparison, SHAP importance, registry), Monitoring, Data drift, Feedback loop, Glossary.
A sidebar switch adds a "What this means" explanation under every chart and number.

    API_URL=http://localhost:8010 streamlit run dashboard/app.py
"""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402

ROOT = Path(os.environ.get("CICD_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
API = os.environ.get("API_URL", "http://localhost:8000")
DB = Path(os.environ.get("PREDICTION_DB", ROOT / "data/monitoring/predictions.db"))
REPORTS = ROOT / "reports"
EXAMPLES = ROOT / "docs/results"          # committed example results, used when no local runs exist yet
PROD = ROOT / "models/production"

st.set_page_config(page_title="CI/CD Failure Predictor", page_icon="🔮", layout="wide")
ui.setup()

MODEL_NAMES = {"baseline_recent_fail_rate": "Simple rule (no ML)", "logistic_regression": "Logistic regression",
               "random_forest": "Random forest", "xgboost": "XGBoost", "lightgbm": "LightGBM"}


# ---------------------------------------------------------------- data access
def api(method, path, quiet=False, timeout=30, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        if not quiet:
            st.error(f"Could not reach the API ({API}{path}): {e}")
        return None


def read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def decisions() -> tuple[pd.DataFrame, bool]:
    """Promotion decisions; falls back to the committed example results. Returns (frame, is_example)."""
    d = read_jsonl(REPORTS / "decisions.jsonl")
    return (d, False) if len(d) else (read_jsonl(EXAMPLES / "decisions.jsonl"), True)


def loop_reports() -> tuple[list[dict], bool]:
    """Feedback-loop run reports, oldest first; falls back to the committed examples."""
    local = REPORTS / "feedback_loop"
    files = [p for p in local.glob("*.json")] if local.exists() else []
    example = not files
    if example:
        files = [p for p in EXAMPLES.glob("*.json")]
    reps = [r for r in (read_json(p) for p in files) if r.get("batch")]
    return sorted(reps, key=lambda r: r.get("started_at", "")), example


def prediction_log(limit=5000) -> pd.DataFrame:
    rows = api("GET", f"/monitoring/recent?limit={limit}", quiet=True)
    if rows is not None:
        return pd.DataFrame(rows)
    if DB.exists():        # API unreachable: read the local log directly
        with sqlite3.connect(DB) as c:
            return pd.read_sql_query("SELECT id, ts, repo, model_version, probability, predicted, latency_ms, actual "
                                     f"FROM predictions ORDER BY id DESC LIMIT {int(limit)}", c)
    return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def importance(version):
    return api("GET", "/model/importance", quiet=True, timeout=120)


def pct(x, d=0):
    return f"{x:.{d}%}" if isinstance(x, int | float) else "n/a"


def friendly_reason(r: str) -> str:
    return (r.replace("data drift", "the incoming data looks different from the training data")
             .replace("performance drop", "the live model got worse")
             .replace("label shift", "the share of failing runs changed"))


# ---------------------------------------------------------------- sidebar
health = api("GET", "/health", quiet=True) or {}
model = api("GET", "/model", quiet=True) if health.get("model_loaded") else None
summ = api("GET", "/monitoring/summary", quiet=True) or {}

with st.sidebar:
    st.markdown("## 🔮 CI/CD Failure Predictor")
    st.caption("Warns developers *before* a pipeline run fails, and explains why.")
    page = st.radio("Go to", ["🏠 Overview", "🔮 Predict a run", "🏆 Models", "📈 Live monitoring",
                              "🌊 Data drift", "🔁 Feedback loop", "📖 Glossary"], label_visibility="collapsed")
    st.toggle("💡 Explain everything in plain English", value=True, key="explain_mode",
              help="Adds a short 'What this means' box under every chart and number.")
    st.divider()
    api_ok = health.get("status") == "ok"
    st.markdown(ui.badge("API online" if api_ok else "API offline", "good" if api_ok else "bad")
                + (ui.badge(f"Model v{model.get('registry_version')}", "info") if model else ""),
                unsafe_allow_html=True)
    if model:
        st.caption(f"Live model: **{MODEL_NAMES.get(model['model_name'], model['model_name'])}**, "
                   f"trained {str(model.get('trained_at', ''))[:10]}")
    if not api_ok:
        st.caption(f"Start it with `make api` (expected at {API}).")


# ---------------------------------------------------------------- pages
def page_overview():
    val = read_json(REPORTS / "validation.json")
    n_runs = f"{val['rows']:,} real" if val.get("rows") else "real"
    st.markdown("<div class='hero'><h1>Will this pipeline run fail?</h1><p>Every push to a repository starts an "
                "automated CI/CD pipeline (build, tests, deploy). About 1 in 10 runs fails, and each failure blocks "
                f"the team. This system learns from {n_runs} GitHub Actions runs and predicts the risk of failure "
                "<b>before the run starts</b>, explains the reasons, and keeps itself up to date.</p></div>",
                unsafe_allow_html=True)

    m = (model or {}).get("metrics", {})
    c = st.columns(4)
    with c[0]:
        ui.card("Live model", MODEL_NAMES.get((model or {}).get("model_name"), "not loaded"),
                f"version {(model or {}).get('registry_version', '-')}", "info" if model else "bad")
    with c[1]:
        ui.card("Failures caught", pct(m.get("recall")), "of failing runs get a warning (recall)",
                ui.level_for(m.get("recall", 0), 0.45, 0.3))
    with c[2]:
        ui.card("Warnings that are right", pct(m.get("precision")), "of warnings were real failures (precision)",
                ui.level_for(m.get("precision", 0), 0.5, 0.3))
    with c[3]:
        ui.card("Predictions served", f"{summ.get('n_predictions', 0):,}",
                f"{summ.get('n_labeled', 0):,} with a known outcome", "info")
    if m:
        ui.explain(f"Out of every 100 runs that really fail, the model warns about <b>{m['recall'] * 100:.0f}</b> of "
                   f"them in advance. When it raises a warning, it is right <b>{m['precision'] * 100:.0f}%</b> of the "
                   f"time. Guessing at random would be right only about {m.get('base_rate', 0.1) * 100:.0f}% of the "
                   "time, because that is how often runs fail.")

    st.markdown("### How it works, step by step")
    st.caption("Each box is one stage of the system. The colour shows its current state.")
    comp = pd.read_csv(REPORTS / "model_comparison.csv") if (REPORTS / "model_comparison.csv").exists() else None
    dec, dec_example = decisions()
    reps, rep_example = loop_reports()
    last_dec = dec.iloc[-1] if len(dec) else None
    last_rep = reps[-1] if reps else None
    p95 = summ.get("latency_p95_ms")
    steps = [
        {"icon": "📥", "name": "Data", "level": "good" if val else "idle",
         "detail": f"{val.get('rows', 0):,} real runs from {val.get('repos', '?')} repos" if val else "not built"},
        {"icon": "🧪", "name": "Validation", "level": "good" if val else "idle",
         "detail": "schema + quality checks passed" if val else "-"},
        {"icon": "🧠", "name": "Training", "level": "good" if comp is not None else "idle",
         "detail": f"{len(comp)} models compared" if comp is not None else "not trained"},
        {"icon": "🚦", "name": "Quality gate",
         "level": ("good" if last_dec["decision"] == "promoted" else "warn") if last_dec is not None else "idle",
         "detail": (f"last: {last_dec['decision']} ({ui.esc(last_dec['reason'])})"
                    + (" <i>(example)</i>" if dec_example else "")) if last_dec is not None else "-"},
        {"icon": "🌐", "name": "API", "level": "good" if api_ok else "bad",
         "detail": f"online, model v{(model or {}).get('registry_version')}" if api_ok else "offline"},
        {"icon": "📈", "name": "Monitoring",
         "level": ui.level_for(p95, 50, 200, higher_is_better=False) if p95 is not None else "idle",
         "detail": f"{summ.get('n_predictions', 0):,} predictions, p95 {p95:.0f} ms" if p95 is not None
         else "no traffic yet"},
        {"icon": "🌊", "name": "Drift check",
         "level": ("bad" if last_rep.get("drift", {}).get("dataset_drift") else "good") if last_rep else "idle",
         "detail": (f"{last_rep['batch']}: " + ("drift found" if last_rep.get("drift", {}).get("dataset_drift")
                                                 else "no drift")
                    + (" <i>(example)</i>" if rep_example else "")) if last_rep else "no batch checked yet"},
        {"icon": "🔁", "name": "Retrain loop", "level": "good" if last_rep else "idle",
         "detail": (ui.esc(last_rep.get("action", "-")).split(";")[0]
                    + (" <i>(example)</i>" if rep_example else "")) if last_rep else "waiting for new data"},
    ]
    st.markdown("**① Building the model**")
    ui.flow(steps[:4])
    st.markdown("**② Running in production**")
    ui.flow(steps[4:])
    ui.explain("Real run data is collected and checked for errors, then several models are trained and compared. "
               "The best one only goes live if it passes the quality gate. The API serves predictions, every "
               "prediction is logged and monitored, and when new data arrives the system checks whether the world "
               "has changed (drift). If it has, it retrains and the new model must pass the gate again before it "
               "replaces the old one. Green = healthy, amber = attention, red = problem, grey = not run yet.")

    st.markdown("### The feedback loop")
    st.graphviz_chart("""
digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica",
  fillcolor="#eff6ff", color="#2563eb"]; edge [color="#6b7280"];
  new [label="New runs\\narrive"]; val [label="Validate\\ndata"]; chk [label="Check drift +\\nlive accuracy"];
  keep [label="Keep current\\nmodel", fillcolor="#dcfce7", color="#16a34a"];
  re [label="Retrain\\ncandidate"]; gate [label="Quality\\ngate", shape=diamond, fillcolor="#fef3c7", color="#d97706"];
  prom [label="Promote\\n(new model live)", fillcolor="#dcfce7", color="#16a34a"];
  rej [label="Reject + quarantine\\nbad batch", fillcolor="#fee2e2", color="#dc2626"];
  stop [label="Stop: bad data", fillcolor="#fee2e2", color="#dc2626"];
  new -> val; val -> stop [label="fails"]; val -> chk [label="ok"]; chk -> keep [label="all fine"];
  chk -> re [label="drift or drop"]; re -> gate; gate -> prom [label="pass"]; gate -> rej [label="fail"];
  prom -> new [style=dashed, label="serve + collect outcomes"]; keep -> new [style=dashed]; }""")

    with st.expander("🧭 Guided tour: how to demo this in 5 minutes", expanded=False):
        st.markdown("""
1. **Predict a run** → pick the *Risky* example and press Predict. Show the gauge and the **Why** chart:
   each bar is one reason (SHAP), red pushes the risk up, green pushes it down.
2. Pick the *Safe* example and compare: same model, different reasons, low risk.
3. **Models** → the ML models are compared with a simple rule that uses no ML. Then *What the model relies on*
   shows which inputs matter most overall.
4. **Live monitoring** → run `make traffic` first. Show latency, error rate and live accuracy badges.
5. **Feedback loop** → run the *drifted* batch: drift is detected, a new model is trained, it passes the gate and
   goes live. Then run *noisy labels*: the new model is worse, so the gate **rejects** it.
""")


SCENARIOS = {
    "🟢 Safe: small docs fix by an experienced maintainer": dict(
        repo="numpy/numpy", workflow="46901657", actor="rgommers", event="push", default_branch=True, attempt=1,
        msg="DOC: fix typo in the installation guide", add=6, dele=2, files=1,
        day=date(2026, 3, 4), hour=10),
    "🔴 Risky: big late-night change to a workflow that keeps failing": dict(
        repo="pallets/flask", workflow="3605901", actor="new-contributor", event="pull_request",
        default_branch=False, attempt=1, msg="wip refactor build config", add=1800, dele=950, files=42,
        day=date(2026, 3, 6), hour=23),
    "🔴 Re-run of a workflow stuck in a failure streak": dict(
        repo="denoland/deno", workflow="10388885", actor="lucacasonato", event="push", default_branch=True,
        attempt=2, msg="fix flaky test", add=40, dele=12, files=3, day=date(2026, 3, 3), hour=15),
    "⚪ Unknown repository (no history)": dict(
        repo="my-org/new-service", workflow="ci", actor="new-contributor", event="push", default_branch=True,
        attempt=1, msg="bump dependencies", add=250, dele=40, files=6, day=date(2026, 3, 4), hour=14),
}


def page_predict():
    st.markdown("## 🔮 Will this pipeline run fail?")
    st.caption("Describe a run (or pick an example) and the model predicts the risk before it starts, then explains why.")
    ui.explain("The model only uses information that is known <i>before</i> the run starts: the size of the change, "
               "when it was pushed, the commit message, and the past record of this workflow and this author. It "
               "looks up that history itself from the repository and workflow names.")
    choice = st.selectbox("Start from an example", list(SCENARIOS))
    s = SCENARIOS[choice]
    with st.form("predict"):
        a, b, c = st.columns(3)
        repo = a.text_input("Repository", s["repo"], key=f"repo{choice}")
        workflow = a.text_input("Workflow id", s["workflow"], key=f"wf{choice}",
                                help="GitHub Actions workflow id. History is looked up per repository + workflow.")
        actor = a.text_input("Author (GitHub user)", s["actor"], key=f"actor{choice}")
        event = b.selectbox("What triggered it", ["push", "pull_request", "schedule", "workflow_dispatch"],
                            index=["push", "pull_request", "schedule", "workflow_dispatch"].index(s["event"]),
                            key=f"ev{choice}")
        default_branch = b.checkbox("On the main branch", s["default_branch"], key=f"db{choice}")
        attempt = b.number_input("Attempt number (2+ = re-run)", 1, 10, s["attempt"], key=f"at{choice}")
        day = b.date_input("Date", s["day"], key=f"day{choice}")
        hour = b.slider("Hour of day", 0, 23, s["hour"], key=f"hr{choice}")
        msg = c.text_input("Commit message", s["msg"], key=f"msg{choice}")
        additions = c.number_input("Lines added", 0, 10**6, s["add"], key=f"add{choice}")
        deletions = c.number_input("Lines deleted", 0, 10**6, s["dele"], key=f"del{choice}")
        files = c.number_input("Files changed", 1, 10**4, s["files"], key=f"files{choice}")
        go = st.form_submit_button("🔮 Predict", type="primary")
    if not go:
        return
    created = datetime.combine(day, time(hour=hour), tzinfo=timezone.utc).isoformat()
    req = {"repo": repo, "workflow": workflow, "event": event, "is_default_branch": default_branch, "actor": actor,
           "run_attempt": int(attempt), "commit_message": msg, "additions": int(additions),
           "deletions": int(deletions), "files_changed": int(files), "created_at": created}
    res = api("POST", "/predict", json=req)
    if not res:
        return
    prob, thr = res["failure_probability"], (model or {}).get("threshold", 0.5)
    level = ui.RISK_LEVEL.get(res["risk_level"], "info")
    factors = res.get("top_factors", [])
    up = [f for f in factors if f["impact"] > 0.005]
    down = [f for f in factors if f["impact"] < -0.005]
    headline = {"good": "Low risk: this run will most likely pass",
                "warn": "Medium risk: keep an eye on this run",
                "bad": "High risk: this run is likely to fail"}[level]
    because = f"Mainly because: {up[0]['detail'].lower()}." if level != "good" and up else \
        (f"Mainly because: {down[0]['detail'].lower()}." if down else "")

    left, right = st.columns([1, 1.35])
    with left:
        st.markdown(f"<div class='verdict' style='--c:{ui.LEVEL_COLOUR[level]}'><div class='big'>{headline}</div>"
                    f"<div class='small'>{ui.esc(because)}</div></div>", unsafe_allow_html=True)
        st.plotly_chart(ui.risk_gauge(prob, thr), width="stretch")
        ui.explain(f"The needle is the predicted chance of failure. The red line at <b>{thr:.0%}</b> is the "
                   f"model's alarm threshold: above it, the run is flagged as a likely failure. Green = low risk, "
                   f"amber = medium, red = high. For comparison, about 1 in 10 runs fails on average.")
    with right:
        st.markdown("#### Why? The reasons behind this score")
        if factors and res.get("baseline_probability") is not None:
            st.plotly_chart(ui.waterfall(res["baseline_probability"], factors, prob), width="stretch")
            ui.explain("This is a <b>SHAP</b> explanation. The model starts from a neutral point and each input "
                       "pushes the risk up (red) or down (green). The bars add up exactly to the final prediction. "
                       "Longer bar = bigger influence.")
        for f in factors:
            lv = "bad" if f["impact"] > 0.005 else "good" if f["impact"] < -0.005 else "idle"
            arrow = "▲" if lv == "bad" else "▼" if lv == "good" else "•"
            st.markdown(f"<div class='reason' style='--c:{ui.LEVEL_COLOUR[lv]}'><b>{arrow} {ui.esc(f['title'])}</b> "
                        f"({f['impact'] * 100:+.1f} points, {f['effect']})<br>{ui.esc(f['detail'])}</div>",
                        unsafe_allow_html=True)
        if res.get("likely_causes"):
            st.markdown("**If it fails, the most likely cause:** " + ", ".join(
                f"{c['cause']} ({c['probability']:.0%})" for c in res["likely_causes"]))
    st.caption(f"Prediction #{res['prediction_id']} · model v{res['model_version']} · explained with "
               f"{res.get('explanation_method', 'n/a')} · logged for monitoring")


def page_models():
    st.markdown("## 🏆 Which model is best, and what does it rely on?")
    comp_p = REPORTS / "model_comparison.csv"
    if comp_p.exists():
        df = pd.read_csv(comp_p)
        df["Model"] = df["model"].map(lambda m: MODEL_NAMES.get(m, m))
        live = (model or {}).get("model_name")
        best = df.loc[df["val_pr_auc"].idxmax()]
        base = df[df["model"] == "baseline_recent_fail_rate"]
        c = st.columns(3)
        with c[0]:
            ui.card("Chosen model", MODEL_NAMES.get(best["model"], best["model"]),
                    f"best validation PR-AUC {best['val_pr_auc']:.3f}", "good")
        with c[1]:
            if len(base):
                gain = best["pr_auc"] / base.iloc[0]["pr_auc"] - 1
                ui.card("Better than the simple rule", f"{gain:+.0%}", "PR-AUC on unseen test month",
                        "good" if gain > 0 else "bad")
        with c[2]:
            ui.card("Better than guessing", f"{best['pr_auc'] / best['base_rate']:.1f}x",
                    f"random guessing scores ~{best['base_rate']:.2f}", "good")
        ui.explain("We trained four machine-learning models and one simple rule with no ML at all (\"risk = this "
                   "workflow's recent failure rate\"). The models were tuned on a validation month and then scored "
                   "<b>once</b> on a test month they never saw, so the numbers reflect real future performance. "
                   "The chosen model is the one with the best validation score.")
        melt = df.melt(id_vars="Model", value_vars=["pr_auc", "f1", "precision", "recall"], var_name="metric")
        melt["metric"] = melt["metric"].map({"pr_auc": "PR-AUC (ranking)", "f1": "F1 (balance)",
                                             "precision": "Precision (warnings right)",
                                             "recall": "Recall (failures caught)"})
        chosen = MODEL_NAMES.get(best["model"], best["model"])
        palette = {m: "#93c5fd" for m in df["Model"]} | {"Simple rule (no ML)": "#9ca3af", chosen: ui.INFO}
        fig = px.bar(melt, x="metric", y="value", color="Model", barmode="group", text_auto=".2f",
                     color_discrete_map=palette, pattern_shape="Model",
                     pattern_shape_map={m: "" if m in (chosen, "Simple rule (no ML)") else "/" for m in df["Model"]})
        fig.update_layout(yaxis_range=[0, 1], xaxis_title="", yaxis_title="score (higher is better)", height=400)
        st.plotly_chart(fig, width="stretch")
        ui.explain(f"Higher bars are better. The dark blue bars are the chosen model ({chosen}). "
                   "<b>Precision</b> = how often a warning is right; <b>recall</b> = how "
                   "many real failures get a warning; <b>F1</b> balances the two; <b>PR-AUC</b> measures how well the "
                   "model ranks risky runs above safe ones. The grey bars are the simple rule the ML has to beat.")
        show = df[["Model", "val_pr_auc", "pr_auc", "roc_auc", "f1", "precision", "recall", "latency_p95_ms"]].rename(
            columns={"val_pr_auc": "PR-AUC (validation)", "pr_auc": "PR-AUC (test)", "roc_auc": "ROC-AUC",
                     "f1": "F1", "precision": "Precision", "recall": "Recall", "latency_p95_ms": "p95 latency (ms)"})
        with st.expander("Full comparison table"):
            st.dataframe(show.round(3), width="stretch", hide_index=True)
        if live and live != best["model"]:
            st.info(f"The live model is now {MODEL_NAMES.get(live, live)} because the feedback loop retrained it.")

    st.markdown("### What the model relies on overall")
    imp = importance((model or {}).get("registry_version")) if model else None
    if imp and imp.get("features"):
        fi = pd.DataFrame(imp["features"])
        fi = fi[fi["share"] > 0.005].sort_values("share")
        fig = px.bar(fi, x="share", y="label", orientation="h", color="group", text_auto=".0%",
                     labels={"share": "share of the model's decisions", "label": "", "group": "Type of input"})
        fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
        fig.update_layout(height=120 + 28 * len(fi), xaxis_tickformat=".0%", yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")
        top = fi.iloc[::-1].head(3)["label"].tolist()
        how = "SHAP" if "SHAP" in imp.get("method", "") else "a what-if test (SHAP is switched off on this server)"
        ui.explain(f"Using {how} on a sample of training runs, this shows how much each input moves the predictions "
                   f"on average. The model leans most on <b>{', '.join(top)}</b>. In plain words: the best warning "
                   "sign of a failure is a workflow or author that has been failing recently, which matches how "
                   "flaky pipelines behave in practice.")
    else:
        st.info("Feature importance needs the API with a tree or linear model (it may take ~10 seconds the first time).")

    if model:
        with st.expander("🪪 Production model card (technical details)"):
            m = model.get("metrics", {})
            st.markdown(f"- **Model:** {MODEL_NAMES.get(model['model_name'], model['model_name'])}, registry "
                        f"version {model.get('registry_version')}\n- **Trained:** {model.get('trained_at', '')[:19]} on "
                        f"{model.get('n_train', 0):,} runs (data version `{model.get('data_version')}`)\n"
                        f"- **Alarm threshold:** {model.get('threshold')}\n- **Test window:** "
                        f"{' to '.join(str(t)[:10] for t in model.get('test_window', []))}\n"
                        f"- **Test scores:** PR-AUC {m.get('pr_auc', 0):.3f}, F1 {m.get('f1', 0):.3f}, "
                        f"p95 latency {m.get('latency_p95_ms', 0):.1f} ms")
            st.json(model, expanded=False)

    st.markdown("### Model history and promotion decisions")
    dec, example = decisions()
    if len(dec):
        if example:
            st.caption("Showing the example results stored in docs/results (no local feedback-loop runs yet).")
        for _, d in dec.iloc[::-1].iterrows():
            ok = d["decision"] == "promoted"
            cand = d.get("candidate_metrics") or {}
            prod = d.get("production_metrics") if isinstance(d.get("production_metrics"), dict) else None
            vs = f" vs live model {prod['pr_auc']:.3f}" if prod else ""
            st.markdown(f"{ui.badge('PROMOTED' if ok else 'REJECTED', 'good' if ok else 'bad')} "
                        f"<b>v{d.get('candidate_version')} {MODEL_NAMES.get(d.get('candidate'), d.get('candidate'))}</b>"
                        f" · {str(d['timestamp'])[:16].replace('T', ' ')} · PR-AUC {cand.get('pr_auc', 0):.3f}{vs}"
                        f" · <i>{ui.esc(d['reason'])}</i>", unsafe_allow_html=True)
        ui.explain("Every new model must pass the quality gate before it goes live: good enough scores, fast enough, "
                   "and better than the model already in production. Rejected models never reach users.")
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        rows = [{"version": int(v.version), "created": pd.to_datetime(v.creation_timestamp, unit="ms"),
                 "aliases": ", ".join(v.aliases), "gate": v.tags.get("gate_decision", ""),
                 "reason": v.tags.get("gate_reason", "")}
                for v in mlflow.MlflowClient().search_model_versions("name='cicd-failure-predictor'")]
        if rows:
            with st.expander("MLflow model registry"):
                st.dataframe(pd.DataFrame(rows).sort_values("version", ascending=False), width="stretch",
                             hide_index=True)
    except Exception:
        pass


def page_monitoring():
    st.markdown("## 📈 Is the live service healthy?")
    n = summ.get("n_predictions", 0)
    live = summ.get("live_metrics")
    p95, err = summ.get("latency_p95_ms"), summ.get("error_rate", 0)
    base_rate = (model or {}).get("metrics", {}).get("base_rate", 0.1)
    c = st.columns(4)
    with c[0]:
        ui.card("Speed (p95)", f"{p95:.0f} ms" if p95 is not None else "n/a", "target: under 50 ms",
                ui.level_for(p95, 50, 200, higher_is_better=False) if p95 is not None else "idle")
    with c[1]:
        ui.card("Errors", pct(err, 2), f"{summ.get('n_errors', 0)} failed requests",
                ui.level_for(err, 0.01, 0.05, higher_is_better=False) if n else "idle")
    with c[2]:
        ui.card("Live accuracy (F1)", f"{live['f1']:.2f}" if live else "n/a",
                "target: at least 0.45" if live else "needs 20+ known outcomes",
                ui.level_for(live["f1"], 0.45, 0.35) if live else "idle")
    with c[3]:
        pfr = summ.get("predicted_failure_rate")
        ui.card("Runs flagged as risky", pct(pfr, 1) if pfr is not None else "n/a",
                f"{n:,} predictions so far", "info" if pfr is None or pfr < 3 * base_rate else "warn")
    ui.explain("These are the vital signs of the running service. <b>Speed</b>: 95% of predictions are faster than "
               "this. <b>Errors</b>: requests that crashed. <b>Live accuracy</b>: once a run finishes, its real "
               "result is sent back, so we can check whether the model was right. If accuracy drops below the "
               "target, the feedback loop retrains the model.")
    if not n:
        st.info("No predictions yet. Run `make traffic` to replay real runs against the API.")
        return
    log = prediction_log()
    if not len(log):
        return
    log = log.sort_values("id")
    log["rolling_latency_ms"] = log["latency_ms"].rolling(50, min_periods=1).mean()
    a, b = st.columns(2)
    with a:
        fig = px.line(log, x="id", y="rolling_latency_ms", labels={"id": "prediction #", "rolling_latency_ms": "ms"},
                      title="Response time (average of last 50)")
        fig.add_hline(y=50, line_dash="dash", line_color=ui.BAD, annotation_text="50 ms target")
        st.plotly_chart(fig, width="stretch")
        ui.explain("Each point is the average time of the last 50 predictions. It should stay well under the red "
                   "dashed line.")
    with b:
        thr = (model or {}).get("threshold", 0.5)
        fig = px.histogram(log, x="probability", nbins=40, color="model_version",
                           labels={"probability": "predicted failure probability", "model_version": "model"},
                           title="How risky the model thinks runs are")
        fig.add_vline(x=thr, line_dash="dash", line_color=ui.BAD, annotation_text="alarm threshold")
        st.plotly_chart(fig, width="stretch")
        ui.explain("Most runs should sit on the left (low risk), with a smaller group to the right of the red line "
                   "(flagged). If this shape changes a lot, the incoming data may have changed.")
    lab = log.dropna(subset=["actual"]).copy()
    if len(lab) > 50:
        lab["correct"] = (lab["predicted"].astype(int) == lab["actual"].astype(int)).astype(float)
        lab["rolling_accuracy"] = lab["correct"].rolling(200, min_periods=20).mean()
        fig = px.line(lab, x="id", y="rolling_accuracy", color="model_version", title="Live accuracy over time",
                      labels={"id": "prediction #", "rolling_accuracy": "share correct (last 200)"})
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        ui.explain("Share of predictions that turned out right, once the real result was known. A drop here is the "
                   "signal that the model needs retraining.")
    st.caption(f"Raw Prometheus metrics for Grafana: {API}/metrics")


def page_drift():
    st.markdown("## 🌊 Do today's runs look like the training data?")
    ui.explain("A model is only reliable on data similar to what it learned from. Projects change over time (new "
               "contributors, bigger changes, a new CI setup), so we compare recent runs with the training data for "
               "every input. The score used is <b>PSI</b>: below 0.1 = stable 🟢, 0.1 to 0.25 = some change 🟠, "
               "above 0.25 = big change 🔴. If many inputs turn red, the feedback loop retrains the model.")
    rep = api("GET", "/monitoring/drift", quiet=True)
    if rep is None and DB.exists() and (PROD / "reference.parquet").exists():
        from cicd_predictor.monitoring.drift import drift_report
        with sqlite3.connect(DB) as c:
            feats = pd.read_sql_query("SELECT features FROM predictions ORDER BY id DESC LIMIT 3000", c)
        if len(feats) >= 100:
            cur = pd.DataFrame([json.loads(f) for f in feats["features"]])
            rep = drift_report(pd.read_parquet(PROD / "reference.parquet"), cur,
                               features=(model or {}).get("features"))
    st.markdown("### Live traffic vs training data")
    if not rep or "features" not in rep:
        st.info((rep or {}).get("message", "No drift report yet.") + " Run `make traffic` to send predictions.")
    else:
        show_drift(rep)

    reps, example = loop_reports()
    drifted = [r for r in reps if r.get("top_drifted_features")]
    if drifted:
        st.markdown("### New data batches checked by the feedback loop")
        if example:
            st.caption("Example results stored in docs/results.")
        pick = st.selectbox("Batch", [r["batch"] for r in drifted][::-1])
        r = next(x for x in drifted if x["batch"] == pick)
        d = r.get("drift", {})
        show_drift({"features": r["top_drifted_features"], "n_drifted": d.get("n_drifted", 0),
                    "dataset_drift": d.get("dataset_drift"), "n_current": d.get("n_current")}, top_only=True)
        if r.get("label_rate"):
            lr = r["label_rate"]
            st.markdown(f"Failure rate in this batch: **{lr['batch']:.1%}** vs **{lr['recent_history']:.1%}** recently.")


def show_drift(rep: dict, top_only: bool = False):
    from cicd_predictor.explain import FEATURE_LABELS
    fd = pd.DataFrame(rep["features"])
    fd["input"] = fd["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
    fd["status"] = fd["status"].map({"ok": "stable", "warn": "some change", "alert": "big change"})
    n_feat = len(fd)
    c = st.columns(3)
    with c[0]:
        ui.card("Overall verdict", "DRIFT" if rep.get("dataset_drift") else "Stable",
                "retraining recommended" if rep.get("dataset_drift") else "the model's inputs look familiar",
                "bad" if rep.get("dataset_drift") else "good")
    with c[1]:
        ui.card("Inputs with big change", f"{rep.get('n_drifted', 0)}" + ("" if top_only else f" / {n_feat}"),
                "PSI above 0.25", "bad" if rep.get("n_drifted") else "good")
    with c[2]:
        ui.card("Runs compared", f"{rep.get('n_current') or 0:,}", "recent runs vs training data", "info")
    fd = fd.sort_values("psi")
    fig = px.bar(fd, x="psi", y="input", orientation="h", color="status",
                 color_discrete_map={"stable": ui.GOOD, "some change": ui.WARN, "big change": ui.BAD},
                 labels={"psi": "PSI (how much it changed)", "input": ""})
    fig.add_vline(x=0.1, line_dash="dot", line_color=ui.WARN)
    fig.add_vline(x=0.25, line_dash="dot", line_color=ui.BAD)
    fig.update_layout(height=120 + 26 * len(fd), yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")
    red = fd[fd["status"] == "big change"]["input"].tolist()[::-1]
    ui.explain("Each bar is one input to the model; longer = more different from the training data. "
               + (f"The biggest changes are in <b>{', '.join(red[:3])}</b>." if red else "Nothing has changed much."))


def page_loop():
    st.markdown("## 🔁 How the system keeps itself up to date")
    ui.explain("When a new month of real runs arrives, the system: (1) validates the data, (2) checks whether the "
               "live model is still accurate and whether the data has drifted, (3) retrains if needed, and "
               "(4) lets the new model go live only if it passes the quality gate. Bad data is stopped or "
               "quarantined so it cannot poison the model.")
    reps, example = loop_reports()
    if reps:
        st.markdown("### Past runs")
        if example:
            st.caption("Example results stored in docs/results (run a batch below to add your own).")
        for r in reps[::-1]:
            dec = r.get("decision")
            head = ui.badge("PROMOTED" if dec == "promoted" else "REJECTED" if dec == "rejected"
                            else "KEPT" if not r.get("retrain_triggered") else "?",
                            "good" if dec == "promoted" else "bad" if dec == "rejected" else "info")
            with st.container(border=True):
                st.markdown(f"{head} <b>Batch {ui.esc(r['batch'])}</b> · {str(r.get('started_at', ''))[:16].replace('T', ' ')}",
                            unsafe_allow_html=True)
                ui.timeline(loop_story(r))
    else:
        st.info("No feedback-loop runs yet. Run one below or with `make demo-drift`.")

    st.markdown("### Run the loop on a new batch")
    batches = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data/incoming").glob("*.csv")) \
        if (ROOT / "data/incoming").exists() else []
    if not batches:
        st.info("No incoming batches found. Run `make data` to create them.")
        return
    hints = {"batch_2026-03": "real March data: expect no drift, model kept",
             "drifted_2026-05": "drifted month: expect retrain and promotion",
             "noisy_labels_2026-06": "broken labels: expect the gate to reject",
             "corrupt_batch": "corrupt file: expect validation to stop it"}
    batch = st.selectbox("Incoming batch", batches,
                         format_func=lambda b: f"{Path(b).stem}  ({hints.get(Path(b).stem, 'new data')})")
    force = st.checkbox("Force retrain even if nothing changed")
    if st.button("▶️ Run feedback loop", type="primary") and batch:
        with st.spinner("Validating, checking drift, retraining and running the quality gate (about a minute)..."):
            cmd = [sys.executable, "-m", "cicd_predictor.pipeline.feedback_loop", batch] + \
                (["--force-retrain"] if force else [])
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), API_URL=API)
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        if p.returncode == 0:
            st.success("Done. The result is now at the top of 'Past runs' (refresh the page).")
        else:
            st.error("The loop stopped, for example because the batch failed validation. That is the safety net "
                     "working: bad data never reaches training.")
        with st.expander("Technical log"):
            st.code((p.stdout or "")[-4000:] + (p.stderr or "")[-3000:])


def loop_story(r: dict) -> list[tuple[str, str]]:
    """Turn a feedback-loop report into plain-English steps."""
    v = r.get("validation", {})
    out = [("good", f"<b>Data validated:</b> {v.get('new_rows', v.get('rows', 0)):,} new runs from "
                    f"{v.get('repos', '?')} repos, failure rate {v.get('failure_rate', 0):.1%}")]
    if "live_metrics" not in r:
        out.append(("idle", ui.esc(r.get("action", "stopped"))))
        return out
    lm, d = r["live_metrics"], r.get("drift", {})
    out.append((ui.level_for(lm.get("f1", 0), 0.45, 0.35),
                f"<b>Live model v{r.get('production_model')} checked on this data:</b> F1 {lm.get('f1', 0):.2f}, "
                f"PR-AUC {lm.get('pr_auc', 0):.2f}"))
    out.append(("bad" if d.get("dataset_drift") else "good",
                f"<b>Drift check:</b> {d.get('n_drifted', 0)} input{'' if d.get('n_drifted') == 1 else 's'} changed a lot"
                + (" → the data has drifted" if d.get("dataset_drift") else " → data looks familiar")))
    if not r.get("retrain_triggered"):
        out.append(("good", "<b>No retraining needed:</b> the current model stays live"))
        return out
    reasons = "; ".join(friendly_reason(x) for x in r.get("trigger_reasons", []))
    out.append(("warn", f"<b>Retraining triggered because</b> {ui.esc(reasons)}"))
    cm, pm = r.get("candidate_metrics") or {}, r.get("production_metrics") or {}
    out.append(("info", f"<b>New candidate trained:</b> {MODEL_NAMES.get(r.get('candidate_model'), r.get('candidate_model'))}"
                        f" v{r.get('candidate_version')}, PR-AUC {cm.get('pr_auc', 0):.3f}"
                        + (f" vs live {pm['pr_auc']:.3f}" if pm.get("pr_auc") else "")))
    ok = r.get("decision") == "promoted"
    out.append(("good" if ok else "bad", f"<b>Quality gate: {'PASSED → new model is live' if ok else 'FAILED → rejected'}"
                                         f"</b> ({ui.esc(r.get('decision_reason', ''))})"))
    if r.get("quarantined_to"):
        out.append(("warn", "<b>Bad batch quarantined:</b> removed from the training data"))
    return out


def page_glossary():
    st.markdown("## 📖 Glossary")
    st.caption("Short, plain-English definitions of the terms used in this dashboard.")
    for term, text in ui.GLOSSARY.items():
        st.markdown(f"**{term}**: {text}")


{"🏠 Overview": page_overview, "🔮 Predict a run": page_predict, "🏆 Models": page_models,
 "📈 Live monitoring": page_monitoring, "🌊 Data drift": page_drift, "🔁 Feedback loop": page_loop,
 "📖 Glossary": page_glossary}[page]()
