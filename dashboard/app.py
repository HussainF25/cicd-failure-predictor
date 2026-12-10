"""Streamlit dashboard: predictions, model registry, monitoring, drift and the feedback loop.

    API_URL=http://localhost:8000 streamlit run dashboard/app.py
"""
import html
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(os.environ.get("CICD_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
API = os.environ.get("API_URL", "http://localhost:8000")
DB = Path(os.environ.get("PREDICTION_DB", ROOT / "data/monitoring/predictions.db"))
REPORTS = ROOT / "reports"
PROD = ROOT / "models/production"

st.set_page_config(page_title="CI/CD Failure Predictor", layout="wide")
st.title("AI CI/CD Failure Predictor")


def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=30, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error on {path}: {e}")
        return None


def read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])


health = api("GET", "/health") or {}
model = api("GET", "/model") if health.get("model_loaded") else None
c1, c2, c3, c4 = st.columns(4)
c1.metric("API", health.get("status", "down"))
if model:
    c2.metric("Production model", f"{model['model_name']} v{model.get('registry_version')}")
    c3.metric("Test PR-AUC", f"{model['metrics']['pr_auc']:.3f}")
    c4.metric("Test F1", f"{model['metrics']['f1']:.3f}")

tab_pred, tab_model, tab_mon, tab_drift, tab_loop = st.tabs(
    ["Predict", "Models & experiments", "Monitoring", "Drift", "Feedback loop"])

with tab_pred:
    st.subheader("Will this pipeline run fail?")
    with st.form("predict"):
        a, b, c = st.columns(3)
        repo = a.text_input("Repository", "scikit-learn/scikit-learn")
        workflow = a.text_input("Workflow id/name", "ci", help="Numeric workflow id from the training data, e.g. 2970. "
                                "Unknown ids are scored without history.")
        actor = a.text_input("Author", "new-contributor")
        event = b.selectbox("Trigger event", ["push", "pull_request", "schedule", "workflow_dispatch"])
        default_branch = b.checkbox("Default branch", True)
        attempt = b.number_input("Run attempt", 1, 10, 1)
        msg = c.text_input("Commit message", "bump dependencies")
        sensitivity = b.selectbox("Alert sensitivity", ["balanced", "strict", "sensitive"],
                                  help="strict: fewer false alarms, misses more failures. "
                                       "sensitive: catches more failures, more false alarms.")
        additions = c.number_input("Lines added", 0, 10**6, 250)
        deletions = c.number_input("Lines deleted", 0, 10**6, 40)
        files = st.text_area("Changed files (one per line, optional)", "src/module.py\nrequirements.txt\n.github/workflows/ci.yml")
        go = st.form_submit_button("Predict")
    if go:
        paths = [f.strip() for f in files.splitlines() if f.strip()]
        req = {"repo": repo, "workflow": workflow, "event": event, "is_default_branch": default_branch,
               "actor": actor, "run_attempt": int(attempt), "commit_message": msg, "additions": int(additions),
               "deletions": int(deletions), "changed_files": paths or None, "files_changed": max(len(paths), 1),
               "sensitivity": sensitivity}
        res = api("POST", "/predict", json=req)
        if res:
            alert = res.get("alert", res["will_fail"])
            headline = res.get("summary") or f"{res['risk_level'].title()} risk ({res['failure_probability']:.0%})."
            (st.error if alert else st.success)(("ALERT: " if alert else "OK: ") + headline)
            up, down = res.get("reasons_up", []), res.get("reasons_down", [])

            def bullets(items, empty):
                li = "".join(f"<li>{html.escape(t)}</li>" for t in items) or f"<li style='opacity:.6'>{empty}</li>"
                return f"<ul style='font-size:1.25rem; line-height:1.7; padding-left:1.3rem'>{li}</ul>"

            with st.container(border=True):
                r1, r2 = st.columns(2)
                r1.markdown("### Raising the risk")
                r1.markdown(bullets(up, "nothing notable"), unsafe_allow_html=True)
                r2.markdown("### Lowering the risk")
                r2.markdown(bullets(down, "nothing notable"), unsafe_allow_html=True)
            x, y, z, w, v = st.columns(5)
            x.metric("Failure probability", f"{res['failure_probability']:.1%}")
            y.metric("Risk level", res["risk_level"].upper())
            thr = res.get("threshold_used")
            z.metric("Alert", "ALERT" if alert else "OK",
                     help=f"Alert threshold {thr:.2f} ({res.get('sensitivity', 'balanced')})" if thr else None)
            ce = res.get("cost_estimate")
            if ce:
                w.metric("Runner time at risk", f"{ce['expected_wasted_minutes_if_run']} min")
                v.metric("Estimated cost at risk", f"${ce['expected_wasted_cost_usd']:.3f}")
            for n in res.get("notes", []):
                st.info(n)
            if ce:
                a_ = ce["assumptions"]
                st.caption(f"Estimate assumes {a_['run_minutes']:g} min per run at ${a_['cost_per_minute_usd']}/min. "
                           "Reasons are rule-based heuristics, not exact model attributions.")
            if res.get("likely_causes"):
                st.write("Likely causes:", pd.DataFrame(res["likely_causes"]))
            st.caption(f"prediction id {res['prediction_id']} · model v{res['model_version']}")

with tab_model:
    st.subheader("Model comparison (latest training run)")
    comp = REPORTS / "model_comparison.csv"
    if comp.exists():
        df = pd.read_csv(comp)
        st.dataframe(df.drop(columns=["run_id"], errors="ignore").round(4), width="stretch")
        st.plotly_chart(px.bar(df.melt(id_vars="model", value_vars=["pr_auc", "roc_auc", "f1", "recall", "precision"]),
                               x="variable", y="value", color="model", barmode="group"), width="stretch")
    if model:
        st.subheader("Production model card")
        st.json(model, expanded=False)
    st.subheader("Model registry (MLflow)")
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        client = mlflow.MlflowClient()
        rows = []
        for v in client.search_model_versions("name='cicd-failure-predictor'"):
            rows.append({"version": int(v.version), "created": pd.to_datetime(v.creation_timestamp, unit="ms"),
                         "aliases": ", ".join(v.aliases), "gate": v.tags.get("gate_decision", ""),
                         "reason": v.tags.get("gate_reason", ""), "run_id": v.run_id})
        st.dataframe(pd.DataFrame(rows).sort_values("version", ascending=False), width="stretch")
    except Exception as e:
        st.info(f"MLflow registry not available: {e}")
    st.subheader("Promotion decisions")
    dec = read_jsonl(REPORTS / "decisions.jsonl")
    if len(dec):
        dec["candidate_pr_auc"] = dec["candidate_metrics"].map(lambda m: round(m["pr_auc"], 4))
        dec["production_pr_auc"] = dec["production_metrics"].map(lambda m: round(m["pr_auc"], 4) if isinstance(m, dict) else None)
        st.dataframe(dec[["timestamp", "decision", "reason", "candidate", "candidate_version", "candidate_pr_auc",
                          "production_pr_auc"]].iloc[::-1], width="stretch")

with tab_mon:
    st.subheader("Live service monitoring")
    summ = api("GET", "/monitoring/summary") or {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Predictions", summ.get("n_predictions", 0))
    m2.metric("p95 latency (ms)", f"{summ.get('latency_p95_ms', 0):.1f}")
    m3.metric("Error rate", f"{summ.get('error_rate', 0):.2%}")
    m4.metric("Predicted fail rate", f"{summ.get('predicted_failure_rate', 0):.1%}")
    live = summ.get("live_metrics")
    m5.metric("Live F1 (labelled)", f"{live['f1']:.3f}" if live else "n/a")
    if live:
        st.write("Live metrics on predictions whose real outcome is known:", live)
    sv = api("GET", "/monitoring/savings") or {}
    with st.expander("Time and cost saved (estimate)"):
        if sv.get("n_labeled"):
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Failures caught", sv["failures_caught"])
            s2.metric("False alarms", sv["false_alarms"])
            s3.metric("Minutes saved", sv["minutes_saved_potential"])
            s4.metric("Cost saved (USD)", sv["cost_saved_potential_usd"])
            st.caption(f"Net of review time on false alarms: {sv['net_minutes_potential']} min.")
        else:
            st.info("No outcomes reported yet. Send real outcomes to /feedback to see savings.")
        st.caption(sv.get("note", "Estimate based on configurable assumptions."))
    if DB.exists():
        with sqlite3.connect(DB) as c:
            log = pd.read_sql_query("SELECT id, ts, repo, model_version, probability, predicted, latency_ms, actual "
                                    "FROM predictions ORDER BY id DESC LIMIT 5000", c)
        if len(log):
            log = log.sort_values("id")
            log["rolling_latency_ms"] = log["latency_ms"].rolling(50, min_periods=1).mean()
            st.plotly_chart(px.line(log, x="id", y="rolling_latency_ms", title="Latency (rolling mean, ms)"),
                            width="stretch")
            st.plotly_chart(px.histogram(log, x="probability", nbins=40, color="model_version",
                                         title="Predicted failure probability distribution"), width="stretch")
            lab = log.dropna(subset=["actual"])
            if len(lab) > 50:
                lab["correct"] = (lab["predicted"] == lab["actual"]).astype(float)
                lab["rolling_accuracy"] = lab["correct"].rolling(200, min_periods=20).mean()
                st.plotly_chart(px.line(lab, x="id", y="rolling_accuracy", color="model_version",
                                        title="Rolling accuracy on labelled predictions"), width="stretch")
    st.caption(f"Prometheus metrics: {API}/metrics")

with tab_drift:
    st.subheader("Data drift: production traffic vs training data (PSI)")
    ref_p = PROD / "reference.parquet"
    if ref_p.exists() and DB.exists():
        from cicd_predictor.monitoring.drift import drift_report
        with sqlite3.connect(DB) as c:
            feats = pd.read_sql_query("SELECT features FROM predictions ORDER BY id DESC LIMIT 3000", c)
        if len(feats) >= 100:
            cur = pd.DataFrame([json.loads(f) for f in feats["features"]])
            rep = drift_report(pd.read_parquet(ref_p), cur, features=(model or {}).get("features"))
            d1, d2 = st.columns(2)
            d1.metric("Drifted features", f"{rep['n_drifted']} / {len(rep['features'])}")
            d2.metric("Dataset drift", "YES" if rep["dataset_drift"] else "no")
            fd = pd.DataFrame(rep["features"])
            st.plotly_chart(px.bar(fd, x="feature", y="psi", color="status",
                                   color_discrete_map={"ok": "#4c9a2a", "warn": "#e0a100", "alert": "#c62828"}),
                            width="stretch")
        else:
            st.info("Need at least 100 logged predictions. Run scripts/simulate_traffic.py to replay data.")
    else:
        st.info("No reference data or prediction log yet.")

with tab_loop:
    st.subheader("MLOps feedback loop")
    st.markdown("**New data → validation → drift / performance check → retrain → promotion gate → promote or reject**")
    hist = read_jsonl(REPORTS / "feedback_loop/history.jsonl")
    if len(hist):
        st.dataframe(hist.iloc[::-1], width="stretch")
    batches = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data/incoming").glob("*.csv"))
    batch = st.selectbox("Incoming batch", batches)
    force = st.checkbox("Force retrain")
    if st.button("Run feedback loop") and batch:
        with st.spinner("Running... (validation, drift check, retraining, gate)"):
            cmd = [sys.executable, "-m", "cicd_predictor.pipeline.feedback_loop", batch] + (["--force-retrain"] if force else [])
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), API_URL=API)
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        st.code((p.stdout or "")[-4000:] + (p.stderr or "")[-3000:] if p.returncode else p.stdout[-4000:])
        if p.returncode == 0:
            st.success("Done. Refresh to see updated model and history.")
        else:
            st.error("Loop stopped (e.g. the batch failed validation). See output above.")
    reports = sorted((REPORTS / "feedback_loop").glob("*.json")) if (REPORTS / "feedback_loop").exists() else []
    if reports:
        pick = st.selectbox("Loop report", [r.name for r in reports][::-1])
        st.json(json.loads((REPORTS / "feedback_loop" / pick).read_text()), expanded=False)
