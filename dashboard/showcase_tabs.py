"""Dashboard tabs that show the whole MLOps lifecycle: How it works (rubric map), Data pipeline,
Models & experiments, Monitoring and Feedback loop.

Recorded results come from showcase/ (written by scripts/build_showcase.py from a real end-to-end run).
Live parts call the running API (predictions, monitoring, drift, infrastructure) and the public
GitHub API (CI runs and the live feedback-loop workflow).
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(os.environ.get("CICD_ROOT", Path(__file__).resolve().parents[1]))
SHOW = ROOT / "showcase"
GH_REPO = os.environ.get("GITHUB_REPO", "HussainF25/cicd-failure-predictor")
GH = f"https://github.com/{GH_REPO}"
LOOP_ORDER = ["batch_2026-03", "corrupt_batch", "drifted_2026-05", "noisy_labels_2026-06"]
LOOP_TITLES = {"batch_2026-03": "Real new month (March 2026)", "corrupt_batch": "Corrupt data batch",
               "drifted_2026-05": "Drifted month (simulated)", "noisy_labels_2026-06": "Broken labels (simulated)"}

CSS = """
<style>
.rub { display:grid; grid-template-columns: 54px 1fr; gap: 14px; padding: 14px 16px; border-radius: 14px;
       background:#fff; border:1px solid #e5e7eb; margin-bottom: 10px; }
.rub .n { width:44px; height:44px; border-radius:12px; background:linear-gradient(135deg,#4338ca,#6366f1);
          color:#fff; font-weight:800; font-size:1.2rem; display:flex; align-items:center; justify-content:center; }
.rub .h { font-weight:700; color:#0f172a; font-size:1.05rem; }
.rub .b { color:#334155; font-size:.95rem; margin-top:3px; line-height:1.5; }
.rub .w { color:#4338ca; font-size:.85rem; margin-top:6px; font-weight:600; }
.ok { color:#15803d; font-weight:700; } .bad { color:#b91c1c; font-weight:700; } .warn { color:#b45309; font-weight:700; }
.flow { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin: 6px 0 16px 0; }
.flow .s { background:#eef2ff; color:#3730a3; border:1px solid #c7d2fe; border-radius:10px; padding:8px 12px;
           font-weight:600; font-size:.9rem; }
.flow .s small { display:block; color:#475569; font-weight:500; font-size:.78rem; }
.flow .a { color:#94a3b8; font-weight:700; }
.step { display:flex; gap:10px; align-items:flex-start; padding:8px 0; border-bottom:1px dashed #e2e8f0; }
.step:last-child { border-bottom:0; }
.step .dot { flex:0 0 26px; height:26px; border-radius:50%; color:#fff; font-size:.8rem; font-weight:700;
             display:flex; align-items:center; justify-content:center; }
.step .t { font-weight:600; color:#0f172a; } .step .d { color:#475569; font-size:.88rem; }
.badge { display:inline-block; border-radius:999px; padding:3px 12px; font-weight:700; font-size:.85rem; }
.badge.g { background:#dcfce7; color:#166534; } .badge.r { background:#fee2e2; color:#991b1b; }
.badge.b { background:#e0e7ff; color:#3730a3; } .badge.y { background:#fef3c7; color:#92400e; }
.note { color:#475569; font-size:.88rem; line-height:1.5; }
</style>
"""


@st.cache_data(show_spinner=False)
def load_json(rel: str):
    p = SHOW / rel
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_jsonl(rel: str) -> list[dict]:
    p = SHOW / rel
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


LIVE = ROOT / "reports" / "live_registry"   # copied from the mlops-store by every retrain PR


@st.cache_data(show_spinner=False)
def production_meta() -> dict:
    p = ROOT / "models" / "production" / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def current_comparison() -> pd.DataFrame:
    """Model comparison of the training run that produced the production model (rewritten by every retrain PR).
    Falls back to the recorded first run."""
    p = ROOT / "reports" / "model_comparison.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame((load_json("lineage.json") or {}).get("stages", {}).get("model_comparison", []))


@st.cache_data(show_spinner=False)
def live_log(name: str) -> list[dict]:
    p = LIVE / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


@st.cache_data(show_spinner=False)
def live_json(name: str) -> dict | None:
    p = LIVE / name
    return json.loads(p.read_text()) if p.exists() else None


def pretty(name: str) -> str:
    return str(name).replace("_", " ").replace("baseline recent fail rate", "baseline (no ML)").title() \
        .replace("Xgboost", "XGBoost").replace("Lightgbm", "LightGBM").replace("(No Ml)", "(no ML)")


@st.cache_data(ttl=60, show_spinner=False)
def gh_runs(workflow: str, n: int = 5) -> list[dict]:
    """Latest runs of a workflow from the public GitHub API (no token needed for a public repo)."""
    try:
        r = requests.get(f"https://api.github.com/repos/{GH_REPO}/actions/workflows/{workflow}/runs",
                         params={"per_page": n}, timeout=10, headers={"Accept": "application/vnd.github+json"})
        r.raise_for_status()
        return [{"started": x["run_started_at"], "status": x["status"], "result": x["conclusion"],
                 "branch": x["head_branch"], "trigger": x["event"], "link": x["html_url"]}
                for x in r.json().get("workflow_runs", [])]
    except Exception:
        return []


def contract_errors(msg: str) -> str:
    """The pandera failure summary as a short readable list."""
    items = []
    for line in msg.splitlines()[2:]:
        parts = line.split()
        if len(parts) >= 3 and parts[-1].isdigit():
            items.append(f"<li>{html.escape(' '.join(parts[1:-1]))}: <b>{int(parts[-1]):,} rows</b> fail</li>")
    return f"<ul style='margin:4px 0 0 18px;padding:0'>{''.join(items)}</ul>" if items else html.escape(msg)


def flow(steps: list[tuple[str, str]]) -> str:
    parts = []
    for i, (t, s) in enumerate(steps):
        parts.append(f"<span class='s'>{html.escape(t)}<small>{html.escape(s)}</small></span>")
        if i < len(steps) - 1:
            parts.append("<span class='a'>→</span>")
    return f"<div class='flow'>{''.join(parts)}</div>"


def sec(title: str, sub: str = ""):
    st.markdown(f"<div class='sec'>{html.escape(title)}</div>"
                + (f"<div class='note' style='margin:-6px 0 10px 0'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


# ---------------------------------------------------------------- How it works
def render_how(api, health: dict, model: dict | None, api_url: str):
    st.markdown(CSS, unsafe_allow_html=True)
    lin = load_json("lineage.json") or {}
    exp = load_json("experiments.json") or {}
    tests = load_json("tests.json") or {}
    ing = lin.get("ingest", {})
    comp = current_comparison()
    st.markdown(flow([("Real problem", "failed CI runs waste time"), ("Data pipeline", "ingest · validate · version"),
                      ("ML model", "5 models compared"), ("Testing", f"{tests.get('total', '?')} automated tests"),
                      ("Deployment", "Docker · CI/CD · Render"), ("App + API", "this dashboard · FastAPI"),
                      ("Monitoring", "latency · drift · accuracy · cost"), ("Improvement", "feedback loop")]),
                unsafe_allow_html=True)
    sec("The 9 required outputs, and where each one is shown")
    ci = gh_runs("ci.yml", 1)
    ci_txt = (f"Latest CI run: <span class='{'ok' if ci[0]['result'] == 'success' else 'warn'}'>"
              f"{ci[0]['result'] or ci[0]['status']}</span> on {ci[0]['branch']} ({ci[0]['started'][:10]})."
              if ci else "")
    best = comp.sort_values("val_pr_auc", ascending=False).iloc[0] if len(comp) and "val_pr_auc" in comp else None
    n_runs = len(exp.get("runs", []))
    vers = exp.get("versions", [])
    items = [
        ("Problem & Data",
         "Failed CI/CD runs waste developer time and runner minutes. We predict, before a run starts, whether it will "
         f"fail. Data: the public Mendeley GitHub Actions dataset, {ing.get('source_rows', 303079):,} raw rows → "
         f"{ing.get('output_rows', 96258):,} clean runs from {ing.get('repos', 30)} open-source repositories.",
         "🗂️ Data pipeline tab"),
        ("Data pipeline",
         "Source (Mendeley CSV) → ingestion (<code>adapt_mendeley.py</code>) → validation (pandera data contract, "
         "with a live check you can run) → versioned data (DVC hashes) → processed features.",
         "🗂️ Data pipeline tab"),
        ("Model development",
         "A no-ML baseline rule and 4 ML models trained on the same time-based split and compared. "
         + (f"Live model: <b>{pretty(best['model'])}</b>, best validation PR-AUC ({best['val_pr_auc']:.3f}) "
            f"in its latest training run, within the 50 ms latency budget." if best is not None else ""),
         "📊 Models & experiments tab"),
        ("Experiment & model tracking",
         f"MLflow tracks every run ({n_runs} runs recorded: parameters, metrics, data version) and the model registry "
         f"({len(vers)} versions, each tagged promoted/rejected by the gate). Data versions are DVC/MD5 hashes.",
         "📊 Models & experiments tab"),
        ("Automated testing",
         f"{tests.get('total', '?')} pytest tests (data contract, leakage, train/serve parity, model quality, API, "
         f"drift, promotion gate) run on every push in GitHub Actions, plus a Docker build and container smoke test. "
         + ci_txt, f"<a href='{GH}/actions/workflows/ci.yml' target='_blank'>GitHub Actions → CI</a>"),
        ("Deployment",
         "One Docker image for API and dashboard. GitHub Actions runs CI, CD publishes the image, and the Render "
         "Blueprint (<code>render.yaml</code>) redeploys both services automatically once CI passes.",
         f"<a href='{GH}/blob/main/render.yaml' target='_blank'>render.yaml</a> · "
         f"<a href='{GH}/actions' target='_blank'>Actions</a>"),
        ("Production application",
         f"This dashboard plus a public REST API (FastAPI) serving model v{(model or {}).get('registry_version', '?')}"
         f" — API status: <span class='{'ok' if health.get('model_loaded') else 'bad'}'>"
         f"{health.get('status', 'down')}</span>.",
         f"🔮 Predict tab · <a href='{api_url}/docs' target='_blank'>API docs</a>"),
        ("Monitoring",
         "Every prediction is logged by the API. Live: latency, errors, confidence, accuracy once outcomes arrive, PSI "
         "drift against the training data, estimated cost saved, and API memory/CPU. Prometheus metrics at /metrics.",
         "📈 Monitoring tab"),
        ("MLOps feedback loop",
         "New data → validation → drift / performance / label-shift detection → retraining → promotion gate "
         "(revalidation) → new registry version → promote or reject. Recorded for 4 batches, and runnable live.",
         "🔁 Feedback loop tab"),
    ]
    for i, (h, b, w) in enumerate(items, 1):
        st.markdown(f"<div class='rub'><div class='n'>{i}</div><div><div class='h'>{h}</div><div class='b'>{b}</div>"
                    f"<div class='w'>Shown in: {w}</div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='note'>What the model can and cannot do: it predicts the risk of a run from its metadata "
                "(pipeline and author history, change size, commit message, timing, trigger). It does not read code or "
                "logs, so it cannot name the exact test or line that will break.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- Data pipeline
def render_data():
    st.markdown(CSS, unsafe_allow_html=True)
    lin = load_json("lineage.json") or {}
    ing, stg = lin.get("ingest", {}), lin.get("stages", {})
    val = stg.get("validation", {})
    sec("Source → Ingestion → Validation → Versioned / processed data")
    st.markdown(flow([("Source", f"Mendeley CSV · {ing.get('source_rows', 0):,} rows"),
                      ("Ingestion", f"adapt_mendeley.py · {ing.get('output_rows', 0):,} runs"),
                      ("Validation", f"pandera · {val.get('rows', 0):,} rows pass"),
                      ("Versioning", f"DVC · data v{stg.get('features_md5', '')[:8]}"),
                      ("Features", f"{stg.get('features_rows', 0):,} rows · 20 inputs")]), unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        if ing:
            steps = [("Raw rows in the source file", ing["source_rows"]),
                     ("GitHub Actions runs (have a workflow id and time)", ing["github_actions_rows"]),
                     ("CI-relevant triggers (push, PR, schedule, manual)", ing["ci_event_rows"]),
                     ("Definite outcome (success or failure)", ing["definitive_outcome_rows"])]
            fig = go.Figure(go.Funnel(y=[s[0] for s in steps], x=[s[1] for s in steps], textinfo="value+percent initial",
                                      marker={"color": ["#c7d2fe", "#a5b4fc", "#818cf8", "#4f46e5"]}))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        hist_rows = val.get("rows", 0)
        incoming = ing.get("output_rows", 0) - hist_rows
        st.markdown(f"<div class='note'>Time-based split: <b>{hist_rows:,}</b> runs up to Feb 2026 are the training "
                    f"history (first 80% train, last 20% test); <b>{incoming:,}</b> runs from Mar–Apr 2026 arrive later as "
                    "new data for the feedback loop. "
                    f"Source file MD5 <code>{ing.get('source_md5', '')}</code>.</div>", unsafe_allow_html=True)
    with c2:
        sec("Validation report (training history)")
        st.dataframe(pd.DataFrame([{"check": k, "value": str(v)} for k, v in val.items()]), hide_index=True, width="stretch")
    sec("Try the data contract live", "Runs the same pandera validation the pipeline uses, right now, on a batch.")
    b1, b2, _ = st.columns([1, 1, 2])
    pick = None
    if b1.button("Validate the real March 2026 batch", width="stretch"):
        pick = "batch_2026-03"
    if b2.button("Validate the corrupt batch", width="stretch"):
        pick = "corrupt_batch"
    if pick:
        from cicd_predictor.data.validate import validate
        df = pd.read_parquet(SHOW / f"data/batches/{pick}.parquet")
        try:
            _, rep = validate(df, min_rows=50)
            st.success(f"PASSED: {rep['rows']:,} rows, failure rate {rep['failure_rate']:.1%}, "
                       f"{rep['repos']} repositories, {rep['start'][:10]} to {rep['end'][:10]}.")
        except ValueError as e:
            st.error("REJECTED: the batch breaks the data contract and would never reach training.")
            st.markdown(contract_errors(str(e)), unsafe_allow_html=True)
    with st.expander("Data contract (pandera schema)"):
        try:
            from cicd_predictor.data.validate import RAW_SCHEMA
            rows = [{"column": c, "type": str(col.dtype), "checks": ", ".join(str(ch) for ch in col.checks) or "-",
                     "nullable": str(col.nullable)} for c, col in RAW_SCHEMA.columns.items()]
            rows += [{"column": "(row-level)", "type": "", "checks": ch.name, "nullable": ""} for ch in RAW_SCHEMA.checks]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        except Exception as e:
            st.info(f"Schema not available: {e}")
    with st.expander("Versioned data and pipeline stages (DVC, dvc.lock)"):
        try:
            import yaml
            lock = yaml.safe_load(lin.get("dvc_lock") or "") or {}
            rows = []
            for name, s in lock.get("stages", {}).items():
                for o in s.get("outs", []) or []:
                    rows.append({"stage": name, "output": o["path"], "md5": str(o.get("md5", ""))[:12],
                                 "size_mb": round(o.get("size", 0) / 1e6, 1)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("`dvc repro` re-runs only the stages whose inputs changed; the hashes pin each data version.")
        except Exception as e:
            st.info(f"dvc.lock not available: {e}")
        b = pd.DataFrame([{"batch": k, **v} for k, v in lin.get("batches", {}).items()])
        if len(b):
            st.markdown("**Incoming batches used by the feedback loop**")
            st.dataframe(b, hide_index=True, width="stretch")


# ---------------------------------------------------------------- Models & experiments
def render_models(model: dict | None):
    st.markdown(CSS, unsafe_allow_html=True)
    lin = load_json("lineage.json") or {}
    exp = load_json("experiments.json") or {}
    meta = production_meta()
    comp = current_comparison()
    if len(comp):
        trained = str(meta.get("trained_at", ""))[:10]
        sec("Model comparison: the training run behind the live model",
            f"Trained {trained} on data version <code>{meta.get('data_version', '?')}</code>. Same data and time-based "
            "split for every model; chosen on the <b>validation</b> slice, the test set (newest 20%, never used to "
            "choose) is reported once. Updated automatically by every retrain that promotes a model.")
        comp = comp.copy()
        comp["label"] = comp["model"].map(pretty)
        long = comp.melt(id_vars="label", value_vars=["val_pr_auc", "pr_auc", "roc_auc", "f1"], var_name="metric")
        long["metric"] = long["metric"].map({"val_pr_auc": "PR-AUC (validation)", "pr_auc": "PR-AUC (test)",
                                             "roc_auc": "ROC-AUC (test)", "f1": "F1 (test)"})
        fig = px.bar(long, x="metric", y="value", color="label", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#cbd5e1", "#93c5fd", "#4f46e5", "#f59e0b", "#10b981"])
        fig.update_layout(height=380, legend_title_text="", yaxis_range=[0, 1], margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_title="", yaxis_title="")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        best = comp.sort_values("val_pr_auc", ascending=False).iloc[0]
        base = comp[comp["model"].str.startswith("baseline")]
        base_pr = float(base["pr_auc"].iloc[0]) if len(base) else None
        st.markdown(
            f"<div class='desc'><b>Why {best['label']}:</b> it had the best validation PR-AUC "
            f"({best['val_pr_auc']:.3f}) and answers in {best['latency_p95_ms']:.0f} ms (p95), inside the 50 ms budget. "
            f"On the unseen test set it reaches PR-AUC {best['pr_auc']:.3f} and ROC-AUC {best['roc_auc']:.3f}"
            + (f", against {base_pr:.3f} for the simple no-ML rule" if base_pr is not None else "")
            + f" and {best['base_rate']:.2f} for random guessing. PR-AUC is the main metric because failures are rare. "
            "The ML models are close, so the winner can change between retrains; the promotion gate makes sure a new "
            "winner only goes live if it beats the current model on the same latest data.</div>",
            unsafe_allow_html=True)
        first = pd.DataFrame(lin.get("stages", {}).get("model_comparison", []))
        if len(first):
            f0 = first.sort_values("val_pr_auc", ascending=False).iloc[0]
            if f0["model"] != best["model"]:
                st.markdown(f"<div class='note'>The very first training run (data up to Feb 2026) picked "
                            f"<b>{pretty(f0['model'])}</b> by the same rule; it is shown under "
                            "<i>Recorded demo run</i> below.</div>", unsafe_allow_html=True)
        with st.expander("Full comparison table"):
            st.dataframe(comp.drop(columns=["label"]), hide_index=True, width="stretch")

    sec("Live model registry: every automated retrain",
        "Each weekly retrain registers its candidate and the promotion gate decides. Copied from the MLflow "
        "registry by every retrain pull request, so this table grows by itself.")
    dec = live_log("decisions.jsonl")
    if dec:
        cur = meta.get("registry_version")
        rows = [{"version": 1, "model": "Random Forest", "decision": "promoted", "why": "initial production model",
                 "candidate test PR-AUC": None, "production PR-AUC (same data)": None, "date": "", "data version": ""}]
        for d in dec:
            rows.append({"version": d.get("candidate_version"), "model": pretty(d.get("candidate", "")),
                         "decision": d.get("decision"), "why": d.get("reason"),
                         "candidate test PR-AUC": d.get("candidate_metrics", {}).get("pr_auc"),
                         "production PR-AUC (same data)": d.get("production_metrics", {}).get("pr_auc"),
                         "date": str(d.get("timestamp", ""))[:10], "data version": d.get("data_version", "")})
        reg = pd.DataFrame(rows)
        reg["live now"] = reg["version"].map(lambda v: "✅" if v == cur else "")
        st.dataframe(reg, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ["candidate test PR-AUC", "production PR-AUC (same data)"]})
    else:
        st.info("No automated retrain recorded yet.")
    if model:
        st.markdown(f"<div class='note'>The live API serves <b>v{model.get('registry_version')}</b> "
                    f"({pretty(model.get('model_name', ''))}, MLflow run <code>{model.get('mlflow_run_id')}</code>, "
                    f"data version <code>{model.get('data_version')}</code>).</div>", unsafe_allow_html=True)

    st.markdown("<div class='sec'>Recorded demo run (clean start)</div><div class='note' style='margin:-6px 0 10px 0'>"
                "A separate, reproducible recording made by <code>scripts/build_showcase.py</code> from a clean start: "
                "the first training run, then the four feedback-loop batches shown on the Feedback loop tab. Its "
                "version numbers are its own and differ from the live registry above.</div>", unsafe_allow_html=True)
    first = pd.DataFrame(lin.get("stages", {}).get("model_comparison", []))
    if len(first):
        with st.expander("First training run: model comparison (data up to Feb 2026)"):
            st.dataframe(first, hide_index=True, width="stretch")
    vers = pd.DataFrame(exp.get("versions", []))
    runs = {r["run_id"]: r for r in exp.get("runs", [])}
    if len(vers):
        vers["model"] = vers["run_id"].map(lambda r: runs.get(r, {}).get("params", {}).get("model", ""))
        vers["data_version"] = vers["run_id"].map(lambda r: runs.get(r, {}).get("tags", {}).get("data_version", ""))
        vers["test_pr_auc"] = vers["run_id"].map(lambda r: round(runs.get(r, {}).get("metrics", {}).get("pr_auc", 0), 3))
        vers["gate"] = vers["tags"].map(lambda t: t.get("gate_decision", ""))
        vers["why"] = vers["tags"].map(lambda t: t.get("gate_reason", ""))
        vers["aliases"] = vers["aliases"].map(", ".join)
        with st.expander("Recorded registry versions"):
            st.dataframe(vers[["version", "model", "gate", "why", "aliases", "test_pr_auc", "data_version", "created",
                               "run_id"]], hide_index=True, width="stretch")
    sec("Experiment runs (MLflow, recorded demo run)")
    rr = []
    for r in exp.get("runs", []):
        m = r["metrics"]
        rr.append({"started": r["start"][:19].replace("T", " "), "run": r["name"],
                   "parent": runs.get(r["parent"], {}).get("name", "") if r["parent"] else "",
                   "trigger": r["tags"].get("trigger", ""), "data_version": r["tags"].get("data_version", ""),
                   "val_pr_auc": m.get("val_pr_auc"), "test_pr_auc": m.get("pr_auc"), "f1": m.get("f1"),
                   "p95_ms": m.get("latency_p95_ms"), "run_id": r["run_id"]})
    if rr:
        st.dataframe(pd.DataFrame(rr).round(4), hide_index=True, width="stretch")
    if model:
        with st.expander("Production model card (from the live API)"):
            st.json(model, expanded=False)


# ---------------------------------------------------------------- Monitoring
def _replay(api, name: str):
    df = pd.read_parquet(SHOW / f"traffic/{name}.parquet")
    cols = ["repo", "workflow", "event", "branch", "actor", "created_at", "run_attempt", "commit_message",
            "files_changed", "additions", "deletions"]
    reqs = []
    for _, r in df.iterrows():
        q = {c: (None if pd.isna(r[c]) else r[c]) for c in cols}
        q |= {"workflow": str(q["workflow"]), "commit_message": q["commit_message"] or "", "run_id": str(r["run_id"]),
              "is_default_branch": bool(r["is_default_branch"]), "branch": q["branch"] or None}
        for k in ("run_attempt", "files_changed", "additions", "deletions"):
            q[k] = int(q[k])
        reqs.append(q)
    bar = st.progress(0.0, text="Sending runs to the API (about a minute on the free plan)...")
    sent = 0
    for i in range(0, len(reqs), 200):
        chunk = reqs[i:i + 200]
        res = api("POST", "/predict/batch", json=chunk)
        if not res:
            break
        fb = [{"prediction_id": p["prediction_id"], "failed": bool(df.iloc[i + j]["conclusion"] == "failure")}
              for j, p in enumerate(res)]
        api("POST", "/feedback/batch", json=fb)
        sent += len(chunk)
        bar.progress(sent / len(reqs), text=f"{sent} of {len(reqs)} runs scored, outcomes reported")
    st.success(f"Sent {sent} runs: each was scored by the API, then its real outcome was reported back.")


def render_monitoring(api):
    st.markdown(CSS, unsafe_allow_html=True)
    sec("Live monitoring of the deployed API",
        "Everything here comes from the running API's own prediction log. Send real runs through it to fill it up: "
        "each run is scored, then its real outcome is reported back, as a CI webhook would do.")
    b1, b2, _ = st.columns([1.2, 1.2, 2])
    if b1.button("▶ Send one real week (2–8 Mar 2026)", width="stretch", type="primary",
                 help="3,416 real runs the model never saw, in time order"):
        _replay(api, "batch_2026-03")
    if b2.button("▶ Send 3,000 drifted runs (simulated)", width="stretch",
                 help="April 2026 runs with simulated drift: new authors, bigger changes, more failures"):
        _replay(api, "drifted_2026-05")
    summ = api("GET", "/monitoring/summary", quiet=True) or {}
    infra = api("GET", "/monitoring/infra", quiet=True) or {}
    sv = api("GET", "/monitoring/savings", quiet=True) or {}
    log = pd.DataFrame(api("GET", "/monitoring/recent?limit=3000", quiet=True) or [])
    conf = float((log["probability"].clip(0, 1).map(lambda p: max(p, 1 - p))).mean()) if len(log) else None
    live = None
    lab = log.dropna(subset=["actual"]) if len(log) else log
    if len(lab) >= 50 and lab["actual"].nunique() == 2:
        from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
        y, pr = lab["actual"].astype(int), lab["predicted"].astype(int)
        live = {"n": len(lab), "pr_auc": average_precision_score(y, lab["probability"]), "f1": f1_score(y, pr),
                "precision": precision_score(y, pr, zero_division=0), "recall": recall_score(y, pr),
                "fail_rate": float(y.mean())}
    m = st.columns(7)
    m[0].metric("Predictions logged", f"{summ.get('n_predictions', 0):,}")
    m[1].metric("Latency p95", f"{summ.get('latency_p95_ms', 0):.1f} ms", help="Per prediction, measured inside the API")
    m[2].metric("API error rate", f"{summ.get('error_rate', 0):.2%}",
                help="Share of requests where the API itself crashed (HTTP 500), e.g. a bug or a missing model. "
                     "It is about the service's health, not about pipelines: a run predicted to FAIL is still a "
                     "successful request, so this should stay at 0%.")
    pfr = summ.get("predicted_failure_rate")
    m[6].metric("Predicted to fail", f"{pfr:.1%}" if pfr is not None else "n/a",
                help="Share of logged pipeline runs the model predicted would fail (last 5,000 predictions).")
    m[3].metric("Mean confidence", f"{conf:.0%}" if conf is not None else "n/a",
                help="Average of max(p, 1 - p) over the last 3,000 predictions: how sure the model is")
    m[4].metric("Live F1", f"{live['f1']:.2f}" if live else "n/a",
                help="Last 3,000 predictions whose real outcome was reported. Test-set F1 was 0.52.")
    m[5].metric("API memory", f"{infra.get('memory_rss_mb', 0):.0f} MB",
                help=f"CPU time {infra.get('cpu_seconds', 0)} s · up {infra.get('uptime_minutes', 0)} min")
    if live:
        st.caption(f"Live quality on the last {live['n']:,} predictions with a known outcome: PR-AUC {live['pr_auc']:.3f}, "
                   f"F1 {live['f1']:.3f}, precision {live['precision']:.3f}, recall {live['recall']:.3f}; real failure "
                   f"rate {live['fail_rate']:.1%}. On the test set: PR-AUC 0.562, F1 0.522.")
    if len(log):
        log = log.sort_values("id")
        c1, c2 = st.columns(2)
        log["latency (rolling mean, ms)"] = log["latency_ms"].rolling(25, min_periods=1).mean()
        f1 = px.line(log, x="id", y="latency (rolling mean, ms)", title="Latency")
        f2 = px.histogram(log, x="probability", nbins=30, title="Predicted failure probability",
                          color_discrete_sequence=["#6366f1"])
        for f in (f1, f2):
            f.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
        c1.plotly_chart(f1, width="stretch")
        c2.plotly_chart(f2, width="stretch")
    else:
        st.info("No predictions logged yet (the free API restarts empty after sleeping). Press a ▶ button above.")
    sec("Data drift (PSI) — live traffic vs training data")
    drift = api("GET", "/monitoring/drift", quiet=True) or {}
    if drift.get("features"):
        fd = pd.DataFrame(drift["features"])
        d1, d2 = st.columns([1, 3])
        d1.metric("Drifted features", f"{drift['n_drifted']} / {len(fd)}")
        d1.metric("Dataset drift", "YES" if drift["dataset_drift"] else "no")
        d1.caption("PSI < 0.1 stable · 0.1–0.25 warn · > 0.25 alert")
        f3 = px.bar(fd, x="feature", y="psi", color="status",
                    color_discrete_map={"ok": "#10b981", "warn": "#f59e0b", "alert": "#dc2626"})
        f3.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
        d2.plotly_chart(f3, width="stretch")
    else:
        st.info(drift.get("message", "Drift needs at least 100 logged predictions."))
    sec("Cost / business KPI (estimate)")
    if sv.get("n_labeled"):
        s = st.columns(4)
        s[0].metric("Failures caught", sv["failures_caught"])
        s[1].metric("False alarms", sv["false_alarms"])
        s[2].metric("Runner minutes saved", sv["minutes_saved_potential"])
        s[3].metric("Cost saved (USD)", sv["cost_saved_potential_usd"])
        st.caption(sv.get("note", "") + f" Net of review time on false alarms: {sv['net_minutes_potential']} min.")
    else:
        st.caption("Appears once real outcomes have been reported.")


# ---------------------------------------------------------------- Feedback loop
def _loop_card(rep: dict):
    def step(color, n, t, d):
        return (f"<div class='step'><div class='dot' style='background:{color}'>{n}</div>"
                f"<div><div class='t'>{t}</div><div class='d'>{d}</div></div></div>")
    G, R, B = "#16a34a", "#dc2626", "#4f46e5"
    s = []
    v = rep.get("validation", {})
    if rep.get("validation_failed"):
        s.append(step(R, 1, "Validate the new data: REJECTED", contract_errors(rep.get("validation_error", ""))))
        s.append(step("#94a3b8", "–", "Stopped", "Nothing ingested; production model unchanged."))
        return "".join(s), ("r", "Stopped at validation")
    s.append(step(G, 1, "Validate the new data: passed", f"{v.get('rows', 0):,} runs, failure rate "
                  f"{v.get('failure_rate', 0):.1%}"))
    lm, d = rep.get("live_metrics", {}), rep.get("drift", {})
    s.append(step(B, 2, f"Score with production model v{rep.get('production_model')}",
                  f"live PR-AUC {lm.get('pr_auc', 0):.3f}, F1 {lm.get('f1', 0):.3f}"))
    trig = rep.get("trigger_reasons") or []
    s.append(step(R if trig else G, 3, "Detect drift / performance drop / label shift",
                  f"{d.get('n_drifted', 0)} feature(s) drifted (PSI). " + ("Triggers: " + "; ".join(trig) if trig
                                                                          else "No trigger.")))
    if not rep.get("retrain_triggered"):
        s.append(step(G, 4, "No retraining needed", "Production model kept; the new runs join the training history."))
        return "".join(s), ("g", "Model kept")
    cm, pm = rep.get("candidate_metrics", {}), rep.get("production_metrics") or {}
    s.append(step(B, 4, "Retrain", f"5 models retrained on history + new data; best: "
                  f"{str(rep.get('candidate_model', '')).replace('_', ' ')}"))
    s.append(step(B, 5, "Revalidate (promotion gate)",
                  f"candidate PR-AUC {cm.get('pr_auc', 0):.3f} / F1 {cm.get('f1', 0):.3f} vs production "
                  f"{pm.get('pr_auc', 0):.3f} / {pm.get('f1', 0):.3f} on the same newest data → "
                  f"{rep.get('decision_reason')}"))
    s.append(step(B, 6, f"New model version: registry v{rep.get('candidate_version')}", "logged in MLflow"))
    if rep.get("decision") == "promoted":
        rl = rep.get("api_reload")
        s.append(step(G, 7, "Redeploy", "Candidate becomes production"
                      + (f"; the running API hot-reloaded it and now serves v{rl.get('version')} ({rl.get('model')})."
                         if isinstance(rl, dict) else ".")))
        return "".join(s), ("g", "New version promoted")
    s.append(step(R, 7, "Reject", "Candidate rejected; production unchanged; the suspect batch is quarantined."))
    return "".join(s), ("r", "Candidate rejected")


def render_loop():
    st.markdown(CSS, unsafe_allow_html=True)
    sec("MLOps feedback loop",
        "New data / performance change → detection → retraining → revalidation → new model version → redeploy or "
        "reject. Below: a recorded end-to-end run over four batches, one after another, each step with its real numbers.")
    st.markdown(flow([("New data", "monthly batch"), ("Validate", "pandera"), ("Detect", "PSI · F1 · label shift"),
                      ("Retrain", "5 models"), ("Revalidate", "promotion gate"), ("New version", "MLflow registry"),
                      ("Deploy or reject", "hot reload / quarantine")]), unsafe_allow_html=True)
    cols = st.columns(2, gap="medium")
    for i, name in enumerate(LOOP_ORDER):
        rep = load_json(f"feedback_loop/{name}.json")
        if not rep:
            continue
        body, (cls, label) = _loop_card(rep)
        with cols[i % 2].container(border=True):
            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                        f"<div class='scn-title'>{i + 1}. {LOOP_TITLES[name]}</div><span class='badge {cls}'>{label}"
                        f"</span></div><div class='note' style='margin:4px 0 6px 0'>{html.escape(rep.get('description', ''))}"
                        f"</div>{body}", unsafe_allow_html=True)
    dec = load_jsonl("feedback_loop/decisions.jsonl")
    if dec:
        with st.expander("Promotion gate decision log"):
            st.dataframe(pd.DataFrame([{"time": d["timestamp"][:19], "decision": d["decision"], "reason": d["reason"],
                                        "candidate": f"{d['candidate']} v{d['candidate_version']}",
                                        "candidate PR-AUC": round(d["candidate_metrics"]["pr_auc"], 3),
                                        "production PR-AUC": round(d["production_metrics"]["pr_auc"], 3)
                                        if d.get("production_metrics") else None} for d in dec]),
                         hide_index=True, width="stretch")
    sec("Run it live", "The same loop runs on GitHub's servers on demand (the free web host has too little memory to "
        "retrain safely). It starts from the deployed model v1 and does not change the deployed app, so it can be "
        "repeated.")
    st.markdown(f"1. Open **[Actions → Feedback loop (live demo)]({GH}/actions/workflows/feedback-loop-demo.yml)**  \n"
                "2. Click **Run workflow**, pick a batch (e.g. `drifted_2026-05`), click **Run workflow**.  \n"
                "3. About 3 minutes later the run's **Summary** shows every step with its numbers; the promoted or "
                "rejected model is attached as an artifact.")
    runs = gh_runs("feedback-loop-demo.yml", 5)
    if runs:
        st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch",
                     column_config={"link": st.column_config.LinkColumn("link", display_text="open")})
    st.caption("Locally: `python scripts/run_feedback_demo.py drifted_2026-05` (or `make demo-drift` against a running API "
               "to see the hot reload).")


# ---------------------------------------------------------------- Unseen data (fresh GitHub runs)
@st.cache_data(show_spinner=False)
def load_external() -> dict | None:
    """reports/external_eval.json, written by scripts/external_eval.py (baked into the image, no API calls)."""
    p = ROOT / "reports" / "external_eval.json"
    return json.loads(p.read_text()) if p.exists() else None


def _bold(text: str) -> str:
    """'**x** rest' -> '<b>x</b> rest', HTML-escaped."""
    parts = html.escape(text).split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


def _newer_model_note(scored_version) -> str:
    """If the retrain loop has since promoted a model trained on these runs, say so: re-scoring it here would leak."""
    p = ROOT / "models" / "production" / "metadata.json"
    cur = json.loads(p.read_text()).get("registry_version") if p.exists() else None
    if cur is None or scored_version is None or cur == scored_version:
        return ""
    return (f"Production is now <b>v{cur}</b>, retrained with these fresh runs, so it is not re-scored on them "
            "(that would be testing on training data); this tab shows how the model it replaced held up. ")


def render_weekly_checks():
    """The live model scored on each new weekly batch before any retraining: unseen data by construction."""
    last = live_json("latest_batch.json")
    hist = live_log("history.jsonl")
    if not last and not hist:
        return
    sec("Latest weekly check: the live model on brand-new runs",
        "Every Monday the retrain workflow collects new runs from GitHub and scores them with the model that is live "
        "<b>before</b> any retraining, so the model has never seen them. Updated automatically by each retrain pull "
        "request.")
    if last and last.get("live_metrics"):
        m, v = last["live_metrics"], last.get("validation", {})
        k = st.columns(5)
        k[0].metric("New runs", f"{v.get('rows', 0):,}", f"{m.get('base_rate', 0):.0%} failed", delta_color="off")
        k[1].metric("ROC-AUC", f"{m['roc_auc']:.2f}")
        k[2].metric("PR-AUC", f"{m['pr_auc']:.2f}")
        k[3].metric("Precision", f"{m['precision']:.0%}")
        k[4].metric("Recall", f"{m['recall']:.0%}")
        st.markdown(f"<div class='note'>Batch <code>{html.escape(str(last.get('batch')))}</code> "
                    f"({str(v.get('start', ''))[:10]} to {str(v.get('end', ''))[:10]}, {v.get('repos', '?')} repos), "
                    f"scored by live model v{last.get('production_model')}. Outcome: "
                    f"{html.escape(str(last.get('action', '')))}.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='note'>Scores for the next weekly batch appear here after the next retrain run.</div>",
                    unsafe_allow_html=True)
    if hist:
        with st.expander(f"All automated runs ({len(hist)})"):
            st.dataframe(pd.DataFrame([{"finished": str(h.get("finished_at", ""))[:16].replace("T", " "),
                                        "batch": h.get("batch"), "retrain triggered": h.get("retrain_triggered"),
                                        "why": "; ".join(h.get("trigger_reasons") or []), "result": h.get("action"),
                                        "candidate version": h.get("candidate_version")} for h in reversed(hist)]),
                         hide_index=True, width="stretch")


def render_unseen():
    st.markdown(CSS, unsafe_allow_html=True)
    render_weekly_checks()
    rep = load_external()
    if not rep:
        st.info("No external evaluation yet. Run `python scripts/external_eval.py evaluate "
                "data/external_eval/fresh_runs_2026-11.csv.gz` to create reports/external_eval.json.")
        return
    o, t, g = rep["overall"], rep["original_test"], rep.get("by_group", {})
    w0, w1 = rep["window"][0][:10], rep["window"][1][:10]
    sec(f"Deep evaluation on fresh GitHub runs (one-off, model v{rep['model'].get('registry_version')})",
        f"<b>{rep['n_collected']:,}</b> real GitHub Actions runs from <b>{w0}</b> to <b>{w1}</b>, collected from the "
        "GitHub API months after the training data ends, scored by the unchanged production model "
        f"(v{rep['model'].get('registry_version')}, threshold {rep['threshold']:.2f}). "
        f"{_newer_model_note(rep['model'].get('registry_version'))}"
        f"{len([r for r in rep['by_repo'] if r['group'] == 'seen'])} repos it was trained on (drift over time) and "
        f"{len([r for r in rep['by_repo'] if r['group'] == 'unseen'])} repos it has never seen (generalisation).")
    k = st.columns(4)
    k[0].metric("Fresh runs scored", f"{o['n_runs']:,}", f"{o['base_rate']:.0%} failed (was {t['base_rate']:.0%})",
                delta_color="off")
    k[1].metric("ROC-AUC", f"{o['roc_auc']:.2f}", f"{o['roc_auc'] - t['roc_auc']:+.2f} vs original test")
    k[2].metric("Precision (alerts that were real)", f"{o['precision']:.0%}", f"{o['precision'] - t['precision']:+.0%}")
    k[3].metric("Recall (failures caught)", f"{o['recall']:.0%}", f"{o['recall'] - t['recall']:+.0%}")

    rows = [("Original held-out test", t), ("Fresh: trained repos", g.get("seen", {})),
            ("Fresh: never-seen repos", g.get("unseen", {})), ("Fresh: never-seen, cold start", rep["cold_start_unseen"])]
    table = pd.DataFrame([{"data": n, "runs": m.get("n_runs"), "failure rate": m.get("base_rate"),
                           "ROC-AUC": m.get("roc_auc"), "PR-AUC": m.get("pr_auc"),
                           "PR-AUC lift": (m["pr_auc"] / m["base_rate"]) if m.get("pr_auc") and m.get("base_rate") else None,
                           "precision": m.get("precision"), "recall": m.get("recall"),
                           "baseline PR-AUC": m.get("baseline_pr_auc")} for n, m in rows if m])
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        long = table.melt(id_vars="data", value_vars=["ROC-AUC", "PR-AUC", "precision", "recall"], var_name="metric")
        fig = px.bar(long, x="metric", y="value", color="data", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#cbd5e1", "#4f46e5", "#10b981", "#a7f3d0"])
        fig.update_layout(height=360, legend_title_text="", yaxis_range=[0, 1], margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.15), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", xaxis_title="", yaxis_title="")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        items = "".join(f"<li style='margin-bottom:6px'>{_bold(f.lstrip('- '))}</li>" for f in rep.get("findings", []))
        st.markdown(f"<div class='note'><ul style='margin:0 0 0 18px;padding:0'>{items}</ul></div>",
                    unsafe_allow_html=True)
    st.dataframe(table.style.format({"failure rate": "{:.1%}", "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}",
                                     "PR-AUC lift": "{:.1f}x", "precision": "{:.2f}", "recall": "{:.2f}",
                                     "baseline PR-AUC": "{:.3f}", "runs": "{:,.0f}"}, na_rep="n/a"),
                 hide_index=True, width="stretch")
    st.markdown("<div class='note'>PR-AUC lift = PR-AUC ÷ failure rate (random guessing = 1x); compare lift, not raw "
                "PR-AUC, when failure rates differ. Baseline = the workflow's failure rate over its last 10 runs, no ML. "
                "Cold start = new repos scored from their very first run, with no history yet.</div>",
                unsafe_allow_html=True)

    sec("Per repository")
    per = pd.DataFrame(rep["by_repo"])
    per["group"] = per["group"].map({"seen": "trained on", "unseen": "never seen"})
    cols = [c for c in ["repo", "group", "n_runs", "base_rate", "roc_auc", "pr_auc", "precision", "recall"] if c in per]
    st.dataframe(per[cols].sort_values(["group", "repo"]).rename(columns={"n_runs": "runs", "base_rate": "failure rate"}),
                 hide_index=True, width="stretch",
                 column_config={"failure rate": st.column_config.NumberColumn(format="percent"),
                                **{c: st.column_config.NumberColumn(format="%.2f")
                                   for c in ["roc_auc", "pr_auc", "precision", "recall"]}})

    runs = pd.DataFrame(rep.get("sample_runs", []))
    if len(runs):
        sec("Scored runs (sample)", f"{len(runs)} of the fresh runs, half of them failures, with the model's verdict. "
            "Click a link to open the real run on GitHub.")
        runs["verdict"] = (runs["failure_probability"] >= rep["threshold"]).map({True: "FAIL", False: "PASS"})
        runs["actual"] = runs["actual_failed"].map({1: "failed", 0: "passed"})
        runs["correct"] = (runs["verdict"] == "FAIL") == (runs["actual_failed"] == 1)
        f1, f2 = st.columns(2)
        grp = f1.selectbox("Repos", ["all", "trained on", "never seen"], key="ext_grp")
        out = f2.selectbox("Outcome", ["all", "failed", "passed", "model wrong"], key="ext_out")
        view = runs
        if grp != "all":
            view = view[view["group"] == ("seen" if grp == "trained on" else "unseen")]
        if out == "model wrong":
            view = view[~view["correct"]]
        elif out != "all":
            view = view[view["actual"] == out]
        show = [c for c in ["created_at", "repo", "workflow", "event", "commit_message", "failure_probability",
                            "verdict", "actual", "url"] if c in view]
        st.dataframe(view[show], hide_index=True, width="stretch",
                     column_config={"failure_probability": st.column_config.ProgressColumn(
                                        "P(fail)", min_value=0.0, max_value=1.0, format="%.2f"),
                                    "url": st.column_config.LinkColumn("run", display_text="open")})
    st.markdown(f"<div class='note'>Reproduce: <code>python scripts/external_eval.py evaluate "
                f"data/external_eval/fresh_runs_2026-11.csv.gz --history data/external_eval/history_seed_2026-02.joblib</code>"
                " · method and full numbers in "
                f"<a href='{GH}/blob/main/reports/external_eval.md' target='_blank'>reports/external_eval.md</a>.</div>",
                unsafe_allow_html=True)
