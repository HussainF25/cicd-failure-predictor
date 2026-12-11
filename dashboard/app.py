"""Streamlit dashboard: predictions, model registry, monitoring, drift and the feedback loop.

    API_URL=http://localhost:8000 streamlit run dashboard/app.py
"""
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_tab  # noqa: E402
import showcase_tabs  # noqa: E402

ROOT = Path(os.environ.get("CICD_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
# API_URL wins. On Render, API_HOST is filled in by the Blueprint with the API service's name (which is also its
# public subdomain), so a fresh deploy finds the API without copying URLs by hand.
_host = os.environ.get("API_HOST", "").strip()
API = (os.environ.get("API_URL", "").strip().rstrip("/")
       or (f"https://{_host}.onrender.com" if _host else "http://localhost:8000"))
DB = Path(os.environ.get("PREDICTION_DB", ROOT / "data/monitoring/predictions.db"))
REPORTS = ROOT / "reports"
PROD = ROOT / "models/production"

st.set_page_config(page_title="CI/CD Failure Predictor", page_icon="🚦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1320px; }
.hero { background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #4338ca 100%); color: #fff;
        border-radius: 20px; padding: 26px 32px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(15,23,42,.25); }
.hero h1 { color: #fff; font-size: 2.05rem; font-weight: 800; margin: 0 0 4px 0; letter-spacing: -.02em; }
.hero p { color: #c7d2fe; margin: 0; font-size: 1.02rem; }
.chips { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }
.chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); border-radius: 999px;
        padding: 6px 14px; font-size: .88rem; color: #e0e7ff; }
.chip b { color: #fff; }
.datanote { color: #c7d2fe; font-size: .86rem; margin-top: 14px; line-height: 1.5; max-width: 980px; }
.card { background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(15,23,42,.05); }
.scn-title { font-weight: 700; font-size: 1.05rem; color: #0f172a; margin-bottom: 4px; }
.scn-body { color: #475569; font-size: .92rem; line-height: 1.45; min-height: 64px; }
.scn-meta { color: #64748b; font-size: .8rem; margin-top: 8px; font-family: ui-monospace, monospace; }
.verdict { border-radius: 20px; padding: 26px 30px; color: #fff; display: flex; align-items: center;
           justify-content: space-between; gap: 18px; box-shadow: 0 12px 30px rgba(0,0,0,.12); }
.verdict.fail { background: linear-gradient(120deg, #991b1b, #dc2626 60%, #f97316); }
.verdict.pass { background: linear-gradient(120deg, #065f46, #059669 60%, #10b981); }
.verdict .word { font-size: 3.4rem; font-weight: 800; letter-spacing: .04em; line-height: 1; }
.verdict .sub { font-size: 1.15rem; opacity: .95; margin-top: 8px; font-weight: 500; }
.verdict .pct { font-size: 3.1rem; font-weight: 800; line-height: 1; text-align: right; }
.verdict .pctlbl { font-size: .9rem; opacity: .9; text-align: right; }
.sec { font-size: 1.15rem; font-weight: 700; color: #0f172a; margin: 4px 0 10px 0; }
.reason { display: flex; gap: 12px; align-items: flex-start; padding: 12px 14px; border-radius: 12px;
          margin-bottom: 10px; border: 1px solid #eef2f7; background: #f8fafc; }
.reason .pill { flex: 0 0 auto; font-weight: 700; font-size: .85rem; border-radius: 999px; padding: 4px 10px;
                min-width: 72px; text-align: center; }
.reason.up .pill { background: #fee2e2; color: #b91c1c; }
.reason.down .pill { background: #dcfce7; color: #15803d; }
.reason .t { font-weight: 600; color: #0f172a; font-size: 1.02rem; }
.reason .w { color: #475569; font-size: .92rem; margin-top: 2px; }
.empty { color: #94a3b8; font-style: italic; padding: 8px 2px; }
.desc { background: #f1f5f9; border-left: 5px solid #6366f1; border-radius: 12px; padding: 16px 20px;
        color: #1e293b; font-size: 1.04rem; line-height: 1.6; }
.limits { color: #64748b; font-size: .85rem; margin-top: 10px; }
div[data-testid="stMetricValue"] { font-weight: 700; }
.stButton button[kind="primary"] { background: linear-gradient(120deg, #4338ca, #6366f1); border: 0; font-weight: 600; }
.stButton button[kind="primary"]:hover { background: linear-gradient(120deg, #3730a3, #4f46e5); color: #fff; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


def api(method, path, quiet=False, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=60, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        if not quiet:
            st.error(f"API error on {path}: {e}")
        return None


def read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in p.read_text().splitlines() if line.strip()])


@st.cache_data(ttl=300, show_spinner=False)
def load_catalog() -> dict:
    return (api("GET", "/catalog", quiet=True) or {}).get("repos", {})


# Dataset split (from reports/validation.json, models/production/metadata.json and data/incoming/).
DATA = {"total": 96_258, "repos_total": 30, "train": 43_070, "test": 10_768, "repos_train": 22, "holdout": 42_420}

health = api("GET", "/health") or {}
model = api("GET", "/model") if health.get("model_loaded") else None
chips = [f"API <b>{html.escape(health.get('status', 'down'))}</b>"]
if model:
    chips += [f"Model <b>{model['model_name'].replace('_', ' ').title()} v{model.get('registry_version')}</b>",
              f"Test ROC-AUC <b>{model['metrics']['roc_auc']:.2f}</b>",
              f"Test PR-AUC <b>{model['metrics']['pr_auc']:.2f}</b>"]
chips.append(f"<b>{DATA['total']:,}</b> real GitHub Actions runs")
st.markdown(f"""<div class="hero"><h1>🚦 AI CI/CD Failure Predictor</h1>
<p>Scores a pipeline run <i>before</i> it starts: will it pass or fail? Built on real GitHub Actions history.</p>
<div class="chips">{''.join(f'<span class="chip">{c}</span>' for c in chips)}</div>
<div class="datanote">{DATA['total']:,} runs from {DATA['repos_total']} open-source repositories (public Mendeley dataset).
The model learned from the first {DATA['train']:,} runs (Feb 2025 – Jan 2026, {DATA['repos_train']} repositories) and was
tested on the next {DATA['test']:,}, which it had never seen. The newest {DATA['holdout']:,} runs (Mar – Apr 2026) are kept
back as "new data" for the feedback-loop demo.</div></div>""",
            unsafe_allow_html=True)

tab_how, tab_pipe, tab_pred, tab_data, tab_model, tab_unseen, tab_mon, tab_loop = st.tabs(
    ["🧭 How it works", "🧪 Check a new pipeline", "🔮 Predict", "🗂️ Data pipeline", "📊 Models & experiments",
     "🆕 Unseen data", "📈 Monitoring", "🔁 Feedback loop"])

# One-click demo scenarios. Each uses a real repository/workflow from the training data; the scores were
# checked against the production model for every hour of the week, so the verdict does not depend on
# when the demo is run (see docs/DEMO_SCRIPT.md).
SCENARIOS = [
    {"key": "fail", "title": "🔴 Broken pipeline, risky change",
     "body": "strapi/strapi, \"Deploy contributor doc\" pipeline: it failed its last 10 runs, and now gets a "
             "970-line work-in-progress push from an author whose runs often fail.",
     "inputs": dict(repo="strapi/strapi", wf="39957485", actor="Adzouz", event="push", default_branch=True,
                    rerun=False, msg="wip: fix broken tests", add=850, dele=120, files=25, sens="balanced")},
    {"key": "pass", "title": "🟢 Healthy pipeline, small docs fix",
     "body": "docker/cli, \"codeql\" pipeline: it passed its last 10 runs, and now gets a 7-line docs "
             "pull request from a maintainer with thousands of clean runs.",
     "inputs": dict(repo="docker/cli", wf="1895642", actor="thaJeztah", event="pull_request", default_branch=False,
                    rerun=False, msg="Update docs", add=5, dele=2, files=1, sens="balanced")},
    {"key": "flaky", "title": "🟠 Flaky nightly tests, manual run",
     "body": "duckdb/duckdb, \"NightlyTests\" pipeline: it failed 7 of its last 10 runs. A maintainer with a solid "
             "record starts it by hand after a 380-line change.",
     "inputs": dict(repo="duckdb/duckdb", wf="61151043", actor="Mytherin", event="workflow_dispatch",
                    default_branch=True, rerun=False, msg="Nightly run: storage format changes", add=300, dele=80,
                    files=12, sens="balanced")},
]
EVENTS = ["push", "pull_request", "schedule", "workflow_dispatch"]
EVENT_LABELS = {"push": "Push", "pull_request": "Pull request", "schedule": "Scheduled", "workflow_dispatch": "Manual"}


def apply_scenario(inputs: dict):
    for k, v in inputs.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["in_manual"] = False
    st.session_state["run_now"] = True


def wf_label(w: dict) -> str:
    name = w.get("name") or f"Workflow #{w['id']} (name not available)"
    n, k = w["recent_runs"], w["recent_failures"]
    rec = "no recent runs" if not n else ("passed all of last %d" % n if k == 0 else f"failed {k} of last {n}")
    return f"{name}  ·  {rec}"


def reason_html(r: dict) -> str:
    pts = r["impact"] * 100
    return (f"<div class='reason {r['direction']}'><span class='pill'>{pts:+.0f} pts</span>"
            f"<div><div class='t'>{html.escape(r['text'])}</div><div class='w'>{html.escape(r['why'])}</div></div></div>")


def gauge(prob: float, thr: float, fail: bool) -> go.Figure:
    color = "#dc2626" if fail else "#059669"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 44, "color": color}},
        title={"text": "Chance this run fails", "font": {"size": 15, "color": "#475569"}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%"}, "bar": {"color": color, "thickness": 0.3},
               "steps": [{"range": [0, thr * 100], "color": "#ecfdf5"}, {"range": [thr * 100, 100], "color": "#fef2f2"}],
               "threshold": {"line": {"color": "#0f172a", "width": 4}, "thickness": 0.9, "value": thr * 100}}))
    fig.update_layout(height=250, margin=dict(l=25, r=25, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def cause_html(lc: dict, fail: bool) -> str:
    """Likely cause: share of each cause among this pipeline's past failures (from GitHub job names and
    error annotations, classified by cicd_predictor.causes)."""
    rows = "".join(
        f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
        f"<div style='flex:0 0 230px;color:#334155;font-size:.92rem'>{html.escape(b['label'])}</div>"
        f"<div style='flex:1;background:#f1f5f9;border-radius:6px;height:14px'>"
        f"<div style='width:{b['share'] * 100:.0f}%;background:{'#f97316' if i == 0 else '#94a3b8'};"
        f"height:14px;border-radius:6px'></div></div>"
        f"<div style='flex:0 0 44px;text-align:right;font-weight:600;color:#0f172a'>{b['share']:.0%}</div></div>"
        for i, b in enumerate(lc["breakdown"][:5]))
    basis = {"pipeline": "this pipeline's",
             "all_pipelines": "all pipelines' (this one has too little failure history)"}.get(lc["basis"], "past")
    hit = lc.get("backtest_hit_rate")
    check = (f" In a backtest on later failures, this answer was right {hit:.0%} of the time." if hit else "")
    lead = "Likely cause" if fail else "If it does fail, the likely cause"
    return (f"<div class='card' style='padding:16px 18px'><div style='font-size:1.15rem;font-weight:700;"
            f"color:#0f172a'>{lead}: {html.escape(lc['label'].lower())}, {lc['share']:.0%} of {basis} "
            f"{lc['n_failures']} past failures</div><div style='margin-top:10px'>{rows}</div>"
            f"<div style='color:#64748b;font-size:.82rem;margin-top:8px'>Classified from the failed jobs' names "
            f"and GitHub error annotations of past failed runs.{check}</div></div>")


def show_result(res: dict, req: dict):
    prob, thr = res["failure_probability"], res.get("threshold_used", 0.5)
    fail = bool(res.get("alert", res["will_fail"]))
    word, sub = ("FAIL", "This pipeline run is likely to fail") if fail else ("PASS", "This pipeline run is likely to succeed")
    st.markdown(f"""<div class="verdict {'fail' if fail else 'pass'}">
      <div><div class="word">{'✖' if fail else '✔'} {word}</div><div class="sub">{sub}
      {'· alert raised' if fail else '· no alert'}</div></div>
      <div><div class="pct">{prob:.0%}</div><div class="pctlbl">failure probability<br>alert line {thr:.0%}
      ({html.escape(res.get('sensitivity', 'balanced'))})</div></div></div>""", unsafe_allow_html=True)
    st.write("")
    g, m = st.columns([5, 4])
    g.plotly_chart(gauge(prob, thr, fail), width="stretch", config={"displayModeBar": False})
    with m:
        st.write("")
        st.metric("Risk level", res["risk_level"].upper())
        ce = res.get("cost_estimate")
        if ce:
            st.metric("Runner time at risk", f"{ce['expected_wasted_minutes_if_run']} min",
                      help=f"Failure probability × a typical run of {ce['assumptions']['run_minutes']:g} min "
                           f"(${ce['assumptions']['cost_per_minute_usd']}/min). An estimate, not a measurement.")
        st.caption(f"{req['repo']} · workflow {req['workflow']} · {req['actor']}")

    lc = res.get("likely_cause")
    if lc:
        st.markdown("<div class='sec'>🔎 What usually breaks in this pipeline</div>", unsafe_allow_html=True)
        st.markdown(cause_html(lc, fail), unsafe_allow_html=True)

    reasons = res.get("reasons", [])
    up = [r for r in reasons if r["direction"] == "up"]
    down = [r for r in reasons if r["direction"] == "down"]
    first, second = (up, down) if fail else (down, up)
    t1, t2 = (("⬆️ Why it is likely to fail", "⬇️ Working in its favour") if fail
              else ("⬇️ Why it is likely to pass", "⬆️ Small risks the model still sees"))
    st.markdown(f"<div class='sec'>{t1}</div>", unsafe_allow_html=True)
    st.markdown("".join(reason_html(r) for r in first) or "<div class='empty'>Nothing notable</div>",
                unsafe_allow_html=True)
    if second:
        with st.expander(f"{t2} ({len(second)})", expanded=False):
            st.markdown("".join(reason_html(r) for r in second), unsafe_allow_html=True)
    st.markdown("<div class='sec'>What this means</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='desc'>{html.escape(res.get('description', res.get('summary', '')))}</div>",
                unsafe_allow_html=True)
    for n in res.get("notes", []):
        st.info(n)
    real = (showcase_tabs.load_json("reality.json") or {}).get(req["repo"], {}).get(str(req["workflow"]))
    if real:
        rate = real["failed"] / real["runs"]
        st.markdown("<div class='sec'>Reality check</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='desc' style='border-left-color:#0ea5e9'>In the {real['runs']} runs this pipeline made "
                    f"next ({real['first'][:10]} to {real['last'][:10]}, data the model never saw), "
                    f"<b>{real['failed']} failed ({rate:.0%})</b>; {real['next10_failed']} of its first 10 failed. "
                    "This is the pipeline's real record afterwards, not the outcome of this exact made-up change."
                    "</div>", unsafe_allow_html=True)
    with st.expander("API request and response (JSON)"):
        st.code(json.dumps({"request": req, "response": res}, indent=2, default=str), language="json")
    st.markdown("<div class='limits'>How the reasons are found: each factor is swapped for the value of a typical "
                "run and the model is scored again; the change in score is shown in points (pts). "
                f"Prediction id {res['prediction_id']} · model v{res['model_version']}.</div>",
                unsafe_allow_html=True)


with tab_pred:
    st.markdown("<div class='sec'>Try a scenario</div>", unsafe_allow_html=True)
    cols = st.columns(len(SCENARIOS))
    for col, s in zip(cols, SCENARIOS, strict=True):
        with col.container(border=True):
            i = s["inputs"]
            st.markdown(f"<div class='scn-title'>{s['title']}</div><div class='scn-body'>{html.escape(s['body'])}</div>"
                        f"<div class='scn-meta'>{i['repo']} · #{i['wf']} · {i['actor']}</div>", unsafe_allow_html=True)
            st.button("Run this scenario", key=f"scn_{s['key']}", on_click=apply_scenario, args=(i,),
                      width="stretch", type="primary")

    catalog = load_catalog()
    for k, v in dict(in_actor="new-contributor", in_event="push", in_msg="Update docs", in_add=20, in_dele=5,
                     in_files=2, in_default_branch=True, in_rerun=False, in_sens="balanced", in_manual=False,
                     in_mrepo="docker/cli", in_mwf="1895642").items():
        st.session_state.setdefault(k, v)
    left, right = st.columns([5, 7], gap="large")
    with left, st.container(border=True):
        st.markdown("<div class='sec'>Pipeline run</div>", unsafe_allow_html=True)
        manual = st.session_state.get("in_manual", False) or not catalog
        if catalog:
            repos = list(catalog)
            if st.session_state.get("in_repo") not in repos:
                st.session_state["in_repo"] = "docker/cli" if "docker/cli" in repos else repos[0]
            repo_sel = st.selectbox("Repository", repos, key="in_repo", disabled=manual,
                                    help="The repositories the model has run history for.")
            wfs = {w["id"]: w for w in catalog[repo_sel]}
            if st.session_state.get("in_wf") not in wfs:
                st.session_state["in_wf"] = next(iter(wfs))
            wf_help = ("Each GitHub Actions workflow keeps its own track record. Names are today's names on GitHub; "
                       "a few workflows were removed or renamed since, so only their id is shown.")
            wf_sel = st.selectbox("Workflow (pipeline)", list(wfs), key="in_wf", format_func=lambda k: wf_label(wfs[k]),
                                  disabled=manual, help=wf_help)
        else:
            st.warning("Could not load the repository list from the API; enter the repository by hand below.")
        a1, a2 = st.columns(2)
        actor = a1.text_input("Author (GitHub login)", key="in_actor",
                              help="Authors seen in training get their real track record; a new name gets the average.")
        event = a2.selectbox("Trigger", EVENTS, key="in_event", format_func=EVENT_LABELS.get)
        msg = st.text_input("Commit message", key="in_msg")
        b1, b2, b3 = st.columns(3)
        additions = b1.number_input("Lines added", 0, 10**6, key="in_add")
        deletions = b2.number_input("Lines deleted", 0, 10**6, key="in_dele")
        files = b3.number_input("Files changed", 1, 10**4, key="in_files")
        c1, c2 = st.columns(2)
        default_branch = c1.checkbox("On the default branch", key="in_default_branch")
        rerun = c2.checkbox("Re-run of a failed attempt", key="in_rerun")
        sensitivity = st.radio("Alert sensitivity", ["strict", "balanced", "sensitive"], key="in_sens",
                               horizontal=True, help="strict: fewer false alarms, misses more failures. "
                                                     "sensitive: catches more failures, more false alarms.")
        with st.expander("Advanced: type a repository and workflow id by hand"):
            st.checkbox("Use the values below instead of the lists above", key="in_manual")
            m_repo = st.text_input("Repository (owner/name)", key="in_mrepo")
            m_wf = st.text_input("Workflow id", key="in_mwf",
                                 help="Numeric GitHub workflow id. Ids the model has never seen are scored without history.")
        go_btn = st.button("Predict", type="primary", width="stretch")

    with right:
        run_now = st.session_state.pop("run_now", False)
        if go_btn or run_now:
            use_manual = st.session_state.get("in_manual", False) or not catalog
            req = {"repo": m_repo if use_manual else repo_sel, "workflow": m_wf if use_manual else wf_sel,
                   "event": event, "is_default_branch": default_branch, "actor": actor or "unknown",
                   "run_attempt": 2 if rerun else 1, "commit_message": msg, "additions": int(additions),
                   "deletions": int(deletions), "files_changed": int(files), "sensitivity": sensitivity}
            with st.spinner("Scoring the run..."):
                res = api("POST", "/predict", json=req)
            if res:
                st.session_state["last"] = (res, req)
        if "last" in st.session_state:
            show_result(*st.session_state["last"])
        else:
            st.markdown("<div class='card' style='text-align:center;padding:60px 20px;color:#64748b'>"
                        "<div style='font-size:3rem'>🚦</div><div style='font-size:1.1rem;font-weight:600;"
                        "color:#0f172a'>Pick a scenario above or fill in a run</div>"
                        "<div>The verdict, the reasons and a plain-language explanation appear here.</div></div>",
                        unsafe_allow_html=True)

with tab_how:
    showcase_tabs.render_how(api, health, model, API)
with tab_pipe:
    pipeline_tab.render(api)
with tab_data:
    showcase_tabs.render_data()
with tab_model:
    showcase_tabs.render_models(model)
with tab_unseen:
    showcase_tabs.render_unseen()
with tab_mon:
    showcase_tabs.render_monitoring(api)
with tab_loop:
    showcase_tabs.render_loop()
