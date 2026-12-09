"""Look and feel for the dashboard: colours, badges, cards, the pipeline diagram, explainer boxes,
charts used on several pages, and the plain-English glossary."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

GOOD, WARN, BAD, INFO, IDLE = "#16a34a", "#d97706", "#dc2626", "#2563eb", "#6b7280"
LEVEL_COLOUR = {"good": GOOD, "warn": WARN, "bad": BAD, "info": INFO, "idle": IDLE}
LEVEL_ICON = {"good": "✅", "warn": "⚠️", "bad": "⛔", "info": "ℹ️", "idle": "⏸️"}
RISK_LEVEL = {"low": "good", "medium": "warn", "high": "bad"}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px;}
.hero {background: linear-gradient(120deg,#1e3a8a 0%,#2563eb 60%,#0ea5e9 100%); color: white;
       padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0 0 .3rem 0; font-size: 1.9rem;}
.hero p {color: #e0e7ff; margin: 0; font-size: 1.05rem;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .9rem 1rem; height: 100%;
       border-left: 6px solid var(--c); background: rgba(128,128,128,.04);}
.card .t {font-size: .82rem; opacity: .75; text-transform: uppercase; letter-spacing: .03em;}
.card .v {font-size: 1.55rem; font-weight: 700; margin: .15rem 0;}
.card .s {font-size: .88rem; opacity: .85;}
.badge {display: inline-block; padding: .12rem .6rem; border-radius: 999px; color: white; font-weight: 600;
        font-size: .8rem; background: var(--c); margin-right: .3rem;}
.explain {border-radius: 10px; padding: .7rem .95rem; margin: .4rem 0 .9rem 0; font-size: .93rem;
          background: rgba(37,99,235,.08); border: 1px solid rgba(37,99,235,.25);}
.explain b.h {color: #2563eb;}
.flow {display: flex; flex-wrap: wrap; align-items: stretch; gap: .35rem; margin: .4rem 0 1rem 0;}
.step {flex: 1 1 0; min-width: 150px; border-radius: 12px; padding: .7rem .7rem; text-align: center;
       border: 2px solid var(--c); background: rgba(128,128,128,.04);}
.step .i {font-size: 1.5rem;} .step .n {font-weight: 700; font-size: .95rem; margin: .15rem 0;}
.step .d {font-size: .78rem; opacity: .85; line-height: 1.25;}
.arrow {align-self: center; font-size: 1.3rem; opacity: .5;}
.reason {border-radius: 10px; padding: .55rem .8rem; margin: .3rem 0; border-left: 6px solid var(--c);
         background: rgba(128,128,128,.05);}
.verdict {border-radius: 14px; padding: 1rem 1.2rem; color: white; background: var(--c); margin-bottom: .6rem;}
.verdict .big {font-size: 1.6rem; font-weight: 800;} .verdict .small {font-size: 1rem; opacity: .95;}
.timeline {border-left: 3px solid rgba(128,128,128,.35); margin-left: .5rem; padding-left: 1rem;}
.tl {margin-bottom: .45rem;} .tl .dot {margin-left: -1.55rem; margin-right: .45rem;}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def explain(text: str):
    """A 'What this means' box, shown only when explain mode is on (sidebar switch)."""
    if st.session_state.get("explain_mode", True):
        st.markdown(f"<div class='explain'><b class='h'>💡 What this means</b><br>{text}</div>",
                    unsafe_allow_html=True)


def badge(text: str, level: str = "info") -> str:
    return f"<span class='badge' style='--c:{LEVEL_COLOUR[level]}'>{esc(text)}</span>"


def card(title: str, value, sub: str = "", level: str = "info"):
    st.markdown(f"<div class='card' style='--c:{LEVEL_COLOUR[level]}'><div class='t'>{esc(title)}</div>"
                f"<div class='v'>{esc(value)}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def flow(steps: list[dict]):
    """Horizontal pipeline: each step dict has icon, name, detail, level."""
    parts = []
    for i, s in enumerate(steps):
        if i:
            parts.append("<div class='arrow'>➜</div>")
        parts.append(f"<div class='step' style='--c:{LEVEL_COLOUR[s['level']]}'><div class='i'>{s['icon']}</div>"
                     f"<div class='n'>{LEVEL_ICON[s['level']]} {esc(s['name'])}</div>"
                     f"<div class='d'>{s['detail']}</div></div>")
    st.markdown("<div class='flow'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def timeline(items: list[tuple[str, str]]):
    """Vertical list of (level, html text) steps."""
    rows = "".join(f"<div class='tl'><span class='dot'>{LEVEL_ICON[lv]}</span>{t}</div>" for lv, t in items)
    st.markdown(f"<div class='timeline'>{rows}</div>", unsafe_allow_html=True)


def level_for(value: float, good: float, warn: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "good" if value >= good else "warn" if value >= warn else "bad"
    return "good" if value <= good else "warn" if value <= warn else "bad"


def risk_gauge(prob: float, threshold: float) -> go.Figure:
    medium = threshold * 0.6
    high = max(threshold, 0.6)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", domain={"x": [0.1, 0.9], "y": [0, 1]}, value=prob * 100, number={"suffix": "%", "font": {"size": 44}},
        title={"text": "Chance this run fails"},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%"}, "bar": {"color": "#111827", "thickness": 0.25},
               "steps": [{"range": [0, medium * 100], "color": "#bbf7d0"},
                         {"range": [medium * 100, high * 100], "color": "#fde68a"},
                         {"range": [high * 100, 100], "color": "#fecaca"}],
               "threshold": {"line": {"color": BAD, "width": 4}, "value": threshold * 100}}))
    fig.update_layout(height=270, margin=dict(l=45, r=45, t=50, b=10))
    return fig


def waterfall(base: float, factors: list[dict], final: float) -> go.Figure:
    """SHAP waterfall: starting point -> each factor's push -> final probability (percentage points)."""
    shown = sum(f["impact"] for f in factors)
    rest = final - base - shown
    names = [f["title"] for f in factors] + (["All other inputs"] if abs(rest) > 0.002 else [])
    values = [base] + [f["impact"] for f in factors] + ([rest] if abs(rest) > 0.002 else [])
    labels = [f"Starting point  {base:.0%}"] + [f"{n}  {v * 100:+.1f}" for n, v in zip(names, values[1:], strict=False)]
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute"] + ["relative"] * (len(values) - 1) + ["total"],
        y=labels + [f"Final prediction  {final:.0%}"], x=[v * 100 for v in values] + [final * 100],
        textposition="none", increasing={"marker": {"color": BAD}}, decreasing={"marker": {"color": GOOD}},
        totals={"marker": {"color": INFO}}, connector={"line": {"color": "rgba(128,128,128,.4)"}},
        cliponaxis=False))
    fig.update_layout(height=80 + 42 * (len(labels) + 1), margin=dict(l=10, r=20, t=10, b=30),
                      xaxis_title="Failure probability (%)", yaxis={"autorange": "reversed"}, showlegend=False,
                      xaxis={"range": [0, 100]})
    return fig


GLOSSARY = {
    "CI/CD pipeline": "The automatic checks (build, tests, deploy) that run every time a developer pushes code. "
                      "When one fails, the team is blocked until someone fixes it.",
    "Prediction / failure probability": "The model's estimate, from 0% to 100%, that a run will fail, made "
                                        "before the run starts.",
    "Threshold": "The cut-off above which we say 'this run will fail'. It was chosen on validation data to "
                 "balance catching failures against false alarms.",
    "Precision": "Of the runs we warned about, how many really failed. High precision = few false alarms.",
    "Recall": "Of the runs that really failed, how many we warned about. High recall = few missed failures.",
    "F1 score": "One number that balances precision and recall (their harmonic mean). 1.0 is perfect.",
    "PR-AUC": "How well the model ranks failing runs above passing ones, over all thresholds. A model that "
              "guesses scores about the failure rate (~0.10 here), so 0.56 is more than 5x better than chance.",
    "ROC-AUC": "The chance that a random failing run gets a higher risk score than a random passing run. "
               "0.5 = coin flip, 1.0 = perfect.",
    "Baseline": "A simple rule with no machine learning ('the risk is this workflow's recent failure rate'). "
                "The ML models must beat it to be worth using.",
    "SHAP": "A standard method that splits one prediction into the contribution of each input, so we can say "
            "why the model gave this score. Red bars push the risk up, green bars push it down.",
    "Feature": "One input the model looks at, such as the number of lines changed or the author's failure rate.",
    "Data drift (PSI)": "A check that today's runs look like the runs the model was trained on. PSI below 0.1 "
                        "= stable, 0.1 to 0.25 = moderate change, above 0.25 = big change.",
    "Latency (p95)": "How long a prediction takes. p95 = 95% of requests are faster than this.",
    "Feedback loop": "When real outcomes arrive, the system checks quality and drift, retrains if needed, and only "
                     "replaces the live model if the new one passes the quality gate.",
    "Quality gate": "Automatic rules a new model must pass before going live: PR-AUC and F1 at least 0.45, "
                    "p95 latency at most 50 ms, and better than the current model.",
    "Model registry (MLflow)": "A versioned store of every trained model, with its metrics and which one is live.",
}
