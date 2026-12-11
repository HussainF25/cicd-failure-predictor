"""Dashboard tab: check a brand-new pipeline (GitHub Actions workflow file) before it ever runs.

Kept in its own module so the main dashboard only needs two lines to include it.
"""
from __future__ import annotations

import html
import re

import streamlit as st

STYLE = """<style>
.verdict.risky { background: linear-gradient(120deg, #92400e, #d97706 60%, #f59e0b); }
.pc-note { background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 12px; padding: 12px 16px; color: #1e293b;
           font-size: .95rem; margin-bottom: 14px; }
.pc-f { border-radius: 12px; padding: 12px 14px; margin-bottom: 10px; border: 1px solid #eef2f7; background: #f8fafc; }
.pc-f .h { display: flex; gap: 10px; align-items: center; font-weight: 600; color: #0f172a; font-size: 1.02rem; }
.pc-f .pill { font-weight: 700; font-size: .78rem; border-radius: 999px; padding: 3px 10px; min-width: 64px;
              text-align: center; }
.pc-f.error .pill { background: #fee2e2; color: #b91c1c; }
.pc-f.warning .pill { background: #fef3c7; color: #b45309; }
.pc-f.tip .pill { background: #e0f2fe; color: #0369a1; }
.pc-f .w { color: #475569; font-size: .92rem; margin-top: 4px; }
.pc-f .fx { color: #166534; font-size: .92rem; margin-top: 2px; }
.pc-f .loc { color: #94a3b8; font-size: .8rem; font-weight: 500; }
</style>"""

LOOK = {"WILL FAIL": ("fail", "✖ WILL FAIL", "This pipeline will not run as written"),
        "RISKY": ("risky", "⚠ RISKY", "It should run, but has common causes of failure"),
        "LOOKS HEALTHY": ("pass", "✔ HEALTHY", "Built the way a well-run pipeline should be")}
PILL = {"error": "ERROR", "warning": "RISK", "tip": "TIP"}
EXAMPLE_LABELS = {"healthy": "🟢 Well-built pipeline", "risky": "🟠 Risky pipeline", "broken": "🔴 Broken pipeline"}


def _md(text: str) -> str:
    """Escape, then show `code` spans as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text))


def _finding_html(f: dict) -> str:
    loc = f" <span class='loc'>{_md(f['where'])}</span>" if f.get("where") else ""
    return (f"<div class='pc-f {f['severity']}'><div class='h'><span class='pill'>{PILL[f['severity']]}</span>"
            f"<span>{_md(f['title'])}</span>{loc}</div><div class='w'>Why: {_md(f['message'])}</div>"
            f"<div class='fx'>Fix: {_md(f['fix'])}</div></div>")


def _show(res: dict):
    cls, word, sub = LOOK[res["verdict"]]
    st.markdown(f"""<div class="verdict {cls}"><div><div class="word">{word}</div>
      <div class="sub">{sub}</div></div>
      <div><div class="pct">{res['risk_score']}</div><div class="pctlbl">risk score<br>out of 100</div></div></div>""",
                unsafe_allow_html=True)
    st.write("")
    c = res["counts"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Errors (will fail)", c["error"])
    m2.metric("Risks", c["warning"])
    m3.metric("Tips", c["tip"])
    st.markdown(f"<div class='sec'>{html.escape(res['headline'])}</div>", unsafe_allow_html=True)
    main = [f for f in res["findings"] if f["severity"] != "tip"]
    tips = [f for f in res["findings"] if f["severity"] == "tip"]
    st.markdown("".join(map(_finding_html, main)) or "<div class='empty'>No errors or risks found.</div>",
                unsafe_allow_html=True)
    if tips:
        with st.expander(f"Good-practice tips ({len(tips)})", expanded=not main):
            st.markdown("".join(map(_finding_html, tips)), unsafe_allow_html=True)
    lint = res.get("stats", {}).get("actionlint")
    st.markdown(f"<div class='limits'>Method: {html.escape(res['method'])}. Errors add 40 points, risks 10, tips 3 "
                f"(capped at 100). actionlint {'was' if lint else 'was not'} available for extra checks.</div>",
                unsafe_allow_html=True)


def render(api):
    """Draw the tab. `api(method, path, quiet=False, **kw)` is the dashboard's API helper."""
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown("<div class='pc-note'><b>For a brand-new pipeline.</b> Paste a GitHub Actions workflow file "
                "(<code>.github/workflows/*.yml</code>) and the app reviews how it is built: will it run at all, "
                "and does it follow the steps and practices that keep pipelines green? This is a <b>rule-based "
                "check of the file</b> and uses <b>no run history</b>. The Predict tab is different: it scores a "
                "run of a pipeline we already have history for.</div>", unsafe_allow_html=True)
    got = api("GET", "/pipeline/examples", quiet=True) or {}
    examples = {k: got[k] for k in EXAMPLE_LABELS if k in got} | {k: v for k, v in got.items() if k not in EXAMPLE_LABELS}
    st.session_state.setdefault("pc_yaml", examples.get("risky", ""))
    if examples:
        cols = st.columns(len(examples))
        for col, (name, text) in zip(cols, examples.items(), strict=True):
            if col.button(EXAMPLE_LABELS.get(name, name), key=f"pc_ex_{name}", width="stretch"):
                st.session_state["pc_yaml"] = text
                st.session_state["pc_run"] = True
    left, right = st.columns([5, 7], gap="large")
    with left:
        up = st.file_uploader("Upload a workflow file", type=["yml", "yaml"], key="pc_upload")
        if up is not None and st.session_state.get("pc_uploaded") != up.name:
            st.session_state["pc_yaml"] = up.getvalue().decode("utf-8", errors="replace")
            st.session_state["pc_uploaded"] = up.name
        st.text_area("Workflow YAML", key="pc_yaml", height=460)
        go_btn = st.button("Check this pipeline", type="primary", width="stretch", key="pc_go")
    with right:
        if go_btn or st.session_state.pop("pc_run", False):
            with st.spinner("Reviewing the workflow..."):
                res = api("POST", "/pipeline/check", json={"yaml": st.session_state["pc_yaml"]})
            if res:
                st.session_state["pc_last"] = res
        if "pc_last" in st.session_state:
            _show(st.session_state["pc_last"])
        else:
            st.markdown("<div class='card' style='text-align:center;padding:60px 20px;color:#64748b'>"
                        "<div style='font-size:3rem'>🧪</div><div style='font-size:1.1rem;font-weight:600;"
                        "color:#0f172a'>Pick an example or paste a workflow</div>"
                        "<div>The verdict, the problems found and how to fix them appear here.</div></div>",
                        unsafe_allow_html=True)
