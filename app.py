"""Minimal Streamlit UI that handles both pauses.  Run: streamlit run app.py"""
from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph, default_store

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_graph():
    # One compiled graph per server: its MemorySaver keeps paused threads between reruns
    return build_graph(store=default_store())


graph = get_graph()
ss = st.session_state
ss.setdefault("thread", None)
ss.setdefault("result", None)
ss.setdefault("trace", [])


def run(inp):
    cfg = {"configurable": {"thread_id": ss.thread, "user_id": ss.get("user", "default")}}
    with st.status("Agent running…", expanded=True) as status:
        for chunk in graph.stream(inp, cfg, stream_mode="updates"):
            for node in chunk:
                if node != "__interrupt__":
                    ss.trace.append(node)
                    st.write(f"✓ {node}")
        status.update(label="Paused for your input" if graph.get_state(cfg).next else "Done", state="complete")
    snap = graph.get_state(cfg)
    ss.result = {"interrupt": snap.interrupts[0].value if snap.interrupts else None, "values": snap.values}


st.title("🔎 Talent Market Scout")
st.caption("Hiring request → clarifying questions → live Adzuna postings → evidence-backed market brief")

with st.sidebar:
    ss.user = st.text_input("User id (for remembered preferences)", value=ss.get("user", "default"))
    review = st.checkbox("Let me approve the search plan before fetching", value=False)
    if ss.trace:
        st.markdown("**Nodes run:** " + " → ".join(ss.trace))

with st.form("request"):
    req = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore   or   Engineer, Texas")
    if st.form_submit_button("Scout the market") and req.strip():
        ss.thread, ss.trace = str(uuid.uuid4()), []
        run({"request": req.strip(), "review_plan": review})

res = ss.result
if res and res["interrupt"]:
    p = res["interrupt"]
    if p["kind"] == "clarify":
        st.subheader("The agent needs a little more detail")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"a{i}") for i, q in enumerate(p["questions"])]
            if st.form_submit_button("Continue"):
                run(Command(resume=answers))
                st.rerun()
    else:
        st.subheader("Approve the search plan")
        with st.form("plan"):
            edited = st.text_area("Plan (edit the JSON if needed)", json.dumps(p["plan"], indent=2), height=260)
            if st.form_submit_button("Approve and fetch"):
                try:
                    new = json.loads(edited)
                    changes = {k: v for k, v in new.items() if p["plan"].get(k) != v}
                except json.JSONDecodeError:
                    changes = {}
                run(Command(resume=changes or "approve"))
                st.rerun()
elif res and res["values"].get("brief"):
    v = res["values"]
    st.markdown(v["brief_markdown"])
    st.download_button("Download JSON", json.dumps(v["brief"], indent=2), "brief.json", "application/json")
    st.download_button("Download Markdown", v["brief_markdown"], "brief.md", "text/markdown")
