from typing import Any, Optional

import streamlit as st


def _decision_color(decision: str) -> str:
    colors = {
        "APPROVE": "#22c55e",
        "REVIEW": "#eab308",
        "BLOCK": "#ef4444",
    }
    return colors.get(decision, "#94a3b8")


def render_pipeline_flow(result: Optional[dict[str, Any]]) -> None:
    if not result:
        st.info("Select a transaction to trace the pipeline.")
        return

    gnn = result.get("gnn_output", {})
    thresholds = result.get("thresholds", {})
    route = result.get("pipeline_route", "")
    decision = result.get("final_decision", {})
    risk_threshold = thresholds.get("risk_threshold", 0.75)
    fraud_score = gnn.get("fraud_score", 0)

    st.markdown("#### Pipeline Trace")

    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud Probability", f"{gnn.get('fraud_probability', 0):.3f}")
    c2.metric("Confidence", f"{gnn.get('confidence', 0):.3f}")
    c3.metric("Fraud Score", f"{fraud_score:.3f}")

    st.markdown("**Flow:** Raw Tx → GNN (GraphSAGE) → Risk Router → Final Decision")

    router_col, branch_col = st.columns(2)
    with router_col:
        st.markdown(
            f"**Risk Router** — score `{fraud_score:.3f}` vs threshold `{risk_threshold:.2f}`"
        )
    with branch_col:
        if route == "direct_block":
            st.error("Route: Direct Block (score exceeded threshold)")
        else:
            st.warning("Route: LLM Evaluation (ambiguous / below threshold)")

    dec = decision.get("decision", "UNKNOWN")
    color = _decision_color(dec)
    st.markdown(
        f'<div style="padding:12px;border-radius:8px;background:{color}22;border:1px solid {color};">'
        f'<strong style="color:{color};">Final Decision: {dec}</strong>'
        f'<br><span style="color:#cbd5e1;">Threat: {decision.get("unstructured_threat_level", "N/A")}'
        f' · {"Heuristic Mock" if decision.get("is_mock") else "Live Groq LLM"}</span></div>',
        unsafe_allow_html=True,
    )

    with st.expander("LLM Reasoning", expanded=True):
        st.write(decision.get("reasoning", "No reasoning available."))
