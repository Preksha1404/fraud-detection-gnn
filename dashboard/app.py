import time
from typing import Any, Optional

import pandas as pd
import streamlit as st

from api_client import ApiError, evaluate_transaction, get_pipeline_results, get_status, update_settings
from components.graph_viz import render_graph
from components.pipeline_flow import render_pipeline_flow

PRESETS = {
    "Benign": {
        "amount": 0.45,
        "fee": 0.00125,
        "inputs_count": 1,
        "outputs_count": 2,
        "direct_risk": 0.02,
        "velocity": 0.4,
        "memo": "Lunch bill split",
        "ip_country": "US",
        "billing_country": "US",
        "device_fingerprint": "iPhone 14, iOS 17, Chrome",
    },
    "BTC Mixer": {
        "amount": 95.20,
        "fee": 0.00012,
        "inputs_count": 12,
        "outputs_count": 8,
        "direct_risk": 0.75,
        "velocity": 32.4,
        "memo": "Mixer sweep distribution payout",
        "ip_country": "RU",
        "billing_country": "CH",
        "device_fingerprint": "Tor Browser, Whonix OS, Anonymous Desktop",
    },
    "Sanction Country": {
        "amount": 3.10,
        "fee": 0.0005,
        "inputs_count": 2,
        "outputs_count": 1,
        "direct_risk": 0.9,
        "velocity": 15.2,
        "memo": "Private cloud server fee transfer",
        "ip_country": "KP",
        "billing_country": "DE",
        "device_fingerprint": "curl/7.81.0, Linux Headless",
    },
}


def init_session_state() -> None:
    defaults = {
        "results": [],
        "results_by_id": {},
        "selected_tx_id": None,
        "last_poll_at": 0.0,
        "backend_online": False,
        "config": {
            "risk_threshold": 0.75,
            "stream_active": True,
            "stream_speed_seconds": 4.0,
        },
        "groq_api_key": "",
        "sandbox_result": None,
        "preset": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def merge_results(entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        data = entry.get("data", {})
        tx_id = data.get("transaction", {}).get("id")
        if not tx_id:
            continue
        st.session_state.results_by_id[tx_id] = data
    ordered = list(st.session_state.results_by_id.values())
    ordered.sort(key=lambda r: r["transaction"].get("timestamp", 0), reverse=True)
    st.session_state.results = ordered[:50]
    if st.session_state.selected_tx_id is None and ordered:
        st.session_state.selected_tx_id = ordered[0]["transaction"]["id"]


def poll_pipeline_results() -> None:
    try:
        since = st.session_state.last_poll_at if st.session_state.results else None
        entries = get_pipeline_results(since=since)
        if entries:
            merge_results(entries)
            st.session_state.last_poll_at = max(e["processed_at"] for e in entries)
        status = get_status()
        st.session_state.backend_online = True
        st.session_state.config = status.get("config", st.session_state.config)
    except ApiError:
        st.session_state.backend_online = False


def get_selected_result() -> Optional[dict[str, Any]]:
    tx_id = st.session_state.selected_tx_id
    if not tx_id:
        return None
    return st.session_state.results_by_id.get(tx_id)


def compute_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    blocked = sum(1 for r in results if r.get("final_decision", {}).get("decision") == "BLOCK")
    llm_routed = sum(1 for r in results if r.get("pipeline_route") == "llm_eval")
    llm_pct = (llm_routed / total * 100) if total else 0.0
    return {"total": total, "blocked": blocked, "llm_pct": llm_pct}


def render_sidebar() -> None:
    st.sidebar.title("Sentinel GNN")
    st.sidebar.caption("Fraud Detection Dashboard")

    if st.session_state.backend_online:
        st.sidebar.success("Backend connected")
    else:
        st.sidebar.error("Backend offline — start FastAPI on :8000")

    try:
        status = get_status()
        st.session_state.backend_online = True
        cfg = status.get("config", {})
        st.session_state.config.update(cfg)
        groq_loaded = status.get("groq_api_key_loaded", False)
        st.sidebar.write(f"GNN loaded: {status.get('gnn_model_loaded', False)}")
        st.sidebar.write(f"Groq key: {'Yes' if groq_loaded else 'No (mock mode)'}")
    except ApiError:
        st.session_state.backend_online = False

    st.sidebar.divider()
    st.sidebar.subheader("Settings")

    risk = st.sidebar.slider(
        "Risk threshold",
        min_value=0.1,
        max_value=0.95,
        value=float(st.session_state.config.get("risk_threshold", 0.75)),
        step=0.05,
    )
    speed = st.sidebar.slider(
        "Stream speed (sec/tx)",
        min_value=1.0,
        max_value=15.0,
        value=float(st.session_state.config.get("stream_speed_seconds", 4.0)),
        step=0.5,
    )
    stream_on = st.sidebar.toggle(
        "Stream active",
        value=bool(st.session_state.config.get("stream_active", True)),
    )
    groq_key = st.sidebar.text_input(
        "Groq API key",
        value=st.session_state.groq_api_key,
        type="password",
        help="Optional — uses mock heuristics when empty",
    )

    if st.sidebar.button("Apply settings", use_container_width=True):
        try:
            resp = update_settings(
                risk_threshold=risk,
                stream_active=stream_on,
                stream_speed_seconds=speed,
                groq_api_key=groq_key,
            )
            st.session_state.config = resp.get("config", st.session_state.config)
            st.session_state.groq_api_key = groq_key
            st.sidebar.success("Settings saved")
        except ApiError as exc:
            st.sidebar.error(str(exc))


def render_live_feed() -> None:
    st.subheader("Live Transaction Feed")
    results = st.session_state.results

    if not results:
        st.info("Waiting for pipeline results…")
        return

    rows = []
    for r in results:
        tx = r["transaction"]
        gnn = r.get("gnn_output", {})
        dec = r.get("final_decision", {}).get("decision", "?")
        rows.append(
            {
                "id": tx["id"],
                "amount": tx["amount"],
                "score": gnn.get("fraud_score", 0),
                "decision": dec,
                "route": r.get("pipeline_route", ""),
            }
        )

    df = pd.DataFrame(rows)
    event = st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        height=320,
    )

    selected_rows = event.selection.rows if event.selection else []
    if selected_rows:
        st.session_state.selected_tx_id = df.iloc[selected_rows[0]]["id"]

    tx_options = [r["transaction"]["id"] for r in results]
    if st.session_state.selected_tx_id not in tx_options and tx_options:
        st.session_state.selected_tx_id = tx_options[0]

    try:
        idx = tx_options.index(st.session_state.selected_tx_id)
    except ValueError:
        idx = 0

    def on_tx_change():
        st.session_state.selected_tx_id = st.session_state.tx_selectbox

    st.selectbox("Selected transaction", tx_options, index=idx, key="tx_selectbox", on_change=on_tx_change)


def render_stats_and_llm(result: Optional[dict[str, Any]]) -> None:
    stats = compute_stats(st.session_state.results)
    st.subheader("Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Processed", stats["total"])
    c2.metric("Blocked", stats["blocked"])
    c3.metric("LLM utilization", f"{stats['llm_pct']:.0f}%")

    st.subheader("Groq Contextual Analysis")
    if not result:
        st.info("Select a transaction to view LLM analysis.")
        return

    decision = result.get("final_decision", {})
    dec = decision.get("decision", "UNKNOWN")
    if dec == "BLOCK":
        st.error(f"Decision: {dec}")
    elif dec == "REVIEW":
        st.warning(f"Decision: {dec}")
    else:
        st.success(f"Decision: {dec}")

    st.write(f"**Threat level:** {decision.get('unstructured_threat_level', 'N/A')}")
    mode = "Heuristic Mock" if decision.get("is_mock") else "Live Groq LLM"
    st.caption(mode)
    st.write(decision.get("reasoning", ""))


def render_sandbox() -> None:
    st.subheader("Threat Sandbox Playground")

    preset_cols = st.columns(3)
    for idx, name in enumerate(PRESETS):
        if preset_cols[idx].button(name, use_container_width=True):
            st.session_state.preset = PRESETS[name]

    preset = st.session_state.preset or PRESETS["Benign"]

    with st.form("sandbox_form"):
        c1, c2 = st.columns(2)
        amount = c1.number_input("Amount (BTC)", value=float(preset["amount"]), format="%.4f")
        direct_risk = c2.number_input("Direct risk [0-1]", min_value=0.0, max_value=1.0, value=float(preset["direct_risk"]), step=0.05)
        fee = st.number_input("Fee", value=float(preset["fee"]), format="%.6f")
        c3, c4 = st.columns(2)
        inputs_count = c3.number_input("Inputs", min_value=1, value=int(preset["inputs_count"]), step=1)
        outputs_count = c4.number_input("Outputs", min_value=1, value=int(preset["outputs_count"]), step=1)
        velocity = st.number_input("Velocity", min_value=0.0, value=float(preset["velocity"]))
        c5, c6 = st.columns(2)
        ip_country = c5.text_input("IP country", value=preset["ip_country"]).upper()[:2]
        billing_country = c6.text_input("Billing country", value=preset["billing_country"]).upper()[:2]
        memo = st.text_input("Memo", value=preset["memo"])
        device = st.text_input("Device fingerprint", value=preset["device_fingerprint"])
        submitted = st.form_submit_button("Process transaction", use_container_width=True)

    if submitted:
        payload = {
            "amount": amount,
            "fee": fee,
            "inputs_count": int(inputs_count),
            "outputs_count": int(outputs_count),
            "direct_risk": direct_risk,
            "velocity": velocity,
            "memo": memo,
            "ip_country": ip_country,
            "billing_country": billing_country,
            "device_fingerprint": device,
        }
        try:
            result = evaluate_transaction(payload)
            st.session_state.sandbox_result = result
            merge_results([{"processed_at": time.time(), "data": result}])
            st.session_state.selected_tx_id = result["transaction"]["id"]
            st.success(f"Decision: {result['final_decision']['decision']}")
        except ApiError as exc:
            st.error(str(exc))

    if st.session_state.sandbox_result:
        st.subheader("LLM Reasoning")

        with st.container():
            st.write(st.session_state.sandbox_result.get("final_decision", {}).get("reasoning", ""))


@st.fragment(run_every=4)
def auto_poll_fragment() -> None:
    if st.session_state.config.get("stream_active", True):
        poll_pipeline_results()


def main() -> None:
    st.set_page_config(
        page_title="Sentinel GNN — Fraud Detection",
        page_icon="🛡️",
        layout="wide",
    )
    init_session_state()

    if st.session_state.last_poll_at == 0.0:
        poll_pipeline_results()

    render_sidebar()

    st.title("Sentinel GNN")
    st.caption("Hybrid GNN + LLM fraud detection pipeline")

    auto_poll_fragment()

    left, center, right = st.columns([1.1, 1.4, 1.1])

    with left:
        render_live_feed()

    selected = get_selected_result()

    with center:
        st.subheader("Neighborhood Graph")
        if selected:
            node_count = len(selected.get("graph_data", {}).get("node_ids", []))
            st.caption(f"{node_count} nodes in 2-hop subgraph")
        render_graph(selected.get("graph_data") if selected else None)
        render_pipeline_flow(selected)

    with right:
        render_stats_and_llm(selected)
        render_sandbox()


if __name__ == "__main__":
    main()
