import asyncio
import logging
import time
from collections import deque
from datetime import datetime
from typing import Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch

from gnn_model import pretrain_gnn_model
from data_simulator import TransactionSimulator
from llm_evaluator import LLMEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudDetectionApp")

app = FastAPI(title="GNN + LLM Fraud Detection Backend")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
gnn_model = None
simulator = None
llm_evaluator = None
pipeline_results: deque = deque(maxlen=50)

# Pipeline Configuration Defaults
config = {
    "risk_threshold": 0.75,   # GNN fraud score above this → Direct BLOCK (no LLM)
    "safe_threshold": 0.25,   # GNN fraud score below this → Auto-APPROVE (no LLM)
    # Scores between safe_threshold and risk_threshold → Route to LLM (ambiguous zone)
    "stream_active": True,
    "stream_speed_seconds": 4.0,
    "groq_api_key": ""
}

# Request Schemas
class SettingsUpdate(BaseModel):
    risk_threshold: Optional[float] = None
    safe_threshold: Optional[float] = None
    stream_active: Optional[bool] = None
    stream_speed_seconds: Optional[float] = None
    groq_api_key: Optional[str] = None

class CustomTransactionPayload(BaseModel):
    amount: float
    fee: float
    inputs_count: int
    outputs_count: int
    direct_risk: float
    velocity: float
    memo: str
    ip_country: str
    billing_country: str
    device_fingerprint: str

@app.on_event("startup")
def startup_event():
    global gnn_model, simulator, llm_evaluator
    logger.info("Initializing GNN Model and Pre-training...")
    gnn_model = pretrain_gnn_model()
    logger.info("GNN Model initialized successfully.")
    
    logger.info("Initializing Transaction Simulator...")
    simulator = TransactionSimulator(max_history=100)
    
    logger.info("Initializing Groq LLM Evaluator...")
    llm_evaluator = LLMEvaluator()

@app.get("/api/status")
def get_status():
    return {
        "status": "healthy",
        "gnn_model_loaded": gnn_model is not None,
        "simulator_active": simulator is not None,
        "groq_api_key_loaded": bool(llm_evaluator.api_key),
        "config": {
            "risk_threshold": config["risk_threshold"],
            "stream_active": config["stream_active"],
            "stream_speed_seconds": config["stream_speed_seconds"],
        }
    }

@app.post("/api/settings")
def update_settings(payload: SettingsUpdate):
    global llm_evaluator
    if payload.risk_threshold is not None:
        config["risk_threshold"] = max(0.0, min(1.0, payload.risk_threshold))
    if payload.safe_threshold is not None:
        # Ensure safe_threshold never crosses above risk_threshold
        config["safe_threshold"] = max(0.0, min(config["risk_threshold"] - 0.05, payload.safe_threshold))
    if payload.stream_active is not None:
        config["stream_active"] = payload.stream_active
    if payload.stream_speed_seconds is not None:
        config["stream_speed_seconds"] = max(1.0, min(30.0, payload.stream_speed_seconds))
    if payload.groq_api_key is not None:
        config["groq_api_key"] = payload.groq_api_key.strip()
        llm_evaluator.update_api_key(config["groq_api_key"])
        
    return {"message": "Settings updated", "config": config}

@app.get("/api/transactions")
def get_transactions():
    if not simulator:
        return []
    # Return last 30 transactions
    return simulator.transactions[-30:]

@app.get("/api/pipeline-results")
def get_pipeline_results(since: Optional[float] = Query(None)):
    """Return recent pipeline results for Streamlit polling."""
    results = list(pipeline_results)
    if since is not None:
        results = [r for r in results if r["processed_at"] > since]
    return results

def store_pipeline_result(pipeline_result: Dict[str, Any]) -> Dict[str, Any]:
    """Attach timestamp and append to in-memory history."""
    entry = {
        "processed_at": time.time(),
        "data": pipeline_result,
    }
    pipeline_results.append(entry)
    return entry

def process_transaction_pipeline(tx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes the main pipeline:
    1. GNN inference on the neighborhood.
    2. Threshold evaluation.
    3. LLM contextual analysis (if threshold is not met).
    4. Final consolidated decision.
    """
    # 1. Retrieve the local neighborhood graph for GNN features
    neighborhood = simulator.get_local_neighborhood(tx["id"])
    if not neighborhood:
        raise HTTPException(status_code=500, detail="Could not retrieve neighborhood graph")
        
    x_tensor = torch.tensor(neighborhood["x"], dtype=torch.float32)
    edge_index_tensor = torch.tensor(neighborhood["edge_index"], dtype=torch.long)
    
    # Run PyTorch GNN
    probs, confs = gnn_model.predict_prob(x_tensor, edge_index_tensor)
    
    # Target node is index 0
    gnn_prob = float(probs[0])
    gnn_conf = float(confs[0])
    
    # Calculate combined GNN Fraud Score
    # Highly confident scores map directly to GNN probabilities; unconfident ones lean to base transaction direct risk
    fraud_score = gnn_prob * gnn_conf + (1.0 - gnn_conf) * tx["direct_risk"]
    fraud_score = round(max(0.0, min(1.0, fraud_score)), 4)
    
    # Build results object
    pipeline_result = {
        "transaction": tx,
        "graph_data": {
            "node_ids": neighborhood["node_ids"],
            "edge_index": neighborhood["edge_index"],
            "labels": neighborhood["labels"],
            "features": neighborhood["x"]
        },
        "gnn_output": {
            "fraud_probability": round(gnn_prob, 4),
            "confidence": round(gnn_conf, 4),
            "fraud_score": fraud_score
        },
        "thresholds": {
            "risk_threshold": config["risk_threshold"],
        }
    }
    
    # 2. Three-Zone Decision Routing
    if fraud_score > config["risk_threshold"]:
        # ZONE 3: HIGH RISK — Direct BLOCK, no LLM call needed
        pipeline_result["pipeline_route"] = "direct_block"
        pipeline_result["final_decision"] = {
            "decision": "BLOCK",
            "reasoning": f"GNN score ({fraud_score:.2f}) exceeded high-risk threshold ({config['risk_threshold']:.2f}). Direct block triggered based on transaction flow anomalies.",
            "unstructured_threat_level": "HIGH",
            "is_mock": False
        }
    elif fraud_score < config["safe_threshold"]:
        # ZONE 1: LOW RISK — Auto-APPROVE, skip LLM entirely to conserve API quota
        pipeline_result["pipeline_route"] = "auto_approve"
        pipeline_result["final_decision"] = {
            "decision": "APPROVE",
            "reasoning": f"GNN score ({fraud_score:.2f}) is below safe threshold ({config['safe_threshold']:.2f}). Transaction graph structure shows no anomalous patterns. Auto-approved.",
            "unstructured_threat_level": "LOW",
            "is_mock": False
        }
    else:
        # ZONE 2: AMBIGUOUS — Route to LLM for contextual deep-analysis
        pipeline_result["pipeline_route"] = "llm_eval"
        llm_decision = llm_evaluator.evaluate_transaction(tx, gnn_prob, gnn_conf)
        print("LLM RESPONSE IS:", llm_decision)
        pipeline_result["final_decision"] = llm_decision

    return pipeline_result

@app.post("/api/evaluate")
def evaluate_custom_transaction(payload: CustomTransactionPayload):
    """
    Manually processes a user-generated transaction in the interactive sandbox playground.
    """
    if not simulator or not gnn_model:
        raise HTTPException(status_code=500, detail="Server not initialized")
        
    # Generate custom transaction ID
    tx_id = f"tx_custom_{int(time.time() * 1000)}"
    
    # Create the simulated transaction object
    tx = {
        "id": tx_id,
        "amount": payload.amount,
        "fee": payload.fee,
        "inputs_count": payload.inputs_count,
        "outputs_count": payload.outputs_count,
        "direct_risk": payload.direct_risk,
        "velocity": payload.velocity,
        "time_of_day": datetime.now().hour,
        "text_risk": 0.0, # Will be computed in data_simulator structure
        "is_fraud_ground_truth": payload.direct_risk > 0.6,
        "sender": f"3{random_wallet_hash()}",
        "receiver": f"1{random_wallet_hash()}",
        "timestamp": time.time(),
        "unstructured_context": {
            "memo": payload.memo,
            "ip_country": payload.ip_country,
            "billing_country": payload.billing_country,
            "device_fingerprint": payload.device_fingerprint,
            "user_behavior": "Playground Manual Submission"
        }
    }
    
    # Re-inject text risk estimation
    text_risk = 0.0
    if payload.ip_country != payload.billing_country: text_risk += 0.35
    if payload.ip_country in ["KP", "RU", "IR", "SY"]: text_risk += 0.3
    if any(term in payload.memo.lower() for term in ["mixer", "liquidation", "escrow", "bypass"]): text_risk += 0.4
    tx["text_risk"] = min(text_risk, 1.0)
    
    # Add to in-memory simulator graph
    simulator._add_to_graph(tx)
    
    # Run pipeline
    try:
        result = process_transaction_pipeline(tx)
        store_pipeline_result(result)
        return result
    except Exception as e:
        logger.error(f"Failed playground execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def random_wallet_hash():
    import random
    return "".join(random.choices("0123456789abcdef", k=33))

# WebSocket Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Active: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"Client disconnected. Active: {len(self.active_connections)}")

    async def broadcast(self, data: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(data)
            except Exception:
                # Connection might be closed already, will clean up on disconnect
                pass

manager = ConnectionManager()

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Send initial status
        await websocket.send_json({
            "type": "status",
            "config": config,
            "message": "Connected to fraud pipeline stream"
        })
        
        # Keep connection open and process commands
        while True:
            data = await websocket.receive_json()
            cmd_type = data.get("type")
            
            if cmd_type == "ping":
                await websocket.send_json({"type": "pong"})
            elif cmd_type == "update_settings":
                settings = data.get("settings", {})
                if "risk_threshold" in settings:
                    config["risk_threshold"] = float(settings["risk_threshold"])
                if "stream_active" in settings:
                    config["stream_active"] = bool(settings["stream_active"])
                if "stream_speed_seconds" in settings:
                    config["stream_speed_seconds"] = float(settings["stream_speed_seconds"])
                await websocket.send_json({"type": "settings_updated", "config": config})
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)

# Background task to stream transaction processing results
async def transaction_streaming_loop():
    await asyncio.sleep(2.0) # Wait for startup to complete
    while True:
        try:
            if config["stream_active"] and simulator and gnn_model:
                # 1. Generate new transaction
                tx = simulator.generate_new_transaction()
                
                # 2. Run GNN + LLM Pipeline
                pipeline_result = process_transaction_pipeline(tx)
                store_pipeline_result(pipeline_result)
                
                # 3. Broadcast to WebSocket clients if any are connected
                if manager.active_connections:
                    await manager.broadcast({
                        "type": "transaction_result",
                        "data": pipeline_result
                    })
                
            # Sleep dynamically based on speed config
            await asyncio.sleep(config["stream_speed_seconds"])
        except Exception as e:
            logger.error(f"Error in streaming loop: {e}")
            await asyncio.sleep(5.0)

# Start background stream loop as FastAPI task
@app.on_event("startup")
async def start_background_tasks():
    asyncio.create_task(transaction_streaming_loop())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
