import os
import json
import logging
from dotenv import load_dotenv

# Load environmental variables from .env
load_dotenv()

logger = logging.getLogger("LLMEvaluator")

class LLMEvaluator:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.client = None
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            logger.warning("No GROQ_API_KEY found. Running in MOCK LLM Mode.")
            return

        try:
            from groq import Groq
            self.client = Groq(api_key=self.api_key)
            logger.info("Groq client initialized successfully.")
        except ImportError:
            logger.error("Groq Python library is not installed. Will attempt direct REST calls or fallback to Mock.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")

    def update_api_key(self, api_key):
        """Allows updating the API key dynamically from the UI"""
        self.api_key = api_key
        self._init_client()

    def evaluate_transaction(self, tx, gnn_prob, gnn_conf, model="llama-3.3-70b-versatile"):
        """
        Sends the transaction and GNN outputs to Groq LLM for contextual verification.
        If Groq is not available or fails, it falls back to a high-quality mock evaluator.
        """
        prompt = self._build_prompt(tx, gnn_prob, gnn_conf)
        
        # If client is configured, run real query
        if self.client:
            try:
                # We enforce JSON mode response format
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a Senior Blockchain Fraud Analyst. Analyze the transaction and return "
                                "a structured JSON report containing a final risk decision (APPROVE, REVIEW, or BLOCK), "
                                "a concise analysis reasoning, and a threat level rating (LOW, MEDIUM, or HIGH). "
                                "Return ONLY a valid JSON object matching the schema. Do not enclose it in markdown blocks."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    model=model,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    max_tokens=512
                )
                
                response_text = chat_completion.choices[0].message.content.strip()
                result = json.loads(response_text)
                
                # Normalize keys for the UI dashboard (ensure 'decision', 'reasoning', 'unstructured_threat_level' exist)
                normalized = {}
                
                # 1. Resolve decision key
                decision_val = (
                    result.get("decision") or 
                    result.get("final_decision") or 
                    result.get("final_risk_decision") or 
                    "REVIEW"
                )
                normalized["decision"] = str(decision_val).upper()
                
                # 2. Resolve reasoning key
                normalized["reasoning"] = (
                    result.get("reasoning") or 
                    result.get("analysis_reasoning") or 
                    result.get("analysis") or 
                    "No reasoning provided by LLM."
                )
                
                # 3. Resolve threat level key
                threat_val = (
                    result.get("unstructured_threat_level") or 
                    result.get("threat_level") or 
                    result.get("threat_level_rating") or 
                    "MEDIUM"
                )
                normalized["unstructured_threat_level"] = str(threat_val).upper()
                normalized["is_mock"] = False
                
                return normalized
                
            except Exception as e:
                logger.error(f"Groq API call failed: {e}. Falling back to mock evaluator.")
                
        # Run Mock Fallback
        return self._run_mock_evaluator(tx, gnn_prob, gnn_conf)

    def _build_prompt(self, tx, gnn_prob, gnn_conf):
        context = tx["unstructured_context"]
        prompt = f"""
=== TRANSACTION METRICS ===
ID: {tx['id']}
Sender Address: {tx['sender']}
Receiver Address: {tx['receiver']}
Amount (BTC): {tx['amount']}
Fee (BTC): {tx['fee']}
Mixer Indicators (Inputs Count): {tx['inputs_count']}
Peeling Chain Indicators (Outputs Count): {tx['outputs_count']}
Historical Direct Risk of Sender: {tx['direct_risk']}
Tx Velocity (txs/min): {tx['velocity']}

=== GNN PREDICTIONS ===
GNN Fraud Probability: {gnn_prob:.4f}
GNN Model Confidence: {gnn_conf:.4f}

=== UNSTRUCTURED & CONTEXTUAL DATA ===
Memo Text: "{context['memo']}"
IP Geolocation Country: {context['ip_country']}
User Billing Country: {context['billing_country']}
Device/Browser Fingerprint: {context['device_fingerprint']}
User Behavior Signal: {context['user_behavior']}

Please evaluate this transaction. Specifically, address if the unstructured context (e.g. memo intent, IP mismatch, device fingerprint anomalies) aligns with or contradicts the GNN's structural predictions. 
Return your decision.
"""
        return prompt

    def _run_mock_evaluator(self, tx, gnn_prob, gnn_conf):
        """
        High-quality heuristic reasoning that simulates the LLM's output.
        Helps demonstrate the app fully even without a Groq API key!
        """
        context = tx["unstructured_context"]
        memo = context["memo"].lower()
        ip = context["ip_country"]
        billing = context["billing_country"]
        device = context["device_fingerprint"].lower()
        
        reasons = []
        threat_level = "LOW"
        decision = "APPROVE"
        
        # Check unstructured triggers
        ip_mismatch = ip != billing
        high_risk_country = ip in ["KP", "RU", "IR", "SY"]
        anomalous_device = any(d in device for d in ["tor", "headless", "python"])
        anomalous_memo = any(m in memo for m in ["mixer", "liquidation", "escrow", "bypass"])
        
        if ip_mismatch:
            reasons.append(f"IP Geolocation country ({ip}) does not match billing registration country ({billing}).")
        if high_risk_country:
            reasons.append(f"Originating IP country ({ip}) is a known high-sanctions or high-risk region.")
            threat_level = "HIGH"
        if anomalous_device:
            reasons.append(f"Device fingerprint indicates anomalous/obscured environment: '{context['device_fingerprint']}'.")
            threat_level = "MEDIUM"
        if anomalous_memo:
            reasons.append(f"Transaction memo text contains terms associated with illicit activity: '{context['memo']}'.")
            threat_level = "HIGH"
            
        # Correlate with GNN
        score = gnn_prob * gnn_conf
        
        if score > 0.45 or len(reasons) >= 3 or high_risk_country or (anomalous_memo and score > 0.2):
            decision = "BLOCK"
            threat_level = "HIGH"
            reasons.append(f"GNN structural anomaly probability ({gnn_prob:.2f}) combined with unstructured signals confirm high risk.")
        elif score > 0.25 or len(reasons) >= 1:
            decision = "REVIEW"
            threat_level = "MEDIUM"
            reasons.append(f"Ambiguous structural GNN risk ({gnn_prob:.2f}) with moderate contextual warnings. Manual override needed.")
        else:
            decision = "APPROVE"
            threat_level = "LOW"
            reasons.append("Both structural network flows and transaction memo contents appear to represent standard, benign behavior.")
            
        reasoning = " ".join(reasons)
        
        return {
            "decision": decision,
            "reasoning": reasoning,
            "unstructured_threat_level": threat_level,
            "is_mock": True
        }

if __name__ == "__main__":
    # Test Mock Evaluator
    evaluator = LLMEvaluator()
    fake_tx = {
        "id": "tx_test",
        "sender": "3FakeAddr...",
        "receiver": "1FakeAddr...",
        "amount": 22.5,
        "fee": 0.00012,
        "inputs_count": 8,
        "outputs_count": 5,
        "direct_risk": 0.4,
        "velocity": 12.4,
        "unstructured_context": {
            "memo": "mixer refund loop sweep",
            "ip_country": "KP",
            "billing_country": "US",
            "device_fingerprint": "Tor Browser, Whonix OS",
            "user_behavior": "Velocity Spike"
        }
    }
    
    res = evaluator.evaluate_transaction(fake_tx, 0.42, 0.85)
    print("Test result:")
    print(json.dumps(res, indent=2))
