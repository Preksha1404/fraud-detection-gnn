import random
import time
from datetime import datetime
import networkx as nx
import numpy as np

class TransactionSimulator:
    def __init__(self, max_history=100):
        self.max_history = max_history
        self.graph = nx.DiGraph()
        self.transactions = []
        
        # Prefill with some initial "licit" (normal) and "illicit" (fraud) nodes to establish a graph structure
        self._prefill_simulator()

    def _prefill_simulator(self):
        # Create 30 initial transactions to form a base network
        for i in range(30):
            tx_id = f"tx_{1000 + i}"
            is_fraud = random.random() < 0.15 # 15% fraud
            tx = self._generate_raw_transaction(tx_id, is_fraud)
            self._add_to_graph(tx)

    def _generate_raw_transaction(self, tx_id, is_fraud=False):
        # Geolocation discrepancies
        countries = ["US", "GB", "DE", "JP", "CH", "SG", "NL"]
        suspicious_countries = ["KP", "RU", "IR", "SY"]
        
        ip_country = random.choice(countries)
        billing_country = ip_country
        
        if is_fraud:
            # High chance of IP/Billing mismatch or high-risk country
            if random.random() < 0.6:
                ip_country = random.choice(suspicious_countries)
                billing_country = random.choice(countries)
            else:
                ip_country = random.choice(countries)
                billing_country = random.choice([c for c in countries if c != ip_country])
        
        # Memos
        memos = [
            "Monthly subscription payment",
            "Payment for freelance design",
            "Salary payout",
            "Split bill for dinner",
            "Gift for birthday",
            "Transfer to personal ledger",
            "Peer-to-peer exchange"
        ]
        
        suspicious_memos = [
            "URGENT BTC LIQUIDATION PAYOUT",
            "Refund bypass voucher code 983",
            "Mixer refund account sweep",
            "Test transfer split-1",
            "Darknet escrow release tx"
        ]
        
        memo = random.choice(suspicious_memos) if is_fraud else random.choice(memos)
        
        # Device fingerprints
        devices = ["MacBook Pro, macOS Catalina, Safari", "iPhone 14, iOS 17, Chrome", "Dell XPS, Windows 11, Edge", "Samsung S23, Android 13, Brave"]
        suspicious_devices = ["Tor Browser, Whonix OS, Anonymous Desktop", "Custom Python Script, Linux headless, curl/7.81.0"]
        
        device = random.choice(suspicious_devices) if is_fraud else random.choice(devices)
        
        # Structured features
        amount = random.uniform(5.0, 150.0) if is_fraud else random.uniform(0.01, 8.0)
        fee = amount * random.uniform(0.001, 0.005) if not is_fraud else amount * random.uniform(0.0001, 0.0005) # suspicious: low fee for high speed/priority
        
        inputs_count = random.randint(4, 15) if is_fraud else random.randint(1, 3) # mixers merge many inputs
        outputs_count = random.randint(3, 10) if is_fraud else random.randint(1, 2) # peeling chains split into many outputs
        
        direct_risk = random.uniform(0.5, 0.95) if is_fraud else random.uniform(0.01, 0.25)
        velocity = random.uniform(15.0, 60.0) if is_fraud else random.uniform(0.1, 2.5) # transactions per min
        
        # Base unstructured risk score calculation for the GNN's helper feature
        text_risk = 0.0
        if ip_country in suspicious_countries: text_risk += 0.3
        if ip_country != billing_country: text_risk += 0.35
        if device in suspicious_devices: text_risk += 0.35
        if any(term in memo.lower() for term in ["mixer", "liquidation", "escrow", "bypass"]): text_risk += 0.4
        text_risk = min(text_risk, 1.0)

        return {
            "id": tx_id,
            "amount": round(amount, 4),
            "fee": round(fee, 6),
            "inputs_count": inputs_count,
            "outputs_count": outputs_count,
            "direct_risk": round(direct_risk, 3),
            "velocity": round(velocity, 2),
            "time_of_day": datetime.now().hour,
            "text_risk": round(text_risk, 3),
            "is_fraud_ground_truth": is_fraud,
            "sender": f"3{random.randbytes(20).hex()[:33]}",
            "receiver": f"1{random.randbytes(20).hex()[:33]}",
            "timestamp": time.time(),
            "unstructured_context": {
                "memo": memo,
                "ip_country": ip_country,
                "billing_country": billing_country,
                "device_fingerprint": device,
                "user_behavior": "Velocity Spike" if is_fraud and velocity > 20 else "Normal Activity"
            }
        }

    def _add_to_graph(self, tx):
        tx_id = tx["id"]
        # Add node to NetworkX graph with attributes
        self.graph.add_node(
            tx_id,
            amount=tx["amount"],
            fee=tx["fee"],
            inputs_count=tx["inputs_count"],
            outputs_count=tx["outputs_count"],
            direct_risk=tx["direct_risk"],
            velocity=tx["velocity"],
            time_of_day=tx["time_of_day"],
            text_risk=tx["text_risk"],
            is_fraud=tx["is_fraud_ground_truth"],
            timestamp=tx["timestamp"]
        )
        
        # Connect to existing nodes in the graph to simulate a blockchain dependency chain
        existing_nodes = list(self.graph.nodes)
        existing_nodes.remove(tx_id)
        
        if existing_nodes:
            # Connect to 1-3 random recent nodes representing flow of funds
            num_edges = min(random.randint(1, 3), len(existing_nodes))
            # Weight recent nodes higher to represent active chains
            weights = [1.0 / (abs(existing_nodes.index(n) - len(existing_nodes)) + 1) for n in existing_nodes]
            # Normalize weights
            sum_w = sum(weights)
            weights = [w / sum_w for w in weights]
            
            targets = np.random.choice(existing_nodes, num_edges, replace=False, p=weights)
            for t in targets:
                # If ground truth fraud, link to another fraud node with high probability (collusion chain)
                if tx["is_fraud_ground_truth"] and self.graph.nodes[t]["is_fraud"] and random.random() < 0.7:
                    self.graph.add_edge(t, tx_id)
                else:
                    self.graph.add_edge(t, tx_id) if random.random() < 0.5 else self.graph.add_edge(tx_id, t)
                    
        self.transactions.append(tx)
        
        # Keep histories bounded
        if len(self.transactions) > self.max_history:
            removed_tx = self.transactions.pop(0)
            if self.graph.has_node(removed_tx["id"]):
                self.graph.remove_node(removed_tx["id"])

    def generate_new_transaction(self, is_fraud=None):
        if is_fraud is None:
            # 15% overall fraud probability
            is_fraud = random.random() < 0.15
            
        tx_id = f"tx_{int(time.time() * 1000)}"
        tx = self._generate_raw_transaction(tx_id, is_fraud)
        self._add_to_graph(tx)
        return tx

    def get_local_neighborhood(self, target_tx_id, hop_limit=2):
        """
        Extracts the subgraph centered around target_tx_id within N-hops.
        Prepares features and adjacency data for PyTorch GNN execution.
        """
        if not self.graph.has_node(target_tx_id):
            return None
            
        # Convert to undirected to retrieve structural neighbors in either direction (funds inflow/outflow)
        undirected = self.graph.to_undirected()
        subgraph_nodes = nx.single_source_shortest_path_length(undirected, target_tx_id, cutoff=hop_limit).keys()
        subgraph = self.graph.subgraph(subgraph_nodes).copy()
        
        # Build node mapping for GNN indices
        nodes_list = list(subgraph.nodes)
        node_map = {n: i for i, n in enumerate(nodes_list)}
        
        # Target node will always be placed at index 0 for easy extraction
        if target_tx_id in node_map:
            target_idx = nodes_list.index(target_tx_id)
            # Swap target node to position 0
            nodes_list[0], nodes_list[target_idx] = nodes_list[target_idx], nodes_list[0]
            # Rebuild map
            node_map = {n: i for i, n in enumerate(nodes_list)}
            
        # Extract features matrix
        features = []
        labels = []
        node_ids = []
        
        for node in nodes_list:
            attrs = subgraph.nodes[node]
            node_ids.append(node)
            labels.append(1 if attrs.get("is_fraud", False) else 0)
            
            # Neighborhood risk computation:
            # What percentage of neighbors are known fraud?
            neighbors = list(self.graph.neighbors(node)) + list(self.graph.predecessors(node))
            fraud_neighbors = sum(1 for n in neighbors if self.graph.nodes[n].get("is_fraud", False))
            neighbor_risk = fraud_neighbors / len(neighbors) if neighbors else 0.0
            
            features.append([
                float(attrs.get("amount", 0.0)),
                float(attrs.get("fee", 0.0)),
                float(attrs.get("inputs_count", 1.0)),
                float(attrs.get("outputs_count", 1.0)),
                float(attrs.get("direct_risk", 0.0)),
                float(attrs.get("velocity", 0.0)),
                float(attrs.get("time_of_day", 12.0)),
                float(neighbor_risk),
                float(attrs.get("text_risk", 0.0))
            ])
            
        features_matrix = np.array(features, dtype=np.float32)
        
        # Normalize features relative to the local neighborhood mean/std to keep features stable
        # For columns like amount, fee, velocity, inputs, outputs
        cols_to_norm = [0, 1, 2, 3, 5]
        for col in cols_to_norm:
            mean = np.mean(features_matrix[:, col])
            std = np.std(features_matrix[:, col]) + 1e-6
            features_matrix[:, col] = (features_matrix[:, col] - mean) / std
            
        # Build edge index list
        edges = []
        for src, dst in subgraph.edges:
            edges.append([node_map[src], node_map[dst]])
            # Undirectional message propagation is useful for small GNN graphs
            edges.append([node_map[dst], node_map[src]])
            
        edge_index = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
        
        return {
            "target_node_id": target_tx_id,
            "node_ids": node_ids,
            "x": features_matrix.tolist(),
            "edge_index": edge_index.tolist(),
            "labels": labels
        }

if __name__ == "__main__":
    sim = TransactionSimulator()
    new_tx = sim.generate_new_transaction()
    print("New Tx Generated:", new_tx["id"])
    hood = sim.get_local_neighborhood(new_tx["id"])
    print("Local neighborhood size (nodes):", len(hood["node_ids"]))
    print("Edge index shape:", len(hood["edge_index"]), "x", len(hood["edge_index"][0]) if hood["edge_index"] else 0)
