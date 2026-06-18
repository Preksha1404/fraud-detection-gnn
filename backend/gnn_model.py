import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class GraphSAGELayer(nn.Module):
    """
    A custom GraphSAGE layer using standard PyTorch operations.
    Computes node embeddings by aggregating neighbor features and concatenating/mixing with self features.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear_self = nn.Linear(in_features, out_features)
        self.linear_neigh = nn.Linear(in_features, out_features)
        
    def forward(self, x, edge_index):
        # x: [num_nodes, in_features]
        # edge_index: [2, num_edges]
        num_nodes = x.size(0)
        
        # If there are no edges, neighbor features are zero
        if edge_index.size(1) == 0:
            neigh_agg = torch.zeros_like(x)
        else:
            source, target = edge_index[0], edge_index[1]
            
            # Aggregate neighbors by summing their features into the target nodes
            neigh_agg = torch.zeros((num_nodes, self.in_features), device=x.device, dtype=x.dtype)
            neigh_agg.index_add_(0, target, x[source])
            
            # Compute degrees for normalization
            degrees = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
            degrees.index_add_(0, target, torch.ones(source.size(0), device=x.device, dtype=x.dtype))
            degrees = torch.clamp(degrees, min=1.0).unsqueeze(1)
            
            # Mean aggregation
            neigh_agg = neigh_agg / degrees
            
        # Combine self and aggregated neighbor features
        out = self.linear_self(x) + self.linear_neigh(neigh_agg)
        return out

class FraudGNN(nn.Module):
    """
    Two-layer GraphSAGE network for fraud detection node classification.
    """
    def __init__(self, in_features, hidden_features=16):
        super().__init__()
        self.sage1 = GraphSAGELayer(in_features, hidden_features)
        self.sage2 = GraphSAGELayer(hidden_features, hidden_features)
        self.classifier = nn.Linear(hidden_features, 2) # 2 classes: 0 = licit, 1 = illicit
        
    def forward(self, x, edge_index):
        # Force model to rely on structural neighbor context by dropping out some self-features
        x = F.dropout(x, p=0.1, training=self.training)
        
        # Layer 1
        h = self.sage1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=0.3, training=self.training)
        
        # Layer 2
        h = self.sage2(h, edge_index)
        h = F.relu(h)
        
        # Output logit score
        logits = self.classifier(h)
        return logits

    def predict_prob(self, x, edge_index):
        """
        Runs inference and returns probabilities and classification confidence.
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index)
            probs = F.softmax(logits, dim=1)
            # Class 1 (fraud) probability
            fraud_prob = probs[:, 1]
            
            # Confidence is derived from the entropy/distance from uncertainty (0.5)
            # Confidence = |prob - 0.5| * 2  (ranging from 0.0 to 1.0)
            confidence = torch.abs(fraud_prob - 0.5) * 2.0
            
            return fraud_prob.cpu().numpy(), confidence.cpu().numpy()

# Helper to pre-train a GNN with realistic weights based on custom features
def pretrain_gnn_model(in_features=9):
    """
    Pre-trains the GNN on synthetic data that mirrors the data_simulator ranges exactly.
    """
    model = FraudGNN(in_features=in_features)

    num_nodes = 200
    n_licit = int(num_nodes * 0.7)
    n_fraud = num_nodes - n_licit

    # Licit nodes
    licit = np.zeros((n_licit, in_features), dtype=np.float32)
    licit[:, 0] = np.random.uniform(0.01, 8.0, n_licit)       # amount
    licit[:, 1] = licit[:, 0] * np.random.uniform(0.001, 0.005, n_licit)  # fee
    licit[:, 2] = np.random.randint(1, 4, n_licit).astype(np.float32)     # inputs
    licit[:, 3] = np.random.randint(1, 3, n_licit).astype(np.float32)     # outputs
    licit[:, 4] = np.random.uniform(0.01, 0.25, n_licit)      # direct_risk
    licit[:, 5] = np.random.uniform(0.1, 2.5, n_licit)        # velocity
    licit[:, 6] = np.random.randint(6, 22, n_licit).astype(np.float32)    # time_of_day
    licit[:, 7] = np.random.uniform(0.0, 0.15, n_licit)       # neighbor_risk
    licit[:, 8] = np.random.uniform(0.0, 0.2, n_licit)        # text_risk

    # Fraud nodes
    fraud = np.zeros((n_fraud, in_features), dtype=np.float32)
    fraud[:, 0] = np.random.uniform(5.0, 150.0, n_fraud)      # amount
    fraud[:, 1] = fraud[:, 0] * np.random.uniform(0.0001, 0.0005, n_fraud)  # fee
    fraud[:, 2] = np.random.randint(4, 16, n_fraud).astype(np.float32)    # inputs
    fraud[:, 3] = np.random.randint(3, 11, n_fraud).astype(np.float32)    # outputs
    fraud[:, 4] = np.random.uniform(0.5, 0.95, n_fraud)       # direct_risk
    fraud[:, 5] = np.random.uniform(15.0, 60.0, n_fraud)      # velocity
    fraud[:, 6] = np.random.randint(0, 24, n_fraud).astype(np.float32)    # time_of_day
    fraud[:, 7] = np.random.uniform(0.4, 1.0, n_fraud)        # neighbor_risk
    fraud[:, 8] = np.random.uniform(0.5, 1.0, n_fraud)        # text_risk

    x = np.vstack([licit, fraud])
    y = np.array([0] * n_licit + [1] * n_fraud, dtype=np.int64)

    # Shuffle
    perm = np.random.permutation(num_nodes)
    x, y = x[perm], y[perm]

    # Z-score normalize the exact same columns as the simulator
    cols_to_norm = [0, 1, 2, 3, 5]
    for col in cols_to_norm:
        mean = np.mean(x[:, col])
        std = np.std(x[:, col]) + 1e-6
        x[:, col] = (x[:, col] - mean) / std

    # Edges
    edges = []
    for i in range(num_nodes):
        if i > 0:
            num_conns = min(np.random.randint(1, 4), i)
            targets = np.random.choice(i, num_conns, replace=False)
            for t in targets:
                edges.append([i, t])
                edges.append([t, i])

    if len(edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t()

    x_t = torch.tensor(x)
    y_t = torch.tensor(y)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-2)
    
    # Weighted loss for class imbalance + Label Smoothing to prevent extreme 0.000 / 1.000 probabilities
    class_weights = torch.tensor([1.0, float(n_licit) / float(n_fraud)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # Train for 200 epochs
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(x_t, edge_index)
        loss = criterion(out, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    return model

if __name__ == "__main__":
    m = pretrain_gnn_model()
    test_x = torch.randn(5, 9)
    test_edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    p, c = m.predict_prob(test_x, test_edges)
    print("Probabilities:", p)
    print("Confidences:", c)
