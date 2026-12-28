# model/kg_gnn.py
import torch
import torch.nn as nn


class SimpleKGGNN(nn.Module):
    """
    最小可用 KG 消息传播模块
    h_i = W ( e_i + mean_{j∈N(i)} e_j )
    """
    def __init__(self, num_nodes, emb_dim):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, emb_dim)
        self.lin = nn.Linear(emb_dim, emb_dim)

    def forward(self, node_ids, adj):
        """
        node_ids: [B]
        adj: [N, N] or sparse tensor
        """
        h = self.emb(node_ids)                     # [B, D]
        neigh = torch.matmul(adj[node_ids], h)     # [B, D]
        out = self.lin(h + neigh)
        return out
