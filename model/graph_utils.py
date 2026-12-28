# model/graph_utils.py
import networkx as nx
import torch


def nx_graph_to_adj(G, device):
    """
    NetworkX Graph -> torch adjacency matrix
    """
    nodes = list(G.nodes())
    node2id = {n: i for i, n in enumerate(nodes)}

    G = nx.relabel_nodes(G, node2id)
    adj = nx.to_numpy_array(G)

    adj = torch.tensor(adj, dtype=torch.float32).to(device)
    return adj, node2id
