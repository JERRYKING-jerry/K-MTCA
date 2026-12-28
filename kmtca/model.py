"""Paper-aligned K-MTCA model components.

The module implements the method described by the manuscript without binding it
to a private dataset layout. Dataset adapters must provide three stay-aligned
channels, temporal masks, and an optional typed graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


CHANNELS = ("spatiotemporal", "social_semantic", "interaction")
SCALES = ("short", "medium", "long")


class TriChannelCoAttention(nn.Module):
    """Align three stay-level evidence channels with self- and cross-attention."""

    def __init__(self, input_dims: Mapping[str, int], hidden_dim: int = 64, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        missing = set(CHANNELS) - set(input_dims)
        if missing:
            raise ValueError(f"Missing input dimensions for channels: {sorted(missing)}")
        self.projections = nn.ModuleDict(
            {name: nn.Linear(int(input_dims[name]), hidden_dim) for name in CHANNELS}
        )
        self.self_attention = nn.ModuleDict(
            {
                name: nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
                for name in CHANNELS
            }
        )
        self.cross_attention = nn.ModuleDict(
            {
                f"{target}_from_{source}": nn.MultiheadAttention(
                    hidden_dim, heads, dropout=dropout, batch_first=True
                )
                for target in CHANNELS
                for source in CHANNELS
                if target != source
            }
        )
        self.channel_fusion = nn.ModuleDict(
            {name: nn.Linear(hidden_dim * 3, hidden_dim) for name in CHANNELS}
        )
        self.channel_norm = nn.ModuleDict({name: nn.LayerNorm(hidden_dim) for name in CHANNELS})
        self.channel_gate = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        channels: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        projected = {name: self.projections[name](channels[name]) for name in CHANNELS}
        key_padding_mask = None
        if valid_mask is not None:
            valid_mask = valid_mask.bool()
            projected = {
                name: values * valid_mask.unsqueeze(-1) for name, values in projected.items()
            }
            safe_valid_mask = valid_mask.clone()
            no_stays = ~safe_valid_mask.any(dim=1)
            safe_valid_mask[no_stays, 0] = True
            key_padding_mask = ~safe_valid_mask

        contextualized: Dict[str, torch.Tensor] = {}
        for target in CHANNELS:
            target_self, _ = self.self_attention[target](
                projected[target], projected[target], projected[target], key_padding_mask=key_padding_mask
            )
            sources = []
            for source in CHANNELS:
                if source == target:
                    continue
                attended, _ = self.cross_attention[f"{target}_from_{source}"](
                    projected[target],
                    projected[source],
                    projected[source],
                    key_padding_mask=key_padding_mask,
                )
                sources.append(attended)
            fused = self.channel_fusion[target](torch.cat([target_self, *sources], dim=-1))
            contextualized[target] = self.channel_norm[target](
                projected[target] + self.dropout(F.gelu(fused))
            )

        stacked = torch.stack([contextualized[name] for name in CHANNELS], dim=2)
        channel_logits = self.channel_gate(stacked).squeeze(-1)
        channel_weights = torch.softmax(channel_logits, dim=-1)
        fused_stays = (channel_weights.unsqueeze(-1) * stacked).sum(dim=2)
        if valid_mask is not None:
            fused_stays = fused_stays * valid_mask.unsqueeze(-1)
        return fused_stays, channel_weights, contextualized


class MultiScaleTemporalAggregation(nn.Module):
    """Aggregate nested short, medium, and long pre-prompt stay windows."""

    def __init__(self, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.attention_score = nn.ModuleDict({scale: nn.Linear(hidden_dim, 1) for scale in SCALES})
        self.null_tokens = nn.ParameterDict(
            {scale: nn.Parameter(torch.zeros(1, hidden_dim)) for scale in SCALES}
        )
        self.scale_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def _pool_scale(self, stays: torch.Tensor, mask: torch.Tensor, scale: str) -> torch.Tensor:
        mask = mask.bool()
        scores = self.attention_score[scale](stays).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        has_observation = mask.any(dim=1)
        safe_scores = torch.where(has_observation[:, None], scores, torch.zeros_like(scores))
        weights = torch.softmax(safe_scores, dim=1) * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pooled = torch.sum(weights.unsqueeze(-1) * stays, dim=1)
        null = self.null_tokens[scale].expand(stays.shape[0], -1)
        return torch.where(has_observation[:, None], pooled, null)

    def forward(
        self, stays: torch.Tensor, scale_masks: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        missing = set(SCALES) - set(scale_masks)
        if missing:
            raise ValueError(f"Missing temporal masks: {sorted(missing)}")
        pooled = {scale: self._pool_scale(stays, scale_masks[scale], scale) for scale in SCALES}
        concatenated = torch.cat([pooled[scale] for scale in SCALES], dim=-1)
        scale_weights = torch.softmax(self.scale_gate(concatenated), dim=-1)
        stacked = torch.stack([pooled[scale] for scale in SCALES], dim=1)
        aggregate = self.output_norm((scale_weights.unsqueeze(-1) * stacked).sum(dim=1))
        return aggregate, scale_weights, pooled


class RelationAwareGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int, dropout: float = 0.1):
        super().__init__()
        self.relation_weights = nn.Parameter(torch.empty(num_relations, hidden_dim, hidden_dim))
        self.relation_embeddings = nn.Embedding(num_relations, hidden_dim)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.relation_weights)

    def forward(self, nodes: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(nodes + self.dropout(F.gelu(self.self_projection(nodes))))
        source, target = edge_index.long()
        weights = self.relation_weights[edge_type.long()]
        messages = torch.bmm(nodes[source].unsqueeze(1), weights).squeeze(1)
        messages = messages + self.relation_embeddings(edge_type.long())
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(0, target, messages)
        degree = torch.zeros(nodes.shape[0], device=nodes.device, dtype=nodes.dtype)
        degree.index_add_(0, target, torch.ones_like(target, dtype=nodes.dtype))
        aggregate = aggregate / degree.clamp_min(1).unsqueeze(-1)
        update = self.self_projection(nodes) + aggregate
        return self.norm(nodes + self.dropout(F.gelu(update)))


class RelationAwareGraphEncoder(nn.Module):
    """Typed message passing for user, POI, time-segment, and group nodes."""

    def __init__(self, hidden_dim: int = 64, num_relations: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [RelationAwareGraphLayer(hidden_dim, num_relations, dropout) for _ in range(layers)]
        )

    def forward(self, nodes: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edge_type)
        return nodes

    @property
    def relation_embeddings(self) -> torch.Tensor:
        """Return the relation table used by the last message-passing layer.

        The paper optimizes a TransE-style auxiliary objective together with the
        emotion classifier.  Exposing the relation table keeps that objective
        attached to the same graph encoder that is used for prediction.
        """
        return self.layers[-1].relation_embeddings.weight


@dataclass
class KMTCAOutput:
    logits: torch.Tensor
    behavior_embedding: torch.Tensor
    graph_embedding: torch.Tensor
    channel_weights: torch.Tensor
    scale_weights: torch.Tensor
    node_embeddings: Optional[torch.Tensor]


class KMTCA(nn.Module):
    """Knowledge-aware Multi-timescale Tri-Channel Co-Attention network."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        num_classes: int = 3,
        hidden_dim: int = 64,
        heads: int = 4,
        num_relations: int = 4,
        graph_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.co_attention = TriChannelCoAttention(input_dims, hidden_dim, heads, dropout)
        self.temporal = MultiScaleTemporalAggregation(hidden_dim, dropout)
        self.graph_encoder = RelationAwareGraphEncoder(hidden_dim, num_relations, graph_layers, dropout)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        channels: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
        scale_masks: Mapping[str, torch.Tensor],
        node_features: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
        event_node_index: Optional[torch.Tensor] = None,
    ) -> KMTCAOutput:
        stays, channel_weights, _ = self.co_attention(channels, valid_mask)
        behavior, scale_weights, _ = self.temporal(stays, scale_masks)

        node_embeddings: Optional[torch.Tensor] = None
        graph = torch.zeros_like(behavior)
        graph_inputs = (node_features, edge_index, edge_type, event_node_index)
        if any(value is not None for value in graph_inputs):
            if any(value is None for value in graph_inputs):
                raise ValueError("All graph inputs must be provided together")
            node_embeddings = self.graph_encoder(node_features, edge_index, edge_type)
            event_node_index = event_node_index.long()
            if event_node_index.ndim == 1:
                graph = node_embeddings[event_node_index]
            elif event_node_index.ndim == 2:
                # A prediction can be associated with several graph entities
                # (user, visited POIs, time segments, and social groups).  The
                # padded value -1 is masked before pooling.
                valid_nodes = event_node_index.ge(0)
                safe_index = event_node_index.clamp_min(0)
                gathered = node_embeddings[safe_index]
                weights = valid_nodes.unsqueeze(-1).to(gathered.dtype)
                graph = (gathered * weights).sum(dim=1)
                graph = graph / weights.sum(dim=1).clamp_min(1.0)
            else:
                raise ValueError("event_node_index must have shape [batch] or [batch, nodes]")

        fused = self.fusion(torch.cat([behavior, graph], dim=-1))
        return KMTCAOutput(
            logits=self.classifier(fused),
            behavior_embedding=behavior,
            graph_embedding=graph,
            channel_weights=channel_weights,
            scale_weights=scale_weights,
            node_embeddings=node_embeddings,
        )


class FocalLoss(nn.Module):
    """Multi-class focal loss used by the manuscript's classification objective."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=-1)
        log_pt = log_prob.gather(1, targets.long().unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -self.alpha * (1.0 - pt).pow(self.gamma) * log_pt
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


def transe_margin_loss(
    node_embeddings: torch.Tensor,
    relation_embeddings: torch.Tensor,
    positive_triples: torch.Tensor,
    negative_triples: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """TransE-style margin loss for matched positive and corrupted triples."""

    def score(triples: torch.Tensor) -> torch.Tensor:
        head, relation, tail = triples.long().unbind(dim=1)
        residual = node_embeddings[head] + relation_embeddings[relation] - node_embeddings[tail]
        return residual.pow(2).sum(dim=-1)

    return F.relu(float(margin) + score(positive_triples) - score(negative_triples)).mean()
