import unittest

import torch

from kmtca import FocalLoss, KMTCA, transe_margin_loss


class PaperModelTest(unittest.TestCase):
    def test_forward_and_losses(self):
        torch.manual_seed(42)
        batch, stays, hidden = 3, 7, 64
        model = KMTCA(
            {"spatiotemporal": 8, "social_semantic": 6, "interaction": 5},
            hidden_dim=hidden,
            heads=4,
            num_relations=4,
        )
        channels = {
            "spatiotemporal": torch.randn(batch, stays, 8),
            "social_semantic": torch.randn(batch, stays, 6),
            "interaction": torch.randn(batch, stays, 5),
        }
        valid = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.bool,
        )
        scale_masks = {
            "short": valid & torch.tensor([[0, 0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool),
            "medium": valid & torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]], dtype=torch.bool),
            "long": valid,
        }
        node_features = torch.randn(8, hidden)
        edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]])
        edge_type = torch.tensor([0, 1, 2, 3, 0, 1])
        output = model(
            channels,
            valid,
            scale_masks,
            node_features,
            edge_index,
            edge_type,
            torch.tensor([[0, 1, -1], [2, 4, -1], [4, -1, -1]]),
        )
        self.assertEqual(tuple(output.logits.shape), (batch, 3))
        self.assertEqual(tuple(output.channel_weights.shape), (batch, stays, 3))
        self.assertEqual(tuple(output.scale_weights.shape), (batch, 3))
        self.assertTrue(torch.isfinite(output.logits).all())

        classification_loss = FocalLoss(alpha=0.25, gamma=2)(output.logits, torch.tensor([0, 1, 2]))
        relation_embeddings = torch.randn(4, hidden)
        positive = torch.tensor([[0, 0, 1], [2, 1, 3]])
        negative = torch.tensor([[0, 0, 4], [5, 1, 3]])
        graph_loss = transe_margin_loss(output.node_embeddings, relation_embeddings, positive, negative)
        self.assertTrue(torch.isfinite(classification_loss))
        self.assertTrue(torch.isfinite(graph_loss))


if __name__ == "__main__":
    unittest.main()
