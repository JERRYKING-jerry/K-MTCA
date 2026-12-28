import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import random


# ================= Dataset =================
class MultiScaleDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def build_multiscale_datasets(stay_df, graphs, train_ratio=0.8):
    samples = []

    for _, row in stay_df.iterrows():

        # ====== 1. 空间 / 行为特征 ======
        spatial_feat = torch.tensor([
            row.get("stay_duration", 0.0),
            row.get("move_dist", 0.0),
            row.get("num_poi", 0.0),
            row.get("hour", 12.0),
        ], dtype=torch.float32)

        spatial_feat = torch.cat([
            spatial_feat,
            torch.zeros(64 - spatial_feat.numel())
        ])

        # ====== 2. 社会特征 ======
        social_feat = torch.tensor([
            row.get("social_degree", 0.0),
            row.get("interaction_cnt", 0.0),
        ], dtype=torch.float32)

        social_feat = torch.cat([
            social_feat,
            torch.zeros(64 - social_feat.numel())
        ])

        # ====== 3. 交互 / 节律特征 ======
        interaction_feat = torch.tensor([
            row.get("checkin_freq", 0.0),
            row.get("night_ratio", 0.0),
        ], dtype=torch.float32)

        interaction_feat = torch.cat([
            interaction_feat,
            torch.zeros(64 - interaction_feat.numel())
        ])

        # ====== 4. KG 节点（用户实体） ======
        kg_node = graphs["kg"]["node2id"].get(
            f"U_{row['person_id']}", 0
        )

        label = int(row["emo"]) - 1  # 0/1/2

        samples.append({
            "spatial": spatial_feat,
            "social": social_feat,
            "interaction": interaction_feat,
            "kg_node": torch.tensor(kg_node, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long)
        })

    random.shuffle(samples)
    split = int(len(samples) * train_ratio)

    return {
        "train": MultiScaleDataset(samples[:split]),
        "test": MultiScaleDataset(samples[split:])
    }



# ================= Model =================
class GraphEncoder(nn.Module):
    def __init__(self, num_nodes, dim):
        super().__init__()
        self.embedding = nn.Embedding(num_nodes, dim)

    def forward(self, node_ids):
        return self.embedding(node_ids)



class MultiScaleFusionModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_kg_nodes):
        super().__init__()

        self.spatial_fc = nn.Linear(in_dim, hidden_dim)
        self.social_fc = nn.Linear(in_dim, hidden_dim)
        self.inter_fc = nn.Linear(in_dim, hidden_dim)

        self.kg_encoder = GraphEncoder(num_kg_nodes, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU()
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch, graphs=None):
        h_spatial = self.spatial_fc(batch["spatial"])
        h_social = self.social_fc(batch["social"])
        h_inter = self.inter_fc(batch["interaction"])

        kg_ids = batch["kg_node"]
        h_kg = self.kg_encoder(kg_ids)

        h = torch.cat([h_spatial, h_social, h_inter, h_kg], dim=-1)
        h = self.fusion(h)
        return self.classifier(h)



# ================= Train / Eval =================
def train_multiscale_fusion(
    model, datasets, graphs, optimizer, device, epochs, logger
):
    loader = DataLoader(datasets["train"], batch_size=32, shuffle=True)
    model.train()

    for ep in range(epochs):
        total_loss = 0.0

        for batch in loader:
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }

            optimizer.zero_grad()
            logits = model(batch, graphs)

            loss = nn.CrossEntropyLoss()(logits, batch["label"])
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if ep % 10 == 0:
            logger.info(f"[Fusion] Epoch {ep} | loss={total_loss:.4f}")



def evaluate_multiscale_fusion(model, datasets, graphs, device):
    loader = DataLoader(datasets["test"], batch_size=64)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }

            logits = model(batch, graphs)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(batch["label"].cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "acc": acc,
        "precision": p,
        "recall": r,
        "f1": f1
    }
