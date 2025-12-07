#!/usr/bin/env python3
# hypstructure_disease90.py

import os
import math
from collections import defaultdict, deque
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Adam

EPS = 1e-9


# ============================================
#  Hyperbolic / Poincaré geometry utilities
# ============================================

def expmap0(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(EPS)
    sqrt_c = math.sqrt(c)
    factor = torch.tanh(sqrt_c * v_norm) / (sqrt_c * v_norm)
    return factor * v


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    x2 = torch.sum(x * x, dim=-1)
    y2 = torch.sum(y * y, dim=-1)
    diff2 = torch.sum((x - y) ** 2, dim=-1)

    num = 2.0 * diff2 * c
    den = (1.0 - c * x2) * (1.0 - c * y2)
    den = torch.clamp(den, min=EPS)
    z = 1.0 + num / den
    z = torch.clamp(z, min=1.0 + 1e-7)
    return torch.acosh(z)


# ============================================
#  Tree utilities
# ============================================

class DiseaseTree:
    def __init__(self, tsv_path: str, root_id: str = "90"):
        self.tsv_path = tsv_path
        self.root_id = root_id

        self.nodes: List[str] = []
        self.parent: Dict[str, str] = {}
        self.children: Dict[str, List[str]] = defaultdict(list)
        self.depths: Dict[str, int] = {}
        self.node2idx: Dict[str, int] = {}
        self.idx2node: List[str] = []
        self.descendants_idx: List[List[int]] = []
        self.tree_dist_matrix: torch.Tensor = None

        self._build_tree()
        self._build_index()
        self._compute_depths()
        self._compute_descendants()
        self._compute_tree_dist_matrix()

    def _build_tree(self):
        df = pd.read_csv(self.tsv_path, sep="\t", dtype=str)
        df["parent_id"] = df["parent_id"].fillna("")

        tmp_children = defaultdict(list)
        parent_map = {}
        for _, row in df.iterrows():
            nid = row["node_id"]
            pid = row["parent_id"]
            if pid != "":
                tmp_children[pid].append(nid)
                parent_map[nid] = pid

        queue = deque([self.root_id])
        visited = set()
        nodes = []

        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            nodes.append(cur)
            for ch in tmp_children.get(cur, []):
                queue.append(ch)

        self.nodes = nodes
        self.parent = {}
        self.children = defaultdict(list)
        for nid in nodes:
            p = parent_map.get(nid, None)
            if p is not None and p in nodes:
                self.parent[nid] = p
                self.children[p].append(nid)

    def _build_index(self):
        self.node2idx = {nid: i for i, nid in enumerate(self.nodes)}
        self.idx2node = list(self.nodes)

    def _compute_depths(self):
        depths = {}
        for nid in self.nodes:
            d = 0
            cur = nid
            while cur in self.parent:
                cur = self.parent[cur]
                d += 1
            depths[nid] = d
        self.depths = depths

    def _compute_descendants(self):
        N = len(self.nodes)
        descendants = [set() for _ in range(N)]

        for i, nid in enumerate(self.nodes):
            stack = [nid]
            while stack:
                cur = stack.pop()
                j = self.node2idx[cur]
                descendants[i].add(j)
                for ch in self.children.get(cur, []):
                    stack.append(ch)

        self.descendants_idx = [sorted(list(s)) for s in descendants]

    def _compute_tree_dist_matrix(self):
        N = len(self.nodes)
        adj = [[] for _ in range(N)]
        for child, p in self.parent.items():
            ci = self.node2idx[child]
            pi = self.node2idx[p]
            adj[ci].append(pi)
            adj[pi].append(ci)

        dist = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            d = np.full(N, np.inf, dtype=np.float32)
            d[i] = 0.0
            q = deque([i])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if d[v] == np.inf:
                        d[v] = d[u] + 1.0
                        q.append(v)
            dist[i] = d
        self.tree_dist_matrix = torch.from_numpy(dist)


# ============================================
#  CPCC + depth loss
# ============================================

def pearson_corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x - x.mean()
    y = y - y.mean()
    num = (x * y).sum()
    den = x.norm() * y.norm() + 1e-8
    return num / den


class HyperStructureDisease(nn.Module):
    def __init__(
        self,
        tree: DiseaseTree,
        dim: int = 30,
        c: float = 5.0,
        alpha_cpcc: float = 5.0,
        beta_center: float = 0.01,
        gamma_depth: float = 1.0,
        device: str = "cpu",
    ):
        super().__init__()
        self.tree = tree
        self.N = len(tree.nodes)
        self.dim = dim
        self.c = c
        self.alpha_cpcc = alpha_cpcc
        self.beta_center = beta_center
        self.gamma_depth = gamma_depth
        self.device = device

        # learnable tangent embeddings
        self.z = nn.Parameter(torch.randn(self.N, dim) * 0.01)

        # precompute buffers
        self.register_buffer("tree_dist", tree.tree_dist_matrix.to(device))
        depth_list = [tree.depths[n] for n in tree.nodes]
        depth_tensor = torch.tensor(depth_list, dtype=torch.float32, device=device)
        self.register_buffer("depths", depth_tensor)
        self.max_depth = float(depth_tensor.max().item())

        self.descendants_idx = [
            torch.tensor(idxs, dtype=torch.long, device=device)
            for idxs in tree.descendants_idx
        ]
        self.root_idx = tree.node2idx[tree.root_id]

    def forward(self):
        # ---- tangent embeddings ----
        z = self.z

        # 把 root 强制固定在 0（不让它乱跑）
        z = z.clone()
        z[self.root_idx] = 0.0

        # ---- map to Poincaré ----
        x = expmap0(z, c=self.c)      # node embeddings on ball

        # ---- prototypes: mean of descendants in tangent ----
        proto_z = []
        for idxs in self.descendants_idx:
            z_sub = z.index_select(0, idxs)
            proto_z.append(z_sub.mean(dim=0))
        proto_z = torch.stack(proto_z, dim=0)
        proto_x = expmap0(proto_z, c=self.c)  # [N, dim]

        # ---- CPCC on prototypes ----
        N = self.N
        px_exp = proto_x.unsqueeze(1).expand(N, N, self.dim)
        py_exp = proto_x.unsqueeze(0).expand(N, N, self.dim)
        dB_mat = poincare_distance(px_exp.reshape(-1, self.dim),
                                   py_exp.reshape(-1, self.dim),
                                   c=self.c).view(N, N)

        iu = torch.triu_indices(N, N, offset=1, device=self.device)
        dB = dB_mat[iu[0], iu[1]]
        dT = self.tree_dist[iu[0], iu[1]]

        corr = pearson_corr(dB, dT)
        loss_cpcc = 1.0 - corr

        # ---- centering: keep global prototype mean near origin ----
        center = proto_x.mean(dim=0)
        loss_center = center.pow(2).sum()

        # ---- depth-radius loss：强制 depth ↔ radius 单调 ----
        radius = torch.norm(x, dim=1)        # [N]
        depth_norm = self.depths / max(self.max_depth, 1.0)

        # 目标半径：在 [r_min, r_max] 区间线性增加
        r_min = 0.02
        r_max = 0.8
        target_r = r_min + (r_max - r_min) * depth_norm
        loss_depth = torch.mean((radius - target_r) ** 2)

        # ---- total loss ----
        loss = (
            self.alpha_cpcc * loss_cpcc
            + self.beta_center * loss_center
            + self.gamma_depth * loss_depth
        )

        return (
            loss,
            loss_cpcc.detach(),
            loss_center.detach(),
            loss_depth.detach(),
            x.detach(),        # node embeddings
            proto_x.detach(),  # prototypes
        )


# ============================================
#  Training loop
# ============================================

def train_hypstructure_disease90(
    tsv_path: str,
    root_id: str,
    dim: int = 30,
    c: float = 5.0,
    alpha_cpcc: float = 5.0,
    beta_center: float = 0.01,
    gamma_depth: float = 1.0,
    epochs: int = 1500,
    lr: float = 5e-4,
    device: str = None,
    save_path: str = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")
    print(f"Loading disease tree from {tsv_path} (root={root_id}) ...")

    tree = DiseaseTree(tsv_path=tsv_path, root_id=root_id)
    print(f"Loaded tree with {len(tree.nodes)} nodes.")

    model = HyperStructureDisease(
        tree=tree,
        dim=dim,
        c=c,
        alpha_cpcc=alpha_cpcc,
        beta_center=beta_center,
        gamma_depth=gamma_depth,
        device=device,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, loss_cpcc, loss_center, loss_depth, _, _ = model()
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d} | "
                f"total {loss.item():.4f} | "
                f"cpcc {loss_cpcc.item():.4f} | "
                f"center {loss_center.item():.4f} | "
                f"depth {loss_depth.item():.4f}"
            )

    # final embeddings (Poincaré)
    with torch.no_grad():
        _, _, _, _, x, _ = model()
        z = model.z.detach().cpu().numpy()
        x = x.cpu().numpy()

    if save_path is not None:
        import json
        out = {
            "node_list": tree.nodes,
            "emb_tangent": z.tolist(),
            "emb_poincare": x.tolist(),
            "curvature_c": c,
            "dim": dim,
            "alpha_cpcc": alpha_cpcc,
            "beta_center": beta_center,
            "gamma_depth": gamma_depth,
        }
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(out, f)
        print(f"Saved embeddings to: {save_path}")

    return tree.nodes, z, x


if __name__ == "__main__":
    TSV_PATH = "/home/jayding/feature_selection/data/datacode-19.tsv"
    SAVE_JSON = "/home/jayding/feature_selection/results_disease90/hypstructure_disease90_pure.json"

    nodes, emb_tan, emb_poin = train_hypstructure_disease90(
        tsv_path=TSV_PATH,
        root_id="90",
        dim=30,
        c=5.0,
        alpha_cpcc=5.0,
        beta_center=0.01,
        gamma_depth=1.0,
        epochs=1500,
        lr=5e-4,
        save_path=SAVE_JSON,
    )
