"""当前噪声母图坐标中的多槽位片段图与动态原子对齐。

每个槽位含软原子归属、对称内部键、竞争权重和可校准可靠性。
候选图与多个对称映射只在监督函数中边缘化，预测路径不读取真实母体。
完整图兼容性用于反向提议重采样；当前不包含事件条件化产物编辑或显式
逐步离子分子式求解，不能将软片段预测解释为完整碎裂机理恢复。
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class FragmentAlignment(nn.Module):
    def __init__(self, hidden, atom_dim, bond_dim, slots=4, temperature=1.0):
        super().__init__()
        self.slots = slots
        if temperature <= 0: raise ValueError("置信度温度必须为正数")
        self.temperature = temperature
        self.slot = nn.Parameter(torch.randn(slots, hidden) / math.sqrt(hidden))
        self.query = nn.Linear(hidden, hidden)
        self.atom = nn.Linear(hidden, hidden)
        self.edge = nn.Linear(hidden, hidden)
        self.bond = nn.Linear(hidden, bond_dim)
        self.choice = nn.Linear(hidden, 1)
        self.reliability = nn.Linear(hidden, 1)
        self.graph_atom = nn.Linear(atom_dim, hidden)
        self.graph_edge = nn.Linear(bond_dim, hidden)
        self.message = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def encode_graph(self, x, edges):
        """来源片段图编码：对原子置换不变，并通过内部键聚合拓扑。"""
        h = self.graph_atom(x)
        adjacent = edges[..., 1:].sum(-1)
        for _ in range(2):
            msg = self.message(h).unsqueeze(0) + self.graph_edge(edges)
            h = self.norm(h + (msg * adjacent.unsqueeze(-1)).sum(1)
                          / adjacent.sum(1, keepdim=True).clamp_min(1))
        return h.mean(0)

    def forward(self, peaks, atoms, pairs, node_mask):
        q = self.query(peaks).unsqueeze(2) + self.slot
        score = torch.einsum('bksh,bnh->bksn', q, self.atom(atoms)) / math.sqrt(q.shape[-1])
        membership = score.sigmoid() * node_mask[:, None, None, :]
        # Edges are decoded jointly with each slot's atom assignments.
        # Chunk by slot to avoid materializing B*K*slots*N*N*hidden.
        projected = self.edge(pairs)
        slot_logits = []
        for slot in range(self.slots):
            peak_logits = []
            for k in range(q.shape[1]):
                pair = projected + q[:,k,slot,None,None]
                peak_logits.append(self.bond(F.gelu(pair)))
            slot_logits.append(torch.stack(peak_logits, 1))
        logits = torch.stack(slot_logits, 2)
        logits = (logits + logits.transpose(3, 4)) / 2
        return {'membership': membership, 'bond': logits.softmax(-1),
                'choice': self.choice(q).squeeze(-1).log_softmax(-1),
                'confidence': (self.reliability(q).squeeze(-1) / self.temperature).sigmoid(),
                'confidence_logits': self.reliability(q).squeeze(-1), 'query': q}


def compatibility(edges, prediction, peak_mask, relations=True):
    """Whole-graph energy, including a nonseparable connectivity penalty.

    Positive scores support a complete proposed graph. No annotation data enters
    this function. Soft assignments avoid hard atom-order choices at inference.
    """
    v = prediction['membership'].float()
    p = prediction['bond'].float()
    n = v.shape[-1]
    off = ~torch.eye(n, device=v.device, dtype=torch.bool)
    inside = v.unsqueeze(-1) * v.unsqueeze(-2) * off
    boundary = (v.unsqueeze(-1) - v.unsqueeze(-2)).abs() * off
    adjacency = edges[..., 1:].sum(-1).float()
    agreement = (edges[:, None, None].float() * (p + 1e-8).log()).sum(-1)
    internal = (inside * agreement).sum((-1, -2)) / inside.sum((-1, -2)).clamp_min(1)
    cuts = (boundary * adjacency[:, None, None]).sum((-1, -2)) / 2
    # A soft Laplacian tree determinant couples every internal edge. Its size
    # normalization prevents trivially favoring tiny or empty fragments.
    weighted = inside * adjacency[:, None, None]
    lap = torch.diag_embed(weighted.sum(-1)) - weighted
    eye = torch.eye(n, device=v.device)
    regularizer = torch.diag_embed(1 - v + 0.1) + v.unsqueeze(-1) * v.unsqueeze(-2) / max(n, 1)
    logdet = torch.linalg.slogdet(lap + regularizer + 1e-4 * eye).logabsdet
    connected = logdet / v.sum(-1).clamp_min(1)
    score = internal - 0.1 * cuts.square() + 0.1 * connected
    conf = prediction['confidence'].float()
    # Include an explicit null explanation, so uncertain evidence can abstain.
    logw = prediction['choice'].float()
    slot_score = torch.logaddexp((1-conf).clamp_min(1e-8).log(), conf.clamp_min(1e-8).log() + score)
    peak_score = torch.logsumexp(logw + slot_score, -1)
    if relations and v.shape[1] > 1:
        mean_v = (logw.exp().unsqueeze(-1) * v).sum(2)
        overlap = torch.einsum('bki,bli->bkl', mean_v, mean_v)
        shared = torch.einsum('bkij,blij->bkl',
            (logw.exp()[..., None, None] * inside).sum(2) * adjacency[:, None],
            (logw.exp()[..., None, None] * inside).sum(2))
        valid = peak_mask[:, :, None] & peak_mask[:, None, :]
        valid = valid & ~torch.eye(v.shape[1], device=v.device, dtype=torch.bool)
        reliability = (logw.exp() * conf).sum(2)
        relation = shared / overlap.square().clamp_min(1)
        peak_score = peak_score + 0.05 * (relation * valid * reliability[:, None]).sum(-1) / valid.sum(-1).clamp_min(1)
    return (peak_score * peak_mask).sum(-1) / peak_mask.sum(-1).clamp_min(1)


def alignment_loss(module, prediction, batch, cfg):
    """Joint slot/candidate/occurrence marginal likelihood on annotated peaks.

    Source graphs retain parent bonds even for rearrangement events. Product
    bonds are metadata, never silently copied into parent supervision.
    Missing annotations do not supply a confidence target or a negative label.
    """
    zero = prediction['query'].sum() * 0
    terms, confidence_terms, relation_terms = [], [], []
    mode = str(cfg.get('candidate_weights', 'composite'))
    representation = str(cfg.get('fragment_representation', 'relations'))
    for b, peaks in enumerate(batch.get('candidate_mappings', [])):
        n = int(batch['node_mask'][b].sum())
        x, edges = batch['X'][b, :n].float(), batch['A'][b, :n, :n].float()
        off = ~torch.eye(n, device=x.device, dtype=torch.bool)
        supervised = []
        for k, groups in enumerate(peaks):
            if not groups:
                continue
            losses, priors, qualities = [], [], []
            metadata = batch.get('fragment_candidates', [])
            for c, mappings in enumerate(groups):
                meta = metadata[b][k][c] if metadata else {}
                ppm = meta.get('mass_error_ppm')
                sigma = max(float(cfg.get('mass_sigma_ppm', 10)), 1e-3)
                mass_logp = -0.5 * (float(ppm) / sigma) ** 2 if ppm is not None and math.isfinite(float(ppm)) else -2.0
                quality = math.exp(max(mass_logp, -30))
                if mode == 'composite':
                    quality *= (1.0 if meta.get('complete') else 0.7)
                    quality *= (0.25 if meta.get('topology_compatible') is False else 1.0)
                    quality /= math.sqrt(max(len(mappings), 1))
                if mode == 'uniform':
                    quality = 1.0
                for mapping in mappings:
                    ids = torch.as_tensor(mapping, device=x.device, dtype=torch.long)
                    v = x.new_zeros(n); v[ids] = 1
                    inside = v[:, None] * v[None, :] * off
                    pred_v = prediction['membership'][b, k, :, :n].float().clamp(1e-6, 1-1e-6)
                    node_loss = F.binary_cross_entropy(pred_v, v.expand_as(pred_v), reduction='none').mean(-1)
                    bond = prediction['bond'][b, k, :, :n, :n].float()
                    bond_loss = -(edges * (bond + 1e-8).log()).sum(-1)
                    bond_loss = (bond_loss * inside).sum((-1, -2)) / inside.sum().clamp_min(1)
                    graph = module.encode_graph(x[ids], edges[ids[:, None], ids[None, :]])
                    graph_loss = 1 - F.cosine_similarity(prediction['query'][b, k].float(), graph[None].float(), dim=-1)
                    if representation == 'statistics':
                        # A deterministic composition/bond histogram target is
                        # the statistical control; it cannot encode full topology.
                        atom_stats = x[ids].mean(0)
                        local = edges[ids[:,None],ids[None,:]]
                        pair_mask = ~torch.eye(len(ids),device=x.device,dtype=torch.bool)
                        bond_stats = (local * pair_mask[:,:,None]).sum((0,1)) / pair_mask.sum().clamp_min(1)
                        stats = torch.cat([atom_stats,bond_stats])
                        stats = F.pad(stats,(0,prediction['query'].shape[-1]-stats.shape[-1]))
                        graph_loss = F.smooth_l1_loss(prediction['query'][b,k].float(), stats.expand_as(prediction['query'][b,k]),reduction='none').mean(-1)
                    if representation in ('statistics', 'graph'):
                        node_loss = node_loss * 0
                    losses.append(node_loss + bond_loss + graph_loss)
                    priors.append(math.log(max(quality, 1e-12)) - math.log(len(mappings)))
                    qualities.append(quality)
            if not losses:
                continue
            logprior = x.new_tensor(priors).log_softmax(0)
            joint = torch.stack(losses)  # occurrences x predicted slots
            choice = prediction['choice'][b, k].float()
            terms.append(-torch.logsumexp(logprior[:, None] + choice[None] - joint, (0, 1)))
            posterior = (logprior[:, None] + choice[None] - joint.detach()).softmax(0)
            target = (posterior * x.new_tensor(qualities)[:, None]).sum(0).clamp(0, 1)
            confidence_terms.append(F.binary_cross_entropy(prediction['confidence'][b, k].float(), target))
            supervised.append((k, groups))
        # Soft relation targets marginalize mapping ambiguity instead of fixing
        # one arbitrary symmetric occurrence. Bound O(K^2), no Cartesian graphs.
        if representation == 'relations':
            for (k, left), (l, right) in zip(supervised, supervised[1:]):
                targets = []
                for lc in left:
                    for rc in right:
                        targets.append(sum(len(set(a) & set(d)) / max(len(set(a) | set(d)), 1)
                                           for a in lc for d in rc) / (len(lc) * len(rc)))
                lv = (prediction['choice'][b,k].exp()[:,None] * prediction['membership'][b,k,:,:n]).sum(0)
                rv = (prediction['choice'][b,l].exp()[:,None] * prediction['membership'][b,l,:,:n]).sum(0)
                overlap = (lv * rv).sum() / (lv + rv - lv * rv).sum().clamp_min(1)
                relation_terms.append((overlap - sum(targets) / len(targets)).square())
    return ((torch.stack(terms).mean() if terms else zero)
            + float(cfg.get('confidence_loss_weight', 0.2)) * (torch.stack(confidence_terms).mean() if confidence_terms else zero)
            + (torch.stack(relation_terms).mean() if relation_terms else zero))
