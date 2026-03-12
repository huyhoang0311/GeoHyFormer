import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_softmax, scatter_max
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.nn.aggr import AttentionalAggregation
from torch_geometric.data import Data

# Utilities: numerically-stable ops
def atanh_safe(x):
    # atanh(x) = 0.5 * (log1p(x) - log1p(-x))
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))

def clamp_min_eps(x, eps=1e-15):
    return torch.clamp(x, min=eps)

# Hyperbolic maps (stable)
def expmap_tensor(e, c):
    # avoid zero division/nan
    abs_c = torch.clamp(torch.abs(c), min=1e-15)
    sqrt_c = torch.sqrt(abs_c)
    e_norm = e.norm(dim=-1, keepdim=True)
    e_norm = clamp_min_eps(e_norm)
    # for negative c use tanh, positive c use tan
    tanh_part = torch.tanh(sqrt_c * e_norm) * e / (sqrt_c * e_norm)
    tan_part = torch.tan(sqrt_c * e_norm) * e / (sqrt_c * e_norm)
    cond = (c < 0).view(1, 1) if c.dim() == 0 else (c < 0).unsqueeze(-1)
    out = torch.where(cond, tanh_part, tan_part)
    return out

def proj_tensor(x, c, eps=1e-5):
    """
    Project to ball radius (1-eps)/sqrt(|c|)
    """
    abs_c = torch.clamp(torch.abs(c), min=1e-15)
    maxnorm = (1.0 - eps) / torch.sqrt(abs_c)
    norm = x.norm(dim=-1, keepdim=True)
    scale = torch.where(norm > maxnorm, maxnorm / norm, torch.ones_like(norm))
    return x * scale

# ============================================================================
# Contrastive Loss: NT-Xent (Normalized Temperature-scaled Cross Entropy)
# ============================================================================
class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss for contrastive learning.
    Supports both unsupervised and supervised (with labels) modes.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j, labels=None):
        """
        Args:
            z_i: (N, D) - embeddings from view 1
            z_j: (N, D) - embeddings from view 2
            labels: (N,) - optional labels for supervised contrastive learning
        
        Returns:
            loss: scalar
        """
        batch_size = z_i.size(0)
        device = z_i.device
        
        # Normalize embeddings
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # Concatenate representations
        z = torch.cat([z_i, z_j], dim=0)  # (2N, D)
        
        # Compute similarity matrix
        sim_matrix = torch.mm(z, z.t()) / self.temperature  # (2N, 2N)
        
        if labels is None:
            # Unsupervised NT-Xent
            # Create mask for positive pairs (diagonal blocks, excluding self-similarity)
            mask = torch.eye(batch_size, dtype=torch.bool, device=device)
            pos_mask = torch.zeros(2 * batch_size, 2 * batch_size, dtype=torch.bool, device=device)
            pos_mask[:batch_size, batch_size:] = mask
            pos_mask[batch_size:, :batch_size] = mask
            
            # Create all-pairs mask for negatives
            neg_mask = ~(torch.eye(2 * batch_size, dtype=torch.bool, device=device) | pos_mask)
            
            # For each sample, extract max similarity with positive, and logsumexp over all samples
            pos_sim = sim_matrix[pos_mask].view(2 * batch_size, 1)
            
            # Compute NT-Xent: log(exp(sim_pos) / sum_all(exp(sim)))
            neg_sum = torch.logsumexp(sim_matrix, dim=1, keepdim=True)
            loss = -torch.mean(pos_sim - neg_sum)
            
        else:
            # Supervised NT-Xent (with class labels)
            labels = torch.cat([labels, labels], dim=0)  # (2N,)
            
            # Positive mask: same class (excluding self-loops)
            mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float().to(device)
            mask = mask - torch.eye(2 * batch_size, dtype=torch.float, device=device)
            
            # Compute supervised NT-Xent loss using logsumexp for numerical stability
            # exp(sim) for all pairs
            exp_sim = torch.exp(sim_matrix)
            
            # Sum of exp(sim) for positive pairs (per sample)
            pos_sum = torch.sum(mask * exp_sim, dim=1)  # (2N,)
            
            # Sum of exp(sim) for all pairs (per sample) 
            all_sum = torch.sum(exp_sim, dim=1)  # (2N,)
            
            # Log probability: log(pos_sum / all_sum)
            # Add small eps to avoid log(0)
            eps = 1e-8
            log_probs = torch.log(torch.clamp(pos_sum, min=eps)) - torch.log(all_sum + eps)
            
            # Compute loss only for samples with positive pairs
            has_positives = (mask.sum(dim=1) > 0).float()
            loss = -(log_probs * has_positives).sum() / (has_positives.sum() + eps)
        
        return loss

# ============================================================================
# Multi-scale Time Encoding
# ============================================================================
class MultiScaleTimeEncoding(nn.Module):
    def __init__(self, time_dim=32, scales=(1.0, 24.0, 24.0*30.0)):
        """
        time_dim: base dimension (per-scale will be time_dim)
        scales: list of scale factors (seconds->units). We will log1p(dt / scale)
        Output dim = time_dim * len(scales)
        """
        super().__init__()
        assert time_dim % 2 == 0, "time_dim must be even"
        self.scales = scales
        self.time_dim = time_dim
        self.inv_freq = nn.ParameterList()
        for _ in scales:
            inv_f = 1.0 / (10000 ** (torch.arange(0, time_dim, 2).float() / time_dim))
            self.inv_freq.append(nn.Parameter(inv_f, requires_grad=False))

    def forward(self, dt):
        # dt: (E,) or (E,1)
        if dt.dim() == 2 and dt.size(1) == 1:
            dt = dt.view(-1)
        embs = []
        device = dt.device
        for s, inv_f in zip(self.scales, self.inv_freq):
            x = torch.log1p(dt / s).unsqueeze(-1).to(device)  # (E,1)
            freqs = x * inv_f.unsqueeze(0).to(device)  # (E, time_dim/2)
            emb = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)  # (E, time_dim)
            embs.append(emb)
        return torch.cat(embs, dim=-1)  # (E, time_dim * n_scales)

# ============================================================================
# Dual-space fusion transformer layer (advanced)
# ============================================================================
class DualHybridLayer(nn.Module):
    def __init__(
        self,
        d_model=128,
        n_heads=8,
        time_dim=32,
        n_edge_types=2,
        dropout=0.1,
        use_rel_qkv=True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.time_dim = time_dim

        # base projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # relation embeddings for q/k/v (edge-aware)
        self.use_rel_qkv = use_rel_qkv
        if use_rel_qkv:
            self.rel_q = nn.Embedding(n_edge_types, d_model)
            self.rel_k = nn.Embedding(n_edge_types, d_model)
            self.rel_v = nn.Embedding(n_edge_types, d_model)

        # time projection (input dim equals whatever time encoder outputs)
        self.time_proj = nn.Linear(time_dim, d_model)

        # adaptive decay MLP: input [edge_time_scalar, edge_type_emb_mean] -> per-head decay
        self.decay_mlp = nn.Sequential(
            nn.Linear(1 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, n_heads),
            nn.Tanh()
        )
        self.decay_scale = nn.Parameter(torch.ones(n_heads) * 0.5)

        # hyperbolic per-layer params
        self.c_mag = nn.Parameter(torch.tensor(1.0))
        self.hyp_beta = nn.Parameter(torch.ones(n_heads) * 1.0)

        # fusion gate: per-head logits -> sigmoid -> alpha in (0,1)
        self.logit_alpha = nn.Parameter(torch.zeros(n_heads))

        # output + FFN
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        for m in [self.W_q, self.W_k, self.W_v, self.out_proj, self.time_proj]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        if self.use_rel_qkv:
            nn.init.xavier_uniform_(self.rel_q.weight)
            nn.init.xavier_uniform_(self.rel_k.weight)
            nn.init.xavier_uniform_(self.rel_v.weight)
        nn.init.zeros_(self.logit_alpha)
        nn.init.constant_(self.hyp_beta, 1.0)
        nn.init.constant_(self.c_mag, 1.0)
        nn.init.constant_(self.decay_scale, 0.5)

    def forward(self, x, edge_index, time_emb, edge_type, edge_time):
        """
        x: (N, d_model)
        edge_index: (2, E)
        time_emb: (E, time_dim)
        edge_type: (E,) long
        edge_time: (E,) float
        """
        src, dst = edge_index
        device = x.device

        Q = self.W_q(x).view(-1, self.n_heads, self.d_head)
        K = self.W_k(x).view(-1, self.n_heads, self.d_head)
        V = self.W_v(x).view(-1, self.n_heads, self.d_head)

        q_dst = Q[dst]
        k_src = K[src]
        v_src = V[src]

        if self.use_rel_qkv:
            rel_q = self.rel_q(edge_type).view(-1, self.n_heads, self.d_head)
            rel_k = self.rel_k(edge_type).view(-1, self.n_heads, self.d_head)
            rel_v = self.rel_v(edge_type).view(-1, self.n_heads, self.d_head)
            q_dst = q_dst + rel_q
            k_src = k_src + rel_k
            v_src = v_src + rel_v

        t_proj = self.time_proj(time_emb).view(-1, self.n_heads, self.d_head)
        k_src = k_src + t_proj

        euclid_logits = (q_dst * k_src).sum(dim=-1) / math.sqrt(self.d_head)

        edge_type_scalar = edge_type.float().unsqueeze(-1) / max(1.0, float(max(1, edge_type.max().item()+1)))
        decay_input = torch.cat([edge_time.unsqueeze(-1), edge_type_scalar.to(device)], dim=-1)
        decay_raw = self.decay_mlp(decay_input)
        decay = torch.exp(self.decay_scale.view(1, -1).to(device) * decay_raw)
        euclid_logits = euclid_logits * decay

        c = -torch.abs(self.c_mag)
        m = expmap_tensor(x, c)
        m = proj_tensor(m, c)
        m_src = m[src]
        m_dst = m[dst]
        man_dist = (m_src - m_dst).norm(dim=-1).unsqueeze(-1)
        beta = self.hyp_beta.view(1, -1).to(device)
        hyp_logits = - beta * man_dist
        hyp_logits = hyp_logits * decay

        alpha = torch.sigmoid(self.logit_alpha.view(1, -1).to(device))
        logits = alpha * euclid_logits + (1.0 - alpha) * hyp_logits

        attn = scatter_softmax(logits, dst, dim=0)
        attn = self.dropout(attn)

        weighted_v = v_src * attn.unsqueeze(-1)
        agg = scatter_add(weighted_v, dst, dim=0, dim_size=x.size(0))
        agg = agg.view(-1, self.d_model)

        out = self.out_proj(agg)
        x = self.norm1(x + self.dropout(out))
        x = self.norm2(x + self.ffn(x))
        return x

# ============================================================================
# Stack + Model with robust pooling & root selection
# ============================================================================
class DualHybridStack(nn.Module):
    def __init__(self, num_layers=3, d_model=128, n_heads=8, time_dim=32, n_edge_types=2, dropout=0.1):
        super().__init__()
        self.time_enc = MultiScaleTimeEncoding(time_dim=time_dim, scales=(1.0, 3600.0, 3600.0*24.0))
        ts_out_dim = time_dim * 3
        self.layers = nn.ModuleList([
            DualHybridLayer(d_model=d_model, n_heads=n_heads, time_dim=ts_out_dim,
                            n_edge_types=n_edge_types, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, edge_index, edge_time, edge_type):
        time_emb = self.time_enc(edge_time)
        for layer in self.layers:
            x = layer(x, edge_index, time_emb, edge_type, edge_time)
        return x

# ============================================================================
# GHP Model with Contrastive Learning Support
# ============================================================================
class GHP(nn.Module):
    def __init__(self, in_dim, d_model=128, num_layers=3, n_heads=8, time_dim=32,
                 n_edge_types=2, dropout=0.1, num_classes=2, proj_dim=128):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.gtrans = DualHybridStack(num_layers=num_layers, d_model=d_model, n_heads=n_heads,
                                      time_dim=time_dim, n_edge_types=n_edge_types, dropout=dropout)
        # Use AttentionalAggregation instead of deprecated GlobalAttention
        self.att_pool = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(d_model, 1)))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
        
        # Contrastive projection head
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, proj_dim)
        )
        
        self.view_weights = nn.Parameter(torch.ones(4))
        self.root_selector = nn.Linear(d_model, 1)

    def forward(self, data: Data, return_embedding=False):
        x = data.x
        edge_index = data.edge_index
        edge_time = data.edge_time
        edge_type = data.edge_type
        batch = data.batch

        h = self.input_proj(x)
        h = self.gtrans(h, edge_index, edge_time, edge_type)

        hg_mean = global_mean_pool(h, batch)
        hg_max = global_max_pool(h, batch)
        hg_att = self.att_pool(h, batch)

        scores = self.root_selector(h).squeeze(-1)
        _, argmax = scatter_max(scores, batch, dim=0)
        root_idx = argmax.long()
        h_root = h[root_idx]

        views = torch.stack([h_root, hg_mean, hg_max, hg_att], dim=1)
        weights = torch.softmax(self.view_weights, dim=0)
        final = (views * weights.view(1, -1, 1)).sum(dim=1)
        
        logits = self.classifier(final)
        
        if return_embedding:
            # Return logits, embeddings, and projected embeddings for contrastive learning
            embeddings = final
            projected_embeddings = self.proj_head(final)
            return logits, embeddings, projected_embeddings
        else:
            return logits
