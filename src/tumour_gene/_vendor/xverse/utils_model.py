# Copyright (C) 2024 Xiaohui Jiang and Jichun Xie
# Modified for tumour-gene on 2026-12-27. See the accompanying NOTICE for details.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import random
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None
    

class MLPBlock(nn.Module): 
    def __init__(self, input_dim, output_dim, hidden_dims, activation=nn.ReLU, dropout_rate=0.1):
        """
        Multi-layer Perceptron (MLP) block with Layernorm and Dropout.
        
        Args:
            input_dim (int): The input feature dimension.
            hidden_dims (list of int, optional): List of hidden layer dimensions. .
            output_dim (int): The output feature dimension.
            activation (nn.Module): Activation function to use (default: nn.ReLU).
            dropout_rate (float): Dropout probability (default: 0.1).
        """
        super(MLPBlock, self).__init__()
        layers = []
        in_dim = input_dim

        # Create hidden layers based on provided dimensions
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(activation())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim

        # Final output layer
        layers.append(nn.Linear(in_dim, output_dim))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass of the MLP block.
        """
        return self.block(x)

           
class CellEmbeddingbyGene(nn.Module):
    """
    Cell encoder that pools shared gene embeddings with learned per-gene attention.
    Adds FiLM conditioning (mask pattern -> gamma/beta) instead of additive mask embedding.
    - values: [B, N], -1 = unmeasured, >=0 observed
    - gene_emb is inherited from the outer model via set_gene_emb()
    - masks: list of one-hot numpy arrays (0/1) that define spatial panels
    """
    def __init__(self, embed_dim: int, hidden_dim: int, num_genes: int = 23045,
                 temp: float = 1.0, masks: Optional[List] = None,
                 num_tissues: int = 1):
        super().__init__()
        self.temp = float(temp)
        self.num_genes = int(num_genes)
        self.gene_emb: Optional[torch.Tensor] = None

        # Tissue embedding table (required)
        self.tissue_emb = nn.Embedding(num_tissues, num_genes)

        # Per-gene weight network: [value, mask_bit, tissue_bias] -> scalar
        self.value_net = MLPBlock(input_dim=3, output_dim=1,
                                  hidden_dims=[hidden_dim, hidden_dim])

        # Mixer along gene dimension
        self.mlp_block = MLPBlock(input_dim=num_genes, output_dim=num_genes,
                                  hidden_dims=[2*hidden_dim, 2*hidden_dim])

        # FiLM layers for mask embedding (panel effect)
        self.film_gamma = MLPBlock(input_dim=num_genes, output_dim=embed_dim,
                                   hidden_dims=[hidden_dim])
        self.film_beta  = MLPBlock(input_dim=num_genes, output_dim=embed_dim,
                                   hidden_dims=[hidden_dim])

        # Final projection
        self.output_proj = MLPBlock(input_dim=embed_dim, output_dim=hidden_dim,
                                    hidden_dims=[hidden_dim, hidden_dim])

        # Pre-convert panel masks
        self.masks: List[torch.Tensor] = []
        if masks is not None and len(masks) > 0:
            for m in masks:
                t = torch.as_tensor(m, dtype=torch.bool)
                if t.numel() != self.num_genes:
                    raise ValueError(f"Panel mask length {t.numel()} != num_genes={self.num_genes}")
                self.masks.append(t)

    def set_gene_emb(self, gene_emb: torch.Tensor):
        """Register a reference to shared gene embeddings [N, E]."""
        if gene_emb.dim() != 2:
            raise ValueError("gene_emb must be 2D [N, E].")
        if gene_emb.size(0) != self.num_genes:
            raise ValueError(f"gene_emb.size(0)={gene_emb.size(0)} != num_genes={self.num_genes}")
        self.gene_emb = gene_emb

    @torch.no_grad()
    def _apply_random_mask(self, values: torch.Tensor) -> torch.Tensor:
        """Apply stochastic masking or panel masking."""
        value_modified = values.clone()
        if not self.training:
            return value_modified

        B, N = value_modified.shape
        if N != self.num_genes:
            raise ValueError(f"values N={N} must equal num_genes={self.num_genes}")

        for i in range(B):
            detected_idx = (value_modified[i] != -1).nonzero(as_tuple=False).squeeze()
            num_detected = int(detected_idx.numel())
            if num_detected == 0:
                continue

            if num_detected < 1000:
                # Mask between 10 and ~1/5 of detected genes
                max_to_mask = max(5, int(num_detected * (1.0 / 5.0)))
                num_to_mask = random.randint(10, max_to_mask) if num_detected > 10 else num_detected
                if num_to_mask > 0:
                    selected = detected_idx[torch.randperm(num_detected,
                                                           device=value_modified.device)[:num_to_mask]]
                    value_modified[i, selected] = -1
            else:
                # 10% chance to apply a predefined panel
                use_panel = (random.random() < 0.1) and (len(self.masks) > 0)
                if use_panel:
                    panel_mask_cpu = random.choice(self.masks)             # bool tensor on CPU
                    panel_mask = panel_mask_cpu.to(value_modified.device)  # move to device
                    value_modified[i, ~panel_mask] = -1

                    if random.random() < 0.8:
                        # --- Case A: panel mask + drop 10–100 ---
                        kept_idx = (panel_mask & (value_modified[i] != -1)).nonzero(as_tuple=False).squeeze()
                        num_kept = int(kept_idx.numel())
                        if num_kept > 50:
                            num_extra_mask = random.randint(10, 100)
                            num_extra_mask = min(num_extra_mask, num_kept)
                            selected = kept_idx[torch.randperm(num_kept, device=value_modified.device)[:num_extra_mask]]
                            value_modified[i, selected] = -1
                    else:
                        # --- Case B: panel mask + add 50 extra detected genes ---
                        detected_idx_full = (values[i] != -1).nonzero(as_tuple=False).squeeze()
                        num_to_add = min(random.randint(50, 3000), int(detected_idx_full.numel()))
                        if num_to_add > 0:
                            add_back = detected_idx_full[torch.randperm(detected_idx_full.numel(), device=value_modified.device)[:num_to_add]]
                            value_modified[i, add_back] = values[i, add_back]
                else:
                    p = random.random()
                    if p < 0.2:
                        frac = random.uniform(0.1, 0.3)  # Mask 10–30%
                    elif p < 0.9:
                        frac = random.uniform(0.3, 0.5)  # Mask 30–50%
                    else:
                        frac = random.uniform(0.5, 0.75) # Mask 50–75%

                    num_to_mask = int(num_detected * frac)
                    if num_to_mask > 0:
                        selected = detected_idx[torch.randperm(num_detected,
                                                               device=value_modified.device)[:num_to_mask]]
                        value_modified[i, selected] = -1
        return value_modified

    @staticmethod
    def _build_mask(value_tensor: torch.Tensor) -> torch.Tensor:
        """Return float mask in {0,1}: 1 if measured (>=0), 0 if -1."""
        return (value_tensor != -1).float()

    def forward(self, values: torch.Tensor, tissue_id: torch.Tensor, weight_only: bool = False):
        if self.gene_emb is None:
            raise RuntimeError("gene_emb is not set. Call set_gene_emb().")

        # 1) stochastic masking
        value_modified = self._apply_random_mask(values)

        # 2) build mask and cleaned values
        mask = self._build_mask(value_modified)
        values_cleaned = torch.where(value_modified == -1,
                                     torch.zeros_like(value_modified),
                                     value_modified)
        values_cleaned = torch.log1p(values_cleaned)

        # 3) tissue bias per gene
        tissue_bias = self.tissue_emb(tissue_id)              # [B, N]
        value_input = torch.stack([values_cleaned, mask], dim=-1)  # [B, N, 2]
        value_input = torch.cat([value_input, tissue_bias.unsqueeze(-1)], dim=-1)  # [B, N, 3]

        # 4) compute raw weights
        raw_weight = self.value_net(value_input).squeeze(-1)           # [B, N]

        # 5) mixer + softmax
        processed_weight = self.mlp_block(raw_weight).unsqueeze(-1)
        masked_weight = processed_weight.masked_fill(mask.unsqueeze(-1) == 0, float('-inf'))
        attn_weights = torch.softmax(masked_weight / self.temp, dim=1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        if weight_only:
            return attn_weights, mask

        # 6) weighted pooling
        B, N = values.shape
        gene_emb = self.gene_emb
        gene_emb_expanded = gene_emb.unsqueeze(0).expand(B, -1, -1)
        weighted_emb = gene_emb_expanded * attn_weights
        cell_emb = weighted_emb.sum(dim=1)   # [B, E]

        # 7) FiLM conditioning with mask
        gamma = torch.tanh(self.film_gamma(mask)) + 1.0   # [B, E]
        beta  = self.film_beta(mask)                      # [B, E]
        cell_emb = gamma * cell_emb + beta

        # 8) projection
        cell_emb = self.output_proj(cell_emb)
        return cell_emb, attn_weights


class XVerseModel(nn.Module):
    def __init__(self, num_samples=None, hidden_dim=256,
                 total_gene=17999, eps=1e-8, masks=None,
                 num_tissues=64, total_cell_type=29):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.total_gene = total_gene
        self.has_sample = num_samples is not None

        # Embeddings
        self.gene_embedding = nn.Embedding(total_gene, hidden_dim)
        if self.has_sample:
            self.sample_emb = nn.Embedding(num_samples, hidden_dim)

        # Tissue-specific bias
        self.tissue_gene_bias = nn.Embedding(num_tissues, total_gene)

        # Encoder
        self.bio_encoder = CellEmbeddingbyGene(
            embed_dim=hidden_dim, hidden_dim=hidden_dim,
            num_genes=total_gene, masks=masks, num_tissues=num_tissues
        )
        self.bio_encoder.set_gene_emb(self.gene_embedding.weight)

        # FiLM layers (only if sample info exists)
        if self.has_sample:
            self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
            self.film_beta = nn.Linear(hidden_dim, hidden_dim)

        # Decoder and heads
        self.gene_decoder = MLPBlock(input_dim=2 * hidden_dim, output_dim=1,
                                     hidden_dims=[hidden_dim, hidden_dim])
        self.size_factor = MLPBlock(input_dim=hidden_dim, output_dim=1,
                                    hidden_dims=[hidden_dim, hidden_dim])
        if self.has_sample:
            self.sample_classifier_bio = MLPBlock(input_dim=hidden_dim, output_dim=num_samples,
                                                  hidden_dims=[hidden_dim, hidden_dim])
        self.cell_type_head = MLPBlock(input_dim=hidden_dim, output_dim=total_cell_type,
                                       hidden_dims=[hidden_dim, hidden_dim])

    def forward(self, value, tissue_id, sample_id=None, lambda_adv=1.0):
        # Encode biological signal
        z_bio, gene_weight = self.bio_encoder(value, tissue_id)

        # Always compute bio outputs
        mu_bio_logits = self.compute_mu(z_bio, tissue_id)
        size_factor_bio = F.softplus(self.size_factor(z_bio))
        mu_bio = torch.clamp(F.softmax(mu_bio_logits, dim=-1), min=self.eps) * size_factor_bio
        celltype_logits = self.cell_type_head(z_bio)

        # If no sample branch, return bio-only
        if not self.has_sample:
            return mu_bio, gene_weight.squeeze(-1), z_bio, celltype_logits

        # Otherwise use sample conditioning
        s = self.sample_emb(sample_id)
        gamma = torch.tanh(self.film_gamma(s)) + 1.0
        beta = self.film_beta(s)
        z_dec = gamma * z_bio + beta

        mu_logits = self.compute_mu(z_dec, tissue_id)
        size_factor = F.softplus(self.size_factor(z_dec))
        mu = torch.clamp(F.softmax(mu_logits, dim=-1), min=self.eps) * size_factor

        z_bio_grl = GradientReversal.apply(z_bio, lambda_adv)
        sample_logits_bio = self.sample_classifier_bio(z_bio_grl)

        return mu, mu_bio, gene_weight.squeeze(-1), z_bio, z_dec, sample_logits_bio, celltype_logits

    def compute_mu(self, z, tissue_id):
        """Compute gene-level logits = decoder(z, gene_emb) + tissue_bias"""
        gene_emb = self.gene_embedding.weight  # [G, d]
        B, G, d = z.size(0), gene_emb.size(0), gene_emb.size(1)

        z_expand = z.unsqueeze(1).expand(-1, G, -1)
        gene_expand = gene_emb.unsqueeze(0).expand(B, -1, -1)
        mu_input = torch.cat([z_expand, gene_expand], dim=-1)

        mu_logits = self.gene_decoder(mu_input).squeeze(-1)
        bias = self.tissue_gene_bias(tissue_id)
        mu_logits = mu_logits + bias
        return mu_logits
