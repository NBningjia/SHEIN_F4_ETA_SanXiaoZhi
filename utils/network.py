"""Soft-tree residual backbone and the discrete delivery-time distribution."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils.config import CATEGORIES
from utils.data import time_features


PROBS = np.array([.01, .05, .10, .20, .35, .50, .65, .75, .80, .85, .90,
                  .93, .95, .97, .985, .995, .999], dtype="float64")
Q50, Q90, Q97 = 5, 10, 13
HOURS = 168.
EDGES = np.r_[0., 2., 4., 8., 12., 18., np.arange(24., 361., 6.),
              np.arange(372., 601., 12.), np.arange(624., 1009., 24.),
              np.arange(1056., 1441., 48.), np.arange(1560., 2161., 120.)] / HOURS


class Codebook:
    def __init__(self, counts):
        self.counts = counts
        self.sizes = [len(count) + 1 for count in self.counts]

    @classmethod
    def fit(cls, categories):
        return cls([np.bincount(categories[:, i]) for i in range(categories.shape[1])])

    def encode(self, categories, training=False):
        codes = np.empty(categories.shape, dtype="int16")
        dropout = np.empty(categories.shape, dtype="float16") if training else None
        for i, count in enumerate(self.counts):
            raw = categories[:, i]
            support = np.where(raw < len(count), count[np.minimum(raw, len(count) - 1)], 0)
            codes[:, i] = np.where((support > 0) | (raw == 0), raw + 1, 0)
            if training:
                rate = .025 if CATEGORIES[i] in {"shpp_chnl", "shpp_city_nm"} else .008
                dropout[:, i] = np.where(raw == 0, 0, rate + .12 / (1 + support / 30))
        return codes, dropout


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.transform = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.transform(x)


class TimeDistribution(nn.Module):
    def __init__(self, sizes, n_num, initials, width=192):
        super().__init__()
        emb_size = 10
        self.register_buffer("offsets", torch.tensor(np.cumsum([0, *sizes[:-1]])))
        self.embedding = nn.Embedding(sum(sizes), emb_size)
        nn.init.normal_(self.embedding.weight, std=.15)
        self.stem = nn.Linear(n_num + len(sizes) * emb_size, width)
        self.blocks = nn.Sequential(*(ResidualBlock(width, .04) for _ in range(3)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, len(initials)))
        nn.init.normal_(self.head[-1].weight, std=.01)
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor(initials, dtype=torch.float32))

    def forward(self, cat, numeric, dropout=None):
        if dropout is not None:
            cat = cat.masked_fill(torch.rand(dropout.shape, device=cat.device) < dropout, 0)
        embedding = self.embedding(cat.to(torch.int32) + self.offsets)
        hidden = self.stem(torch.cat([embedding.flatten(start_dim=1), numeric], dim=1))
        return self.head(self.blocks(hidden)).float()


class SoftTreeBlock(nn.Module):
    """Residual block of shallow differentiable oblivious trees."""

    def __init__(self, width, dropout):
        super().__init__()
        self.trees = 24
        self.depth = 4
        leaf_width, remainder = divmod(width, self.trees)
        if remainder or not leaf_width:
            raise ValueError("Hidden width must be a positive multiple of the tree count")
        self.norm = nn.LayerNorm(width)
        self.splits = nn.Linear(width, self.trees * self.depth)
        nn.init.xavier_uniform_(self.splits.weight, gain=1.5)
        nn.init.uniform_(self.splits.bias, -.8, .8)
        self.leaves = nn.Parameter(torch.empty(self.trees, 2 ** self.depth, leaf_width))
        nn.init.normal_(self.leaves, std=.2)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(width, width)

    def forward(self, x):
        right = self.splits(self.norm(x)).reshape(len(x), self.trees, self.depth).sigmoid()
        branches = torch.stack((1 - right, right), dim=-1)
        weights = branches[:, :, 0]
        for level in range(1, self.depth):
            weights = (weights.unsqueeze(-1) * branches[:, :, level].unsqueeze(-2)).flatten(-2)
        values = torch.bmm(weights.transpose(0, 1), self.leaves).transpose(0, 1).reshape_as(x)
        return x + self.output(self.dropout(values))


class SoftTreeResidual(TimeDistribution):
    """Model threshold interactions after the original input projection."""

    def __init__(self, sizes, n_num, initials, width=192):
        # Create the original stem, blocks and head in their original RNG order.
        super().__init__(sizes, n_num, initials, width=width)
        self.blocks = nn.Sequential(*(SoftTreeBlock(width, .04) for _ in range(len(self.blocks))))


def matrices(data, rows, codebook, training=False):
    cat, drop = codebook.encode(data["cat"][rows], training=training)
    columns = time_features(data, rows)
    if not np.isfinite(columns).all():
        raise ValueError("Model inputs must be finite")
    return cat, columns.astype("float16"), drop


def time_bins(values):
    return np.clip(np.searchsorted(EDGES, values, side="right") - 1, 0, len(EDGES) - 2)


def conditional_loss(logits, observed_bin, cap_bin, cap_fraction):
    """Likelihood of the elapsed duration conditional on signing by the label cutoff."""
    logp = F.log_softmax(logits, dim=1)
    prob = logp.exp()
    cumulative_before = F.pad(prob[:, :-1].cumsum(dim=1), (1, 0))
    cap = cumulative_before.gather(1, cap_bin).squeeze(1)
    cap = cap + prob.gather(1, cap_bin).squeeze(1) * cap_fraction
    curvature = logits[:, 2:] - 2 * logits[:, 1:-1] + logits[:, :-2]
    return (-logp.gather(1, observed_bin).squeeze(1) + cap.clamp_min(1e-12).log()
            + .002 * curvature.square().mean(dim=1))


def distribution_quantiles(logits, probs, edges):
    cdf = F.pad(logits.softmax(dim=1).cumsum(dim=1), (1, 0))
    levels = probs.expand(len(cdf), -1).contiguous()
    index = torch.searchsorted(cdf, levels).clamp(1, len(edges) - 1)
    lo, hi = cdf.gather(1, index - 1), cdf.gather(1, index)
    fraction = ((levels - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    return edges[index - 1] + fraction * (edges[index] - edges[index - 1])
