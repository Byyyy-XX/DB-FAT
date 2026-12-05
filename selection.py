"""P-aware pilot-mask generation used by DB-FAT."""
from __future__ import annotations

import numpy as np
import torch

from utils.config import Config


def initial_probe_mask(batch_size: int, *, training: bool, device: torch.device) -> torch.Tensor:
    """One initial probe per region: random in training, fixed at index 0 in evaluation."""
    shape = (batch_size, Config.M, 1, Config.N_X, Config.N_Y)
    mask = torch.zeros(shape, device=device)
    if training:
        indices = torch.randint(Config.LOCAL_CANDIDATES, (batch_size, Config.M), device=device)
    else:
        indices = torch.zeros((batch_size, Config.M), dtype=torch.long, device=device)
    mask.view(batch_size, Config.M, -1).scatter_(2, indices.unsqueeze(-1), 1.0)
    return mask


def random_indices(batch_size: int, p: int, *, device: torch.device,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniformly choose P distinct local candidate indices per region."""
    if not 1 <= p <= Config.LOCAL_CANDIDATES:
        raise ValueError(f"P must be in [1, {Config.LOCAL_CANDIDATES}]")
    scores = torch.rand((batch_size, Config.M, Config.LOCAL_CANDIDATES),
                        device=device, generator=generator)
    return scores.topk(p, dim=-1).indices


def score_guided_indices(score_map: torch.Tensor, p: int,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Paper policy: rank-shift for P=1; stratified rank selection for P>=2.

    Args:
        score_map: [B, M, 1, Nx, Ny] predicted candidate scores.
        p: number of distinct positions selected in each local region.
    Returns:
        Selected local indices [B, M, P]. For P>=2, the final axis follows
        the score-rank group order used for cyclic slot assignment.
    """
    if score_map.ndim != 5 or score_map.shape[1:] != (
        Config.M, 1, Config.N_X, Config.N_Y
    ):
        raise ValueError("score_map must have shape [B, 64, 1, 4, 4]")
    if not 1 <= p <= Config.LOCAL_CANDIDATES:
        raise ValueError(f"P must be in [1, {Config.LOCAL_CANDIDATES}]")

    batch_size = score_map.shape[0]
    scores = score_map.reshape(batch_size, Config.M, Config.LOCAL_CANDIDATES)
    order = scores.argsort(dim=-1, descending=True, stable=True)

    if p == 1:
        # Region m (zero-based) selects descending-score rank m mod 16.
        ranks = torch.arange(Config.M, device=scores.device) % Config.LOCAL_CANDIDATES
        return order.gather(-1, ranks.view(1, -1, 1).expand(batch_size, -1, -1))

    selected = torch.empty((batch_size, Config.M, p), dtype=torch.long,
                           device=scores.device)
    # Split the ranked list into P disjoint groups and draw one from each.
    edges = [(q * Config.LOCAL_CANDIDATES) // p for q in range(p + 1)]
    for q in range(p):
        lo, hi = edges[q], edges[q + 1]
        offset = torch.randint(hi - lo, (batch_size, Config.M),
                               device=scores.device, generator=generator)
        rank = lo + offset
        selected[..., q] = order.gather(-1, rank.unsqueeze(-1)).squeeze(-1)
    return selected


def indices_to_mask(indices: torch.Tensor) -> torch.Tensor:
    """Convert [B,M,P] local indices to [B,M,1,4,4] binary masks."""
    if indices.ndim != 3 or indices.shape[1] != Config.M:
        raise ValueError("indices must have shape [B, 64, P]")
    mask = torch.zeros((indices.shape[0], Config.M, Config.LOCAL_CANDIDATES),
                       dtype=torch.float32, device=indices.device)
    mask.scatter_(-1, indices, 1.0)
    return mask.view(-1, Config.M, 1, Config.N_X, Config.N_Y)


def random_mask(batch_size: int, p: int, *, device: torch.device,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniform random mask with P distinct positions per region."""
    return indices_to_mask(random_indices(batch_size, p, device=device, generator=generator))


def score_guided_mask(score_map: torch.Tensor, p: int,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Convert the paper's P-aware score-guided selection into a mask."""
    return indices_to_mask(score_guided_indices(score_map, p, generator=generator))


def assign_pilot_slots(indices: torch.Tensor, total_slots: int = Config.PILOT_SLOTS) -> torch.Tensor:
    """Cyclically assign selected indices to T slots.

    Returns a binary mask [B, M, T, 4, 4]. Each slot selects exactly one
    local position; the P selected positions are visited cyclically.
    """
    if indices.ndim != 3 or indices.shape[1] != Config.M:
        raise ValueError("indices must have shape [B, 64, P]")
    if total_slots < 1 or indices.shape[-1] < 1:
        raise ValueError("total_slots and P must be positive")
    batch_size, _, p = indices.shape
    slot_indices = indices[:, :, torch.arange(total_slots, device=indices.device) % p]
    masks = torch.zeros((batch_size, Config.M, total_slots, Config.LOCAL_CANDIDATES),
                        dtype=torch.float32, device=indices.device)
    masks.scatter_(-1, slot_indices.unsqueeze(-1), 1.0)
    return masks.view(batch_size, Config.M, total_slots, Config.N_X, Config.N_Y)

def make_training_mask(score_map: torch.Tensor, p: int, *, device: torch.device,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """Mix score-guided and uniform-random masks with equal probability."""
    if torch.rand((), device=device, generator=generator).item() < Config.RANDOM_MASK_PROB:
        return random_mask(score_map.shape[0], p, device=device, generator=generator)
    return score_guided_mask(score_map, p, generator=generator)
