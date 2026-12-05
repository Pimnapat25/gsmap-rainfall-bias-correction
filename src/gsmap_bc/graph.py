"""Station graph: k nearest neighbours on (lat, long) with Gaussian edge weights."""

from __future__ import annotations

import numpy as np
import torch


def build_knn_graph(coords: np.ndarray, k: int, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Directed kNN graph over stations.

    Args:
        coords: array (n_stations, 2) of (lat, long) in degrees.
        k: neighbours per station (self excluded).
        sigma: Gaussian kernel width in degrees; weight = exp(-d^2 / (2 sigma^2)).

    Returns:
        edge_index (2, n_stations * k) in PyG's (source, target) order, with row 0 = neighbour
        and row 1 = station, so each station aggregates messages from its own k nearest
        neighbours; and edge_weight (n_stations * k,).
    """
    n = len(coords)
    if not 0 < k < n:
        raise ValueError("k must be between 1 and n_stations - 1")
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    knn = np.argsort(dists, axis=1, kind="stable")[:, :k]
    station = np.repeat(np.arange(n), k)
    neighbour = knn.reshape(-1)
    weights = np.exp(-(dists[station, neighbour] ** 2) / (2 * sigma**2))
    edge_index = torch.tensor(np.stack([neighbour, station]), dtype=torch.long)
    return edge_index, torch.tensor(weights, dtype=torch.float32)


def batch_graph(
    edge_index: torch.Tensor, edge_weight: torch.Tensor, batch_size: int, n_nodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeat one graph `batch_size` times as a disjoint union (node ids offset per copy)."""
    offsets = torch.arange(batch_size, device=edge_index.device) * n_nodes
    batched = (edge_index.unsqueeze(1) + offsets.view(1, -1, 1)).reshape(2, -1)
    return batched, edge_weight.repeat(batch_size)
