"""Graph neural network that predicts the hourly GSMaP bias (gauge - GSMaP) at every station.

One graph per hourly timestamp: nodes are stations, edges link each station to its k nearest
neighbours. The model sees all stations at the same hour and predicts each node's bias.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GATConv, SAGEConv

from gsmap_bc.graph import batch_graph, build_knn_graph


class GNNBiasCorrector(nn.Module):
    """SAGEConv -> ReLU -> GATConv -> ReLU -> MLP, one output per node.

    With `use_edge_weight=True` the Gaussian distance weight is passed to the GAT layer as a
    1-d edge feature, so it enters the attention scores. SAGEConv has no edge-weight input
    and aggregates neighbours with an unweighted mean in both settings.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        heads: int,
        dropout: float,
        use_edge_weight: bool,
    ) -> None:
        super().__init__()
        self.use_edge_weight = use_edge_weight
        self.sage = SAGEConv(in_dim, hidden_dim)
        self.gat = GATConv(
            hidden_dim,
            hidden_dim // 2,
            heads=heads,
            dropout=dropout,
            edge_dim=1 if use_edge_weight else None,
        )
        self.mlp = nn.Sequential(
            nn.Linear((hidden_dim // 2) * heads, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor
    ) -> torch.Tensor:
        h = torch.relu(self.sage(x, edge_index))
        edge_attr = edge_weight.unsqueeze(-1) if self.use_edge_weight else None
        h = torch.relu(self.gat(h, edge_index, edge_attr=edge_attr))
        return self.mlp(h)


def to_grid(
    df: pd.DataFrame, stations: list[str], columns: list[str]
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Pivot long rows to an array (n_hours, n_stations, n_columns); missing cells are NaN."""
    times = pd.DatetimeIndex(np.sort(df["timestamp"].unique()))
    layers = [
        df.pivot(index="timestamp", columns="station", values=col)
        .reindex(index=times, columns=stations)
        .to_numpy(dtype=np.float32)
        for col in columns
    ]
    return np.stack(layers, axis=-1), times


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _scale(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((x - mean) / std, nan=0.0).astype(np.float32)


def _masked_mse(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, int]:
    mask = torch.isfinite(target)
    n = int(mask.sum())
    if n == 0:
        return pred.sum() * 0.0, 0
    diff = pred[mask] - target[mask]
    return (diff**2).mean(), n


class _GraphBatcher:
    """Turns blocks of timestamps from a (T, N, F) array into batched graph tensors."""

    def __init__(self, edge_index: torch.Tensor, edge_weight: torch.Tensor, n_nodes: int):
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.n_nodes = n_nodes

    def __call__(self, x: np.ndarray, device: torch.device):
        b = x.shape[0]
        ei, ew = batch_graph(self.edge_index, self.edge_weight, b, self.n_nodes)
        xt = torch.from_numpy(x.reshape(b * self.n_nodes, -1)).to(device)
        return xt, ei.to(device), ew.to(device)


def fit_gnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    stations_meta: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[GNNBiasCorrector, dict[str, Any], list[dict[str, float]]]:
    """Train the GNN on `train_df` with early stopping on `val_df` (both long tables).

    Returns the best model, the artifacts needed for inference, and the per-epoch history.
    """
    gcfg, tcfg = cfg["gnn"], cfg["train"]
    device = _device(tcfg["device"])
    features = gcfg["node_features"]
    stations = sorted(train_df["station"].unique())
    coords = stations_meta.loc[stations, ["lat", "long"]].to_numpy(dtype=float)
    edge_index, edge_weight = build_knn_graph(
        coords, cfg["graph"]["k_neighbors"], cfg["graph"]["sigma"]
    )

    def arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        grid, _ = to_grid(df.assign(bias=df["obs"] - df["gsmap"]), stations, [*features, "bias"])
        return grid[..., :-1], grid[..., -1:]

    x_tr, y_tr = arrays(train_df)
    x_va, y_va = arrays(val_df)
    mean = np.nanmean(x_tr, axis=(0, 1))
    std = np.nanstd(x_tr, axis=(0, 1))
    std[std == 0] = 1.0
    x_tr, x_va = _scale(x_tr, mean, std), _scale(x_va, mean, std)

    model = GNNBiasCorrector(
        len(features), gcfg["hidden_dim"], gcfg["heads"], gcfg["dropout"], gcfg["use_edge_weight"]
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    amp = bool(tcfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    batcher = _GraphBatcher(edge_index, edge_weight, len(stations))
    bs = tcfg["batch_size"]
    rng = np.random.default_rng(cfg["seed"])

    best_val, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        order = rng.permutation(len(x_tr))
        train_loss, n_batches = 0.0, 0
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            x, ei, ew = batcher(x_tr[idx], device)
            y = torch.from_numpy(y_tr[idx].reshape(-1, 1)).to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=amp):
                loss, n = _masked_mse(model(x, ei, ew).float(), y)
            if n == 0:
                continue
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            train_loss += loss.item()
            n_batches += 1

        val_sum, val_n = 0.0, 0
        model.eval()
        with torch.no_grad():
            for start in range(0, len(x_va), bs):
                x, ei, ew = batcher(x_va[start : start + bs], device)
                y = torch.from_numpy(y_va[start : start + bs].reshape(-1, 1)).to(device)
                loss, n = _masked_mse(model(x, ei, ew).float(), y)
                val_sum += loss.item() * n
                val_n += n
        val_loss = val_sum / max(val_n, 1)
        history.append(
            {"epoch": epoch, "train_mse": train_loss / max(n_batches, 1), "val_mse": val_loss}
        )
        print(f"epoch {epoch}: train_mse={history[-1]['train_mse']:.4f} val_mse={val_loss:.4f}")
        if best_val - val_loss > tcfg["min_delta"]:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= tcfg["early_stop_patience"]:
                print(f"early stopping after epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    artifacts = {
        "stations": stations,
        "coords": coords.tolist(),
        "node_features": features,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
    }
    return model, artifacts, history


def predict_gnn(
    model: GNNBiasCorrector, artifacts: dict[str, Any], df: pd.DataFrame, cfg: dict[str, Any]
) -> np.ndarray:
    """Predict corrected rainfall (GSMaP + predicted bias) for each row of the long table `df`."""
    device = _device(cfg["train"]["device"])
    stations = artifacts["stations"]
    edge_index, edge_weight = build_knn_graph(
        np.asarray(artifacts["coords"]), cfg["graph"]["k_neighbors"], cfg["graph"]["sigma"]
    )
    grid, times = to_grid(df, stations, artifacts["node_features"])
    x_all = _scale(
        grid, np.asarray(artifacts["feature_mean"]), np.asarray(artifacts["feature_std"])
    )
    batcher = _GraphBatcher(edge_index, edge_weight, len(stations))
    bs = cfg["train"]["batch_size"]
    model = model.to(device).eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_all), bs):
            x, ei, ew = batcher(x_all[start : start + bs], device)
            preds.append(model(x, ei, ew).float().cpu().numpy().reshape(-1, len(stations)))
    bias = pd.DataFrame(np.concatenate(preds), index=times, columns=stations)
    bias_long = bias.stack().rename("bias").rename_axis(["timestamp", "station"]).reset_index()
    merged = df[["timestamp", "station", "gsmap"]].merge(
        bias_long, on=["timestamp", "station"], how="left"
    )
    return (merged["gsmap"] + merged["bias"]).to_numpy()


def save_gnn(path: str, model: GNNBiasCorrector, artifacts: dict[str, Any]) -> None:
    """Save weights and preprocessing state together in one file."""
    torch.save({"state_dict": model.state_dict(), "artifacts": artifacts}, path)


def load_gnn(path: str, cfg: dict[str, Any]) -> tuple[GNNBiasCorrector, dict[str, Any]]:
    """Rebuild the model from `cfg` and load weights saved by `save_gnn`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    artifacts = ckpt["artifacts"]
    gcfg = cfg["gnn"]
    model = GNNBiasCorrector(
        len(artifacts["node_features"]),
        gcfg["hidden_dim"],
        gcfg["heads"],
        gcfg["dropout"],
        gcfg["use_edge_weight"],
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, artifacts
