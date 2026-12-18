"""Shared model loading and COST2100 metrics."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from models import CSIStripeFormer

GROUP_SIZE = 200


def device_for_run() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(scenario: str, cr: int, device: torch.device) -> CSIStripeFormer:
    model = CSIStripeFormer(reduction=cr, scenario=scenario).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def load_model(path: Path, device: torch.device) -> tuple[CSIStripeFormer, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["scenario"], checkpoint["cr"], device)
    model.load_state_dict(checkpoint.pop("state_dict"), strict=True)
    return model.eval(), checkpoint


def nmse_ratio(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One linear error-to-signal power ratio per sample in the angular-delay domain."""
    h = target - 0.5
    diff = h - (pred - 0.5)
    error = (diff[:, 0].square() + diff[:, 1].square()).sum((1, 2))
    power = (h[:, 0].square() + h[:, 1].square()).sum((1, 2))
    return error / power.clamp_min(1e-12)


def correlation(pred: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
    """Mean absolute normalized inner product over antennas, per tone and sample."""
    h = torch.complex(pred[:, 0] - 0.5, pred[:, 1] - 0.5)
    reconstructed = torch.fft.fft(h, n=257, dim=-1)[:, :, :125]
    cross = (reconstructed.conj() * hf).sum(dim=1).abs()
    norm = reconstructed.norm(dim=1).clamp_min(1e-12) * hf.norm(dim=1).clamp_min(1e-12)
    return (cross / norm).mean()


class Scores(NamedTuple):
    nmse_db: float
    global_db: float
    rho: float | None


@torch.inference_mode()
def evaluate(model, x, device, hf=None, batch_size=GROUP_SIZE) -> Scores:
    """Preserve groups of 200 in file order even when inference uses smaller batches."""
    model.eval()
    data = TensorDataset(x) if hf is None else TensorDataset(x, hf)
    if not len(data):
        raise ValueError("Empty dataset")
    ratios, correlations = [], []
    for batch in DataLoader(data, batch_size=GROUP_SIZE, shuffle=False):
        target = batch[0].to(device)
        pred = torch.cat([model(chunk) for chunk in target.split(batch_size)])
        ratios.append(nmse_ratio(pred, target))
        if hf is not None:
            correlations.append(correlation(pred, batch[1].to(device)) * len(target))
    grouped = sum(10 * r.mean().log10().double() * len(r) for r in ratios) / len(data)
    global_db = 10 * torch.cat(ratios).double().mean().log10()
    rho = (torch.stack(correlations).double().sum() / len(data)).item() if hf is not None else None
    return Scores(grouped.item(), global_db.item(), rho)
