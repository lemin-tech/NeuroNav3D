"""Inférence : 2D par coupes et 3D par fenêtre glissante."""

from __future__ import annotations

import numpy as np
import torch
from monai.inferers import SlidingWindowInferer


def predict_2d(
    model: torch.nn.Module, image: np.ndarray, device: torch.device, batch_size: int = 16
) -> np.ndarray:
    """Prédit un volume (4, H, W, D) en empilant les coupes axiales."""
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, image.shape[-1], batch_size):
            batch = image[..., start:start + batch_size].astype(np.float32)
            x = torch.from_numpy(
                np.ascontiguousarray(np.transpose(batch, (3, 0, 1, 2)))
            ).to(device)
            preds.append(model(x).argmax(1).cpu().numpy().astype(np.uint8))
    return np.moveaxis(np.concatenate(preds, 0), 0, -1)


def predict_3d(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    roi: tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.5,
) -> np.ndarray:
    """Prédit un volume (4, H, W, D) par sliding window gaussienne."""
    model.eval()
    inferer = SlidingWindowInferer(
        roi_size=roi, sw_batch_size=1, overlap=overlap, mode="gaussian"
    )
    with torch.no_grad():
        x = torch.from_numpy(image.astype(np.float32)).unsqueeze(0).to(device)
        logits = inferer(x, model)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
