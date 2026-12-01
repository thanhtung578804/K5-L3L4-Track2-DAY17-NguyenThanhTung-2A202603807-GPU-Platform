"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])          # (N, 32, 32, 3) uint8
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


_NORM_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess_gpu(x: torch.Tensor) -> torch.Tensor:
    dev = x.device
    if dev not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        _NORM_CACHE[dev] = (mean, std)
    mean, std = _NORM_CACHE[dev]
    if x.ndim == 4 and x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    x = x.float().div_(255.0)
    if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                          align_corners=False, antialias=True)
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )


def infer_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    loss_tensors = []
    for x, y in loader:
        x = _preprocess_gpu(x.to(device, non_blocking=True))
        if use_cuda:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach().float())
    return torch.stack(loss_tensors).cpu().tolist()


def prepare_for_inference(model, device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        return model.to(device=device, memory_format=torch.channels_last).eval()
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    use_cuda = x.device.type == "cuda"
    x = _preprocess_gpu(x)
    if use_cuda:
        x = x.to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        return model(x)
