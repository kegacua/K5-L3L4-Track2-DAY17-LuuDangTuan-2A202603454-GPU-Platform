"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. Optimised for Tesla T4 GPU (channels_last + FP16 + GPU preproc + batching).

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

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 2
MEAN = torch.tensor([0.491, 0.482, 0.447]).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.243, 0.262]).view(1, 3, 1, 1)
_DEV_NORM = {}


def _norm_tensors(device, dtype=torch.float32):
    key = (str(device), str(dtype))
    if key not in _DEV_NORM:
        _DEV_NORM[key] = (MEAN.to(device=device, dtype=dtype), STD.to(device=device, dtype=dtype))
    return _DEV_NORM[key]


def _preproc_gpu(x, dtype=torch.float32, channels_last=False):
    # x is uint8 (B, 3, 32, 32) on device
    x = x.float().div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean, std = _norm_tensors(x.device, torch.float32)
    x = x.sub_(mean).div_(std)
    if dtype == torch.float16:
        x = x.half()
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    return x


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        # Keep uint8 (N, 3, H, W) in memory so __getitem__ is zero-copy slice
        self.x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"].transpose(0, 3, 1, 2)))
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    kw = dict(batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    if NUM_WORKERS > 0:
        kw["persistent_workers"] = True
    return torch.utils.data.DataLoader(ParcelImages("train"), **kw)


def infer_loader():
    kw = dict(batch_size=INFER_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    if NUM_WORKERS > 0:
        kw["persistent_workers"] = True
    return torch.utils.data.DataLoader(ParcelImages("test"), **kw)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = True and device.type == "cuda"
    use_cl = True and device.type == "cuda"
    if use_cl:
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses_t = []
    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = _preproc_gpu(x, channels_last=use_cl)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses_t.append(loss.detach())
    return [float(v.item()) if torch.is_tensor(v) else float(v) for v in losses_t]


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if True and device.type == "cuda":
        model = model.half()
    if True and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model


@torch.no_grad()
def infer_step(model, x):
    dtype = torch.float16 if (True and x.device.type == "cuda") else torch.float32
    use_cl = True and x.device.type == "cuda"
    x = _preproc_gpu(x, dtype=dtype, channels_last=use_cl)
    return model(x)
