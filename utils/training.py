"""Fit, save and run the two soft-tree models used in each window."""

import gc
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import nn

from utils.config import BATCH_SIZE, DAY
from utils.data import log, wait_hours
from utils.network import (
    Codebook, EDGES, HOURS, PROBS, SoftTreeResidual,
    conditional_loss, distribution_quantiles, matrices, time_bins,
)


def training_tensors(data, fit, vocab, device):
    block_size = 164_000
    output = None
    for pos in range(0, len(fit), block_size):
        arrays = matrices(data, fit[pos:pos + block_size], vocab, training=True)
        tensors = [torch.from_numpy(array) for array in arrays]
        if output is None:
            output = [torch.empty((len(fit), t.shape[1]), dtype=t.dtype, device=device) for t in tensors]
        for target, source in zip(output, tensors):
            target[pos:pos + len(source)].copy_(source)
    return output


def train_model(train, fit, cutoff, observed, *, device, seed, epochs, name):
    start = perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)
    on_gpu = device.type == "cuda"
    log(name, f"fit={len(fit):,}", f"device={device}")

    vocab = Codebook.fit(train["cat"][fit])
    remaining = (train["y"][fit] - wait_hours(train, fit)) / HOURS
    cap = (observed - train["issue_time"][fit]) / (3600 * HOURS)
    if np.min(remaining) < -1e-5 or np.any(remaining > cap + 1e-5):
        raise ValueError(f"Invalid remaining time or label cutoff for {name}")
    cats, numeric, drop = training_tensors(train, fit, vocab, device)
    observed_bin = time_bins(remaining)
    cap_bin = time_bins(cap)
    cap_fraction = np.clip((cap - EDGES[cap_bin]) / (EDGES[cap_bin + 1] - EDGES[cap_bin]), 0, 1)
    target = torch.from_numpy(observed_bin[:, None]).to(device)
    capped_at = torch.from_numpy(cap_bin[:, None]).to(device)
    cap_fraction = torch.from_numpy(cap_fraction.astype("float32")).to(device)
    initials = np.log(np.bincount(observed_bin, minlength=len(EDGES) - 1) + 20)
    payment_age = (cutoff - train["pay_time"][fit]) / DAY
    weights = np.exp2(-np.maximum(payment_age - 10, 0) / 35).astype("float32")
    weight = torch.from_numpy(weights / weights.mean()).to(device)

    net = SoftTreeResidual(vocab.sizes, numeric.shape[1], initials).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=.012, fused=on_gpu)
    scaler = torch.amp.GradScaler("cuda", enabled=on_gpu)
    steps = epochs * math.ceil(len(fit) / BATCH_SIZE)
    step = 0
    losses = []
    for epoch in range(epochs):
        begin = perf_counter()
        order = torch.randperm(len(fit), device=device)
        epoch_loss = torch.zeros((), device=device)
        for pos in range(0, len(fit), BATCH_SIZE):
            rows = order[pos:pos + BATCH_SIZE]
            blend = .17 + .83 * (.5 + .5 * math.cos(math.pi * step / steps))
            optimizer.param_groups[0]["lr"] = .0016 * blend * min(1., (step + 1) / 80)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=on_gpu):
                logits = net(cats[rows], numeric[rows].float(), drop[rows])
            per_row = conditional_loss(logits, target[rows], capped_at[rows], cap_fraction[rows])
            loss = (per_row * weight[rows]).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.detach() * len(rows)
            step += 1
        value = float(epoch_loss.item() / len(fit))
        if not np.isfinite(value):
            raise FloatingPointError(f"Non-finite training loss for {name}")
        losses.append(value)
        log(name, f"epoch {epoch + 1}/{epochs}", f"conditional NLL={value:.4f}",
            f"{perf_counter() - begin:.1f}s")
    del cats, numeric, drop, target, capped_at, cap_fraction, weight, optimizer, order
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    metadata = {
        "fit_n": len(fit),
        "fit_signed_after_cutoff": int((train["sign_time"][fit] >= cutoff).sum()),
        "max_fit_sign": int(train["sign_time"][fit].max()),
        "cutoff": cutoff,
        "observed_through": observed,
        "parameters": sum(parameter.numel() for parameter in net.parameters()),
        "training_loss": losses,
        "seconds": perf_counter() - start,
    }
    return net, vocab, metadata


@torch.inference_mode()
def predict_quantiles(net, vocab, data, query, device):
    net.eval()
    probs = torch.from_numpy(PROBS.astype("float32")).to(device)
    edges = torch.from_numpy(EDGES.astype("float32")).to(device)
    out = np.empty((len(query), len(PROBS)), dtype="float32")
    for pos in range(0, len(query), BATCH_SIZE):
        rows = query[pos:pos + BATCH_SIZE]
        cat, numeric, _ = matrices(data, rows, vocab)
        logits = net(torch.from_numpy(cat).to(device), torch.from_numpy(numeric).to(device).float())
        prediction = distribution_quantiles(logits, probs, edges).cpu().numpy() * HOURS
        out[pos:pos + len(rows)] = wait_hours(data, rows)[:, None] + prediction
    if not (np.isfinite(out).all() and (np.diff(out, axis=1) >= 0).all()):
        raise ValueError("Invalid or crossing quantiles")
    return out


def checkpoint_path(directory, fold, holdout):
    suffix = "_holdout" if holdout else ""
    return directory / f"survival_static_{fold}{suffix}.pt"


def save_checkpoint(path, state, counts, fold, holdout, train_digest, seed, epochs):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {key: value.detach().cpu() for key, value in state.items()},
        "counts": [torch.from_numpy(count) for count in counts],
        "fold": fold,
        "holdout": holdout,
        "train_sha256": train_digest,
        "seed": seed,
        "epochs": epochs,
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_checkpoint(path, fold, holdout, train_digest, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["fold"], state["holdout"], state["train_sha256"]) != (fold, holdout, train_digest):
        raise ValueError(f"Checkpoint does not match the fold and training CSV: {path}")
    vocab = Codebook([count.numpy() for count in state["counts"]])
    net = SoftTreeResidual(vocab.sizes, 19, np.zeros(len(EDGES) - 1))
    net.load_state_dict(state["model"])
    metadata = {key: state[key] for key in ("seed", "epochs")}
    return net.to(device), vocab, metadata
