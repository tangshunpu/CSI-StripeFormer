"""Train one CSI-StripeFormer model or fine-tune it on corrected Outdoor data."""

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from dataset.cost2100 import load_ht
from utils import build_model, device_for_run, evaluate


class WarmUpCosineAnnealingLR(LRScheduler):
    """Linear warmup over ``T_warmup`` steps, then cosine anneal to ``eta_min``."""

    def __init__(self, optimizer, T_max: int, T_warmup: int, eta_min: float = 0.0, last_epoch: int = -1):
        self.T_max = max(1, int(T_max))
        self.T_warmup = max(0, int(T_warmup))
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.T_warmup > 0 and self.last_epoch < self.T_warmup:
            scale = max(1, self.last_epoch) / self.T_warmup
            return [base_lr * scale for base_lr in self.base_lrs]
        denom = max(1, self.T_max - self.T_warmup)
        progress = min(1.0, max(0.0, (self.last_epoch - self.T_warmup) / denom))
        k = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.eta_min + (base_lr - self.eta_min) * k for base_lr in self.base_lrs]


def augment_indoor(x):
    """Augment complex CSI about zero. Use the transformed CSI as input and target."""
    n = x.size(0)
    shape = (n, 1, 1, 1)
    x = x - 0.5
    for axis in (2, 3):
        x = torch.where(torch.rand(shape, device=x.device) < 0.5, x.flip(axis), x)
    theta = torch.rand(shape, device=x.device) * (2 * math.pi)
    theta *= torch.rand(shape, device=x.device) < 0.5
    rotated = torch.stack((-x[:, 1], x[:, 0]), dim=1)
    x = theta.cos() * x + theta.sin() * rotated
    if random.random() < 0.5:
        weight = random.betavariate(0.2, 0.2)
        x = torch.lerp(x, x[torch.randperm(n, device=x.device)], weight)
    if random.random() < 0.5:
        x = x + torch.randn_like(x) * 0.001
    return (x + 0.5).clamp_(0, 1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directory with train and val MAT files")
    parser.add_argument("--scenario", required=True, choices=["in", "out"])
    parser.add_argument("--cr", required=True, type=int, choices=[4, 8, 16, 32, 64])
    parser.add_argument("--output", required=True, type=Path, help="Directory for best.pt and last.pt")
    parser.add_argument("--finetune-from", type=Path, help="Initialize the Outdoor FT100 recipe")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt in --output")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, help="Peak learning rate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.finetune_from and args.scenario != "out":
        parser.error("The fine-tuning recipe requires --scenario out")
    indoor = args.scenario == "in"
    if args.epochs is None:
        args.epochs = 100 if args.finetune_from else 1000
    if args.batch_size is None:
        args.batch_size = 400 if indoor else 200
    if args.lr is None:
        args.lr = 1e-3 if args.finetune_from else (2e-4 if indoor else 1e-4)
    if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")
    return args


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train_epoch(model, loader, optimizer, scheduler, device, indoor, bf16):
    model.train()
    total = torch.zeros((), dtype=torch.float64, device=device)
    for x in loader:
        x = x.to(device, non_blocking=True)
        if indoor:
            x = augment_indoor(x)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            pred = model(x)
        loss = F.mse_loss(pred.float(), x)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.detach() * len(x)
    return total.item() / len(loader.dataset)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    best_path, last_path = args.output / "best.pt", args.output / "last.pt"
    if not args.resume and (best_path.exists() or last_path.exists()):
        raise FileExistsError("Use a fresh --output directory or --resume an existing run")
    device = device_for_run()
    cuda = device.type == "cuda"
    fine_tune = args.finetune_from is not None
    bf16 = fine_tune and cuda and torch.cuda.is_bf16_supported()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.scenario, args.cr, device)
    if fine_tune and not args.resume:
        initial = torch.load(args.finetune_from, map_location="cpu", weights_only=True)
        if (initial["scenario"], initial["cr"]) != (args.scenario, args.cr):
            raise ValueError("Initial model scenario or compression ratio does not match")
        model.load_state_dict(initial["state_dict"], strict=True)
        del initial

    train = load_ht(args.data, args.scenario, "train")
    val = load_ht(args.data, args.scenario, "val")
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=cuda)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True if fine_tune and cuda else None)
    scheduler = WarmUpCosineAnnealingLR(
        optimizer, T_max=len(loader) * args.epochs,
        T_warmup=len(loader) * (3 if fine_tune else 30), eta_min=2e-6 if fine_tune else 5e-6,
    )
    config = dict(scenario=args.scenario, cr=args.cr, epochs=args.epochs, batch_size=args.batch_size,
                  lr=args.lr, seed=args.seed, bf16=bf16, data=str(args.data.resolve()),
                  initial=str(args.finetune_from.resolve()) if fine_tune else None)
    start, best_epoch, best = 0, 0, math.inf
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["config"] != config or not best_path.is_file():
            raise ValueError("Resume requires the original settings and both last.pt and best.pt")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best_epoch, best = state["epoch"], state["best_epoch"], state["best_val_db"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    print(f"device={device}  BF16 forward={bf16}  train={len(train)}  val={len(val)}")
    for epoch in range(start + 1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, scheduler, device, args.scenario == "in", bf16)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        message = f"epoch={epoch}/{args.epochs}  loss={loss:.6g}"
        if not (fine_tune or epoch in (1, args.epochs) or epoch % 5 == 0):
            print(message, flush=True)
            continue
        score = evaluate(model, val, device).nmse_db
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite validation NMSE at epoch {epoch}")
        weights = dict(state_dict=model.state_dict(), scenario=args.scenario, cr=args.cr,
                       epoch=epoch, val_nmse=score, selection_split="val", variant="stripeformer")
        if score < best:
            best, best_epoch = score, epoch
            save(best_path, weights)
        save(last_path, dict(**weights, config=config, optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), best_epoch=best_epoch, best_val_db=best,
                             python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if cuda else None))
        print(f"{message}  val={score:.5f} dB  best={best:.5f} dB at epoch {best_epoch}", flush=True)
    print(f"Selected {best_path} at epoch {best_epoch} by validation NMSE ({best:.5f} dB).")


if __name__ == "__main__":
    main()
