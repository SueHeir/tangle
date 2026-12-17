"""Train the CT map network on make_data volumes (PyTorch, Apple GPU by default).

usage: python train.py DATA VAL OUT [--steps N] [--crop 128] [--base 16] [--resume]

DATA and VAL may each be several folders joined by commas (e.g. dense_hard-style and varied data together).

Writes OUT/last.pt every checkpoint and OUT/best.pt at the lowest validation
loss, and one line per log interval to stdout.

Hints (--condition): each training crop is told a random part of what is true about its scan, and about a third
of them nothing at all, so one network works with any hints or none (maps.draw_hints; --blank-rate, --size-rate,
--hint-rate, --extra-rate). A network from before the newer hints grows their inputs, unread at first (--init).

Several GPUs: ``torchrun --nproc_per_node N train.py ...`` trains one network on N GPUs, one process each. Every
step, each GPU takes its own --batch crops, and their gradients are averaged before the one shared update, so a
step learns from N x --batch crops (the learning rate is unchanged). The same --steps then covers N times the
crops in about the same time; for the same crops as one GPU, give --steps / N. The first process writes the
log, validates and saves; checkpoints load as before. Started without torchrun it runs as always.
"""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from maps import (HEAD_CHANNELS, HINT_CODE, VOID, UNet3D, augment, draw_hints, load, loss_terms, normalize, scan_hints,
                  size_code, targets, widen)

AMP = None  # autocast dtype on CUDA (set from --amp)
WEIGHTS = {"heat": 1.0, "offset": 1.0, "direction": 1.0, "radius": 1.0, "classes": 1.0, "aux": 1.0}


class _ReadOnce(dict):
    """A scan's npz with each array read once: NpzFile decompresses an array again on every access, and a crop
    reads several of them more than once (the volume, the binder mask, the point tables)."""

    def __init__(self, npz):
        super().__init__()
        self.npz, self.files = npz, npz.files

    def __missing__(self, key):
        value = self[key] = self.npz[key]
        return value

    def __contains__(self, key):
        return key in self.files


class Crops(Dataset):
    def __init__(self, files, crop: int, per_volume: int, seed: int, train: bool = True, noise: float = 0.0,
                 hint_rates: dict | None = None, full_3d: bool = True, cache_size: int = 8, shading: float = 0.0):
        """``hint_rates``: ``draw_hints``' chances (blank, sizes, binder, extra) for training crops."""
        self.files, self.crop, self.per_volume, self.seed, self.train = files, crop, per_volume, seed, train
        self.noise, self.hint_rates, self.full_3d, self.shading = noise, hint_rates or {}, full_3d, shading
        self._cache_size = max(int(cache_size), 0)
        self._cache: dict[Path, _ReadOnce] = {}

    def _load(self, path: Path) -> _ReadOnce:
        if self._cache_size <= 0:
            return _ReadOnce(np.load(path))
        hit = self._cache.get(path)
        if hit is not None:
            return hit
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        data = _ReadOnce(np.load(path))
        self._cache[path] = data
        return data

    def __len__(self):
        return len(self.files) * self.per_volume

    def __getitem__(self, item):
        rng = np.random.default_rng((self.seed, item, int(time.time() * 1e3) if self.train else 0))
        data = self._load(self.files[item // self.per_volume])
        shape = data["volume"].shape
        low = [int(rng.integers(0, s - self.crop + 1)) if self.train else (s - self.crop) // 2 for s in shape]
        window = tuple(slice(l, l + self.crop) for l in low)
        sample = targets(data, window)
        # Scaled by the scan's own greys, or by the stored ones (fiber-free scans have no fiber grey; see empty.py)
        grey = tuple(float(g) for g in data["grey"]) if "grey" in data else None
        sample["image"] = normalize(data["volume"], grey)[window][None]
        # The hints, as a user would give them: in training, a random part of what is true about the scan (often
        # nothing; see draw_hints); in validation, everything for every other scan and nothing for the rest, so
        # the best checkpoint is the best one both ways.
        truth = scan_hints(data)
        if self.train:
            said = draw_hints(truth, rng, **self.hint_rates)
        else:
            said = truth if (item // self.per_volume) % 2 == 0 else {}
        if self.train:
            sample = augment(sample, rng, full_3d=self.full_3d)
            # Grey level jitter: real scans differ in contrast and offset.
            sample["image"] = (sample["image"] * rng.uniform(0.8, 1.25) + rng.uniform(-0.1, 0.1)).astype(np.float32)
            if self.shading > 0 and rng.random() < 0.5:
                # Smooth 3D linear + cupping bias field (simulates beam hardening / scanner intensity drift).
                nz, ny, nx = sample["image"].shape[1:]
                gz = np.linspace(-1.0, 1.0, nz, dtype=np.float32)[:, None, None]
                gy = np.linspace(-1.0, 1.0, ny, dtype=np.float32)[None, :, None]
                gx = np.linspace(-1.0, 1.0, nx, dtype=np.float32)[None, None, :]
                slope = rng.uniform(-self.shading, self.shading, size=3).astype(np.float32)
                cup = np.float32(rng.uniform(-0.5 * self.shading, 0.5 * self.shading))
                ramp = 1.0 + slope[0] * gz + slope[1] * gy + slope[2] * gx + cup * (gx * gx + gy * gy - np.float32(0.67))
                sample["image"] = (sample["image"] * np.clip(ramp, np.float32(0.6), np.float32(1.4))[None]).astype(np.float32)
            if self.noise > 0 and rng.random() < 0.7:
                # Correlated noise: CT reconstructions often have noise correlated over about a
                # voxel, which the simulated scans mostly lack; without it the network can call
                # blotchy void "dim coarse fiber". Sd up to --noise (1 = the fine axis).
                from scipy.ndimage import gaussian_filter

                field = gaussian_filter(rng.standard_normal(sample["image"].shape[1:]).astype(np.float32),
                                        rng.uniform(0.6, 1.3, size=3))
                field *= rng.uniform(0.3, 1.0) * self.noise / max(float(field.std()), 1e-6)
                sample["image"] = sample["image"] + field[None]
        sample["code"] = size_code(**said)  # after the flips, which act on every map
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sample.items()}


def save(state, path: Path):
    """Write then rename, so a reader never sees a half-written checkpoint."""
    torch.save(state, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def bare(model):
    """The network itself (inside the wrapper that shares it across GPUs, if any)."""
    return getattr(model, "module", model)


def run_batch(model, batch, device, deep_supervision: bool = False):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    net = bare(model)
    code = batch["code"] if getattr(net, "condition", False) else None
    with torch.autocast("cuda", dtype=AMP or torch.float32, enabled=AMP is not None):
        if deep_supervision and getattr(net, "aux", None) is not None:
            out, aux_outs = net.forward_with_aux(batch["image"], code) if model is net else (model(batch["image"], code) if code is not None else model(batch["image"]), None)
        else:
            out = model(batch["image"], code) if code is not None else model(batch["image"])
            aux_outs = None
    aux_f = [(lvl, a.float()) for lvl, a in aux_outs] if aux_outs else None
    terms = loss_terms(out.float(), batch, aux_outs=aux_f)
    return sum(WEIGHTS[k] * v for k, v in terms.items()), terms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("val")
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1,
                        help="training crops per step (a big GPU sits partly idle on one 128^3 crop); validation "
                             "stays one crop at a time, so its loss compares across batch sizes")
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--arch", choices=["res", "res_attn", "res_attn2", "plain"], default="res",
                        help="network architecture: res (residual blocks, trilinear upsample, split heads, deep supervision) or plain (legacy)")
    parser.add_argument("--no-deep-supervision", action="store_true", help="disable decoder deep supervision on res arch")
    parser.add_argument("--ema", type=float, default=0.995, help="EMA weight decay (0 = off; validated and saved as best.pt)")
    parser.add_argument("--no-full-3d", action="store_true", help="restrict augmentation to xy-plane symmetries (legacy)")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init", type=Path, help="start from this checkpoint's weights (fine-tuning)")
    parser.add_argument("--blank-rate", type=float, default=0.35,
                        help="share of training crops given no hints at all (the network must work without them)")
    parser.add_argument("--size-rate", type=float, default=0.6,
                        help="of the other crops, the share given the fiber types' diameters")
    parser.add_argument("--hint-rate", type=float, default=0.5,
                        help="of the other crops, the share told whether there is binder")
    parser.add_argument("--extra-rate", type=float, default=0.5,
                        help="of the other crops, the share given each further hint: the types' section shapes and "
                             "hollowness (with the diameters), and whether there are broken pieces, dust, voids")
    parser.add_argument("--class-weight", type=float, default=1.0,
                        help="weight of the 3-way (background / fiber / binder) loss")
    parser.add_argument("--fiber-positive", type=float, default=2.0, help="extra weight on true fiber voxels")
    parser.add_argument("--binder-positive", type=float, default=9.0, help="extra weight on true binder voxels")
    parser.add_argument("--condition", action="store_true", help="add the fiber-size conditioning (FiLM)")
    parser.add_argument("--widen", type=int, help="with --init: widen that network to this base width (Net2Net)")
    parser.add_argument("--noise", type=float, default=0.0, help="correlated-noise augmentation sd (0 = off)")
    parser.add_argument("--shading", type=float, default=0.0,
                        help="smooth 3D beam-hardening / shading ramp amplitude (0 = off; e.g. 0.18)")
    parser.add_argument("--balance", type=float, default=1.0,
                        help="per-folder sampling exponent: 1.0 = uniform over files, 0.5 = sqrt-balanced by folder")
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off", help="mixed precision (CUDA only)")
    parser.add_argument("--refresh-every", type=int, default=0,
                        help="re-list the data folders every N steps (0 = once per pass), so scans still arriving join")
    parser.add_argument("--pace", action="append", default=[], metavar="DIR:TOTAL",
                        help="at each refresh, wait until DIR holds its share of TOTAL scans (TOTAL x the share of "
                             "steps done by the next refresh)")
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="leave out the volumes listed in this file, one per line: a path, FOLDER/NAME or NAME "
                             "(.npz optional; e.g. those overlaps.py finds with fibers through each other, or an "
                             "audit's cuts). Read again at every listing, so lines added while training runs take "
                             "effect at the next pass; may be given more than once")
    args = parser.parse_args()

    def skipped() -> set[str]:
        names = set()
        for path in args.exclude:
            if path.exists():
                names.update(line.strip().removesuffix(".npz") for line in path.read_text().splitlines() if line.strip())
        return names

    def volumes(folders: str) -> list[Path]:
        """The scans in the folders (a folder that doesn't exist yet has none), less the excluded ones and any
        written in the last minute (a generator may still be writing it)."""
        skip, now = skipped(), time.time()
        return sorted(f for d in folders.split(",") for f in Path(d).glob("*.npz")
                      if not {f.stem, f"{f.parent.name}/{f.stem}", str(f.with_suffix(""))} & skip
                      and now - f.stat().st_mtime > 60)

    # Several GPUs (torchrun sets WORLD_SIZE): one process per GPU, gradients averaged across them each step.
    shared = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = 0, 1
    if shared:
        import torch.distributed as dist

        # a long timeout: the others wait while the first process validates or (--pace) waits for scans
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(hours=12))
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
    else:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    first = rank == 0  # the process that logs, validates and saves
    global AMP
    cuda = device.startswith("cuda")
    AMP = None if args.amp == "off" or not cuda else {"bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
    scaler = torch.amp.GradScaler("cuda", enabled=AMP is torch.float16)
    args.out.mkdir(parents=True, exist_ok=True)
    import maps as maps_module

    WEIGHTS["classes"] = args.class_weight
    maps_module.FIBER_POSITIVE = args.fiber_positive
    maps_module.BINDER_POSITIVE = args.binder_positive

    if args.init:
        source = load(args.init, "cpu")
        src_arch = getattr(source, "arch", "plain")
        # Allow upgrading res/res_attn -> res_attn2 via --init --arch res_attn2; otherwise keep source's arch.
        if not (src_arch in ("res", "res_attn") and args.arch in ("res_attn", "res_attn2") and args.arch != src_arch):
            args.arch = src_arch
        args.base = source.down[0].conv1.out_channels if src_arch in ("res", "res_attn", "res_attn2") else source.down[0][0].out_channels
        hints_in = source.film[0].in_features if getattr(source, "condition", False) else HINT_CODE
        if source.layout == "classes" and hints_in == HINT_CODE and args.arch == src_arch:
            model = source.to(device)
        elif source.layout in ("classes", "fibers", "bonds", "bondpoints"):
            model = UNet3D(base=args.base, group_sizes=source.group_sizes, condition=source.condition,
                           arch=args.arch).to(device)
            grown = model.state_dict()
            for name, value in source.state_dict().items():
                if name not in grown:
                    continue
                target = grown[name].clone()
                if target.shape == value.shape:
                    target = value.clone()
                else:
                    target.zero_()
                    target[tuple(slice(0, n) for n in value.shape)] = value
                grown[name] = target
            if args.arch == "plain":
                for new_channel in range(source.head.out_channels, HEAD_CHANNELS):
                    grown["head.bias"][new_channel] = -4.0
                if source.layout != "classes":
                    grown["head.weight"][VOID] = 0.0
                    grown["head.bias"][VOID] = 0.0
            model.load_state_dict(grown, strict=False)
        else:
            model = UNet3D(base=args.base, group_sizes=source.group_sizes, arch=args.arch).to(device)
            weights = source.state_dict()
            head_w, head_b = weights.pop("head.weight"), weights.pop("head.bias")
            model.load_state_dict(weights, strict=False)
            with torch.no_grad():
                model.head.weight[:10] = head_w[:10]
                model.head.bias[:10] = head_b[:10]
    else:
        model = UNet3D(base=args.base, arch=args.arch).to(device)
    if args.widen:  # after --init has grown the outputs and hint inputs, so the wide network has them all
        if not args.init:
            raise SystemExit("--widen widens the --init network: give --init too")
        try:
            model = widen(model.cpu(), args.widen).to(device)
        except ValueError as error:
            raise SystemExit(f"--widen: {error}") from None
        args.base = args.widen
    step, best = 0, float("inf")
    if args.condition and not getattr(model, "condition", False):
        conditioned = UNet3D(base=args.base, channels=model.head.out_channels, group_sizes=model.group_sizes,
                             condition=True, arch=getattr(model, "arch", args.arch)).to(device)
        conditioned.load_state_dict(model.state_dict(), strict=False)
        model = conditioned
    if args.resume and (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
    ema_state = None
    if args.ema > 0 and first:
        ema_state = (state.get("ema") if (args.resume and (args.out / "last.pt").exists() and "ema" in state)
                     else {k: v.detach().clone() for k, v in model.state_dict().items()})
    if shared:  # every process holds the same weights; the wrapper averages the gradients across GPUs
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    if args.resume and (args.out / "last.pt").exists():
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, best = state["step"], state["best"]
    if first:
        (args.out / "config.json").write_text(json.dumps({**vars(args), "data": args.data, "val": args.val,
                                                           "out": str(args.out), "init": str(args.init),
                                                           "weights": WEIGHTS, "gpus": world}, indent=1,
                                                          default=str) + "\n")

    if first:
        val_files = volumes(args.val)
        # Validation crops are the same every time, so any number of workers gives the same loss; more of them
        # keep a fast GPU from idling through each check.
        val_loader = DataLoader(Crops(val_files, args.crop, 1, 0, train=False), batch_size=1,
                                num_workers=max(2, args.workers))
    started, window, waited = time.perf_counter(), [], 0.0  # waited: time the loop spent waiting for crops
    while step < args.steps:
        # Pacing: hold training until each paced folder has its share of the scans for the coming steps.
        for spec in args.pace if first else []:
            folder, total = spec.rsplit(":", 1)
            span = args.refresh_every or args.steps
            need = min(int(total), int(np.ceil(int(total) * min(1.0, (step + span) / args.steps))))
            while (have := len(list(Path(folder).glob("*.npz")))) < need:
                print(f"PAUSED step {step}: {folder} has {have}/{need} scans, waiting", flush=True)
                time.sleep(120)
        # Re-list each pass (or every --refresh-every steps) so volumes still being generated join as they land.
        # With several GPUs the first process lists them for all, so every process works through the same list.
        files = volumes(args.data) if first else None
        if shared:
            box = [files]
            dist.broadcast_object_list(box, src=0)
            files = box[0]
        rates = {"blank": args.blank_rate, "sizes": args.size_rate, "binder": args.hint_rate, "extra": args.extra_rate}
        crops = Crops(files, args.crop, 2, step * world + rank, noise=args.noise, hint_rates=rates,
                      full_3d=not args.no_full_3d, shading=args.shading)
        # several GPUs: each takes its own share of the crops (the same number each, so they stay in step)
        if shared:
            share = torch.utils.data.distributed.DistributedSampler(crops, num_replicas=world, rank=rank, seed=step)
        elif args.balance < 1.0:
            from collections import Counter
            counts = Counter(p.parent for p in files)
            w_file = [counts[p.parent] ** (args.balance - 1.0) for p in files]
            w_crop = torch.as_tensor([w for w in w_file for _ in range(crops.per_volume)], dtype=torch.double)
            gen = torch.Generator().manual_seed(step + 1)
            share = torch.utils.data.WeightedRandomSampler(w_crop, num_samples=len(crops), replacement=True, generator=gen)
        else:
            share = None
        loader = DataLoader(crops, batch_size=args.batch, shuffle=share is None, sampler=share, drop_last=True,
                            num_workers=args.workers, persistent_workers=False, prefetch_factor=2,
                            # pinned batches: a helper thread copies each one into page-locked memory, so the
                            # host-to-GPU copy runs alongside the step instead of in the training loop itself
                            pin_memory=device.startswith("cuda"))
        model.train()
        tick = time.perf_counter()
        use_ds = not args.no_deep_supervision and not shared and getattr(bare(model), "aux", None) is not None
        for batch in loader:
            waited += time.perf_counter() - tick
            loss, terms = run_batch(model, batch, device, deep_supervision=use_ds)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if ema_state is not None:
                decay = min(args.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for k, v in bare(model).state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                        else:
                            ema_state[k].copy_(v)
            refresh = args.refresh_every and step % args.refresh_every == 0
            window.append({k: v.detach() for k, v in terms.items()})  # read at the log line: no GPU wait per step
            if step % args.log_every == 0:
                mean = {k: float(torch.stack([w[k] for w in window]).mean()) for k in window[0]} if first else {}
                window = []
                # data: seconds per step spent waiting for crops (near the step time = the CPU is the limit)
                if first:
                    print(f"step {step} files {len(files)} " + (f"gpus {world} " if shared else "")
                          + " ".join(f"{k} {v:.4f}" for k, v in mean.items())
                          + f" lr {scheduler.get_last_lr()[0]:.2e} {time.perf_counter() - started:.0f} s"
                          + f" data {waited / args.log_every:.3f} s/step", flush=True)
                waited = 0.0
            if (step % args.val_every == 0 or step == args.steps) and first:
                net = bare(model)  # validated and saved as one plain network, whatever trained it
                saved_raw = None
                if ema_state is not None:
                    saved_raw = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    net.load_state_dict(ema_state)
                net.eval()
                with torch.no_grad():
                    vals = [run_batch(net, b, device) for b in val_loader]
                val = float(np.mean([float(v[0]) for v in vals]))
                parts = {k: np.mean([float(v[1][k]) for v in vals]) for k in vals[0][1]}
                print(f"VAL step {step} loss {val:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items()), flush=True)
                state = {"model": {k: v.detach().clone() for k, v in net.state_dict().items()},
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "step": step, "best": min(best, val), "base": args.base,
                         "arch": getattr(net, "arch", "plain"),
                         "condition": bool(getattr(net, "condition", False)), "layout": "classes",
                         "group_sizes": net.group_sizes}
                if saved_raw is not None:
                    state["ema"] = state["model"]
                    net.load_state_dict(saved_raw)
                save(state, args.out / "last.pt")
                if val < best:
                    best = val
                    save(state, args.out / "best.pt")
                model.train()
            if shared and (step % args.val_every == 0 or step == args.steps):
                dist.barrier()  # the others wait while the first validates
            if step >= args.steps or refresh:
                break
            tick = time.perf_counter()
    if shared:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
