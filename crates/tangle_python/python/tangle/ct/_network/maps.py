# Copied from examples/ct_unet/maps.py by its sync_package.py: change that file, then run it again.
"""The CT map network: a 3D U-Net from a scan to maps a fiber fitter reads easily.

Output channels, per voxel (vectors in voxel units, components in (x, y, z)
order; arrays in (z, y, x) order like the scans):

* 0: axis heatmap logit. The target is exp(-d^2 / 2 s^2) with d the distance
  to the nearest true axis and s = max(1, 0.3 r): a sharp ridge on every
  centerline, so touching fibers stay separate ridges.
* 1-3: offset from the voxel center to its own fiber's axis.
* 4-9: fiber direction as the sign-free tensor t t^T (xx, yy, zz, xy, xz, yz).
* 10: fiber (vs void) logit.
* 11: log of the local fiber radius (voxels; the equal-area radius of the fiber the voxel belongs to).
* 10, 12, 13 together: one 3-way call per voxel, fiber (10), binder (12) or background (13) logits under one
  softmax, so a voxel is never both fiber and binder. ``predict`` returns the fiber and binder probabilities in
  10 and 12 (``FIBER``, ``BINDER``) and drops 13.

There is no bond output: bonds are found afterwards from the binder and the traced fibers (``bonds.py``). Earlier
networks (layout "bondpoints") had a bond-point heatmap in channel 13 and independent fiber and binder logits;
they still load, and ``predict`` ignores their bond points.

No fiber types: the network only finds fibers, whatever their material, and the radius map lets the tracer and
the per-fiber typing (``fiber_types.py``) work for any mix of sizes. The first networks (13 channels: void /
fine / coarse logits in place of 10-11) still load; ``predict`` turns their output into this layout.
"""

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HEAT, OFFSET, DIRECTION, FIBER, RADIUS = slice(0, 1), slice(1, 4), slice(4, 10), slice(10, 11), slice(11, 12)
BINDER = slice(12, 13)  # binder logit (the binder probability in predict's maps)
VOID = slice(13, 14)  # background logit of the 3-way call (network output only; not in predict's maps)
FIBER_POSITIVE = 2.0  # extra loss weight on true fiber voxels
BINDER_POSITIVE = 9.0  # extra loss weight on true binder voxels (binder is ~1% of the voxels)
SIZE_BINS = np.linspace(np.log(3.0), np.log(32.0), 16)  # log-diameter bins (voxels) of the size code
SIZE_CODE = len(SIZE_BINS) + 1 + 3  # the first hints: the bins, 1 = sizes known, then binder (known, present, size)
TYPE_SLOTS = 4  # fiber types described one by one, thinnest first
SLOT = 6  # per type: given, log diameter, shape known, flatness, hollow known, hollow
EXTRAS = ("broken", "dust", "voids")  # things besides fibers and binder, each yes / no / not said
HINT_CODE = SIZE_CODE + TYPE_SLOTS * SLOT + 2 * len(EXTRAS)  # every hint (networks from before take the first 20)


def size_code(diameters=None, bonds: bool | None = None, bond_ratio: float | None = None, *, ratios=None,
              hollow=None, broken: bool | None = None, dust: bool | None = None,
              voids: bool | None = None) -> np.ndarray:
    """What is known about the scan, as the network's conditioning vector. Every part is optional: None (or an
    empty list) means "not said", and all zeros (nothing said) is a case the network trains on too.

    ``diameters``: the fiber types' diameters (voxels; equal-area for ovals), as a soft histogram over log
    diameter (each a Gaussian bump 0.1 wide in log) plus a "known" flag, and (the thinnest four) one by one.
    ``ratios``: per type, the thickness over the width of its section (1 = round, 0.5 = twice as wide as thick),
    and ``hollow``: per type, True for fibers with an empty core; both in the order of ``diameters``, with None
    for a type nobody says. ``bonds``: True (there is binder: bonds, webs or blobs), False (no binder) or None;
    ``bond_ratio``: the rough bond radius over the thinner fiber's radius, if known. ``broken``, ``dust``,
    ``voids``: True (the sample has short broken fiber pieces / dust particles / voids), False or None.

    The first SIZE_CODE entries are the hints of the first conditioned networks, unchanged, so those networks
    (which read only that much) see exactly what they were trained with."""
    code = np.zeros(HINT_CODE, np.float32)
    n = len(SIZE_BINS)
    if diameters is not None and len(diameters):
        for d in diameters:
            code[:n] = np.maximum(code[:n], np.exp(-0.5 * ((SIZE_BINS - np.log(d)) / 0.1) ** 2))
        code[n] = 1.0
        order = np.argsort(diameters, kind="stable")[:TYPE_SLOTS]
        for slot, t in enumerate(order):
            k = SIZE_CODE + slot * SLOT
            code[k] = 1.0
            code[k + 1] = (np.log(diameters[t]) - SIZE_BINS[0]) / (SIZE_BINS[-1] - SIZE_BINS[0])
            if ratios is not None and ratios[t] is not None:
                code[k + 2], code[k + 3] = 1.0, 1.0 - float(ratios[t])
            if hollow is not None and hollow[t] is not None:
                code[k + 4], code[k + 5] = 1.0, float(bool(hollow[t]))
    if bonds is not None:
        code[n + 1] = 1.0
        code[n + 2] = 1.0 if bonds else 0.0
        if bonds and bond_ratio:
            code[n + 3] = float(bond_ratio)
    for e, said in enumerate((broken, dust, voids)):
        if said is not None:
            k = SIZE_CODE + TYPE_SLOTS * SLOT + 2 * e
            code[k], code[k + 1] = 1.0, float(bool(said))
    return code


def scan_hints(data) -> dict:
    """Everything a user could truthfully say about a make_data scan (``size_code``'s arguments, with the
    diameters as each type's median equal-area diameter). Scans from before the hints were stored carry no
    hollow fibers, broken pieces, dust or voids, which is what they say."""
    files = data.files
    typ, rad, fid = data["p_typ"], data["p_rad"], data["p_fid"]
    if "type_info" in files:  # per type: diameter, thickness / width, hollow
        info = np.asarray(data["type_info"], np.float64).reshape(-1, 3)
        diameters, ratios, hollow = info[:, 0].tolist(), info[:, 1].tolist(), (info[:, 2] > 0.5).tolist()
    else:
        kinds = np.unique(typ)
        diameters = [2.0 * float(np.median(rad[typ == t])) for t in kinds]
        ratios, hollow = [1.0] * len(kinds), [False] * len(kinds)
        if "semi_axes" in files:  # one row per fiber (one-based ids, as p_fid)
            semi = np.asarray(data["semi_axes"], np.float64).reshape(-1, 2)
            ids, first = np.unique(fid, return_index=True)
            if len(ids) and ids.max() <= len(semi):
                ratio = semi[ids - 1].min(1) / np.maximum(semi[ids - 1].max(1), 1e-9)
                ratios = [round(float(np.median(ratio[typ[first] == t])), 3) for t in kinds]
    bonded = "bond_labels" in files and bool(data["bond_labels"].any())
    binder = bool(data["binder_mask"].any()) if "binder_mask" in files else bonded
    flags = np.asarray(data["hint_flags"]).astype(bool).tolist() if "hint_flags" in files else [False] * 3
    return {"diameters": diameters, "ratios": ratios, "hollow": hollow, "bonds": binder,
            "bond_ratio": float(data["bond_ratio"]) if bonded and "bond_ratio" in files else None,
            **dict(zip(EXTRAS, flags))}


def draw_hints(truth: dict, rng: np.random.Generator, blank: float = 0.35, sizes: float = 0.6,
               binder: float = 0.5, extra: float = 0.5) -> dict:
    """``size_code`` arguments for one training crop: what a user might say about the scan, never wrong but
    often incomplete. With chance ``blank`` nothing at all; otherwise each part on its own: the diameters
    (``sizes``; each off by ~10%, as a user's estimate is), and with them the section shapes and hollowness
    (``extra`` each), the binder (``binder``; with the bond size half the time when bonded), and each of
    broken pieces, dust and voids (``extra``)."""
    if rng.random() < blank:
        return {}
    said = {}
    if rng.random() < sizes:
        said["diameters"] = [d * float(np.exp(rng.normal(0.0, 0.1))) for d in truth["diameters"]]
        if rng.random() < extra:
            said["ratios"] = [float(np.clip(r + rng.normal(0.0, 0.05), 0.1, 1.0)) if r < 0.97 else 1.0
                              for r in truth["ratios"]]
        if rng.random() < extra:
            said["hollow"] = list(truth["hollow"])
    if rng.random() < binder:
        said["bonds"] = truth["bonds"]
        if truth["bonds"] and truth["bond_ratio"] and rng.random() < 0.5:
            said["bond_ratio"] = truth["bond_ratio"] * float(np.exp(rng.normal(0.0, 0.15)))
    for key in EXTRAS:
        if rng.random() < extra:
            said[key] = truth[key]
    return said
CHANNELS = 13  # predict's maps: heat, offset, direction, fiber, radius, binder
HEAD_CHANNELS = 14  # the network's outputs: the same, plus the background logit of the 3-way call
_OLD_TYPE = slice(10, 13)  # the first networks' void / fine / coarse logits
_OLD_RADIUS = (2.75, 6.75)  # voxels: what "fine" and "coarse" meant for them


def levels(volume: np.ndarray) -> tuple[float, float]:
    """The grey levels normalize maps to 0 and 1: the median (void) and the 99.5th percentile."""
    low, high = np.percentile(volume, [50.0, 99.5])
    return float(low), float(high)


def normalize(volume: np.ndarray, grey: tuple[float, float] | None = None) -> np.ndarray:
    """The scan as float32 with the void near 0 and bright fibers near 1 (robust percentiles).
    Tiles of one scan pass the whole scan's ``grey`` levels, so they all scale alike.
    Extreme bright-dust outliers are clamped to [-5, 10] so Conv3d activations stay well-behaved."""
    v = volume.astype(np.float32)
    low, high = grey or levels(v)
    scaled = (v - np.float32(low)) / np.float32(max(high - low, 1e-6))
    return np.clip(scaled, np.float32(-5.0), np.float32(10.0))


def _binder(data, window, shape):
    """The binder target: all binder (bonds and coatings) when stored, else the bond voxels, else none. (Fiber
    voxels win over binder in ``targets``.)"""
    for key in ("binder_mask", "bond_labels"):
        if key in data:
            a = data[key] if window is None else data[key][window]
            return (a > 0)[None].astype(np.float32)
    return np.zeros((1, *shape), np.float32)


def targets(data, window=None) -> dict:
    """Training targets for ``data`` (a make_data npz), optionally in a (z, y, x) slice ``window``.

    In float32, with the voxel centres broadcast along each axis rather than built as a (z, y, x, 3) grid: this
    is most of the CPU time of a training crop."""
    near = data["near"] if window is None else data["near"][window]
    labels = data["labels"] if window is None else data["labels"][window]
    pos, tan, fid, rad = (data[f"p_{k}"] for k in ("pos", "tan", "fid", "rad"))
    if not len(pos):  # a fiber-free scan (empty.py): one placeholder point, which no voxel is near
        pos, tan, fid, rad = np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), np.zeros(1, np.int32), \
            np.ones(1, np.float32)
    nz, ny, nx = near.shape
    z0, y0, x0 = (0, 0, 0) if window is None else (window[0].start, window[1].start, window[2].start)
    has = near >= 0
    i = np.where(has, near, 0)
    p = pos.astype(np.float32, copy=False)[i]
    offset = np.empty((3, nz, ny, nx), np.float32)  # (x, y, z) components
    np.subtract(p[..., 0], np.arange(nx, dtype=np.float32) + np.float32(x0 + 0.5), out=offset[0])
    np.subtract(p[..., 1], (np.arange(ny, dtype=np.float32) + np.float32(y0 + 0.5))[:, None], out=offset[1])
    np.subtract(p[..., 2], (np.arange(nz, dtype=np.float32) + np.float32(z0 + 0.5))[:, None, None], out=offset[2])
    r = rad.astype(np.float32, copy=False)[i]
    sigma = np.maximum(np.float32(1.0), np.float32(0.3) * r)
    heat = np.exp(np.float32(-0.5) * (offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2) / (sigma * sigma))
    heat[~has] = 0.0
    # Offsets and directions only where the voxel's nearest axis is its own fiber's.
    own = (has & (labels > 0) & (fid[i] == labels)).astype(np.float32)
    t = tan.astype(np.float32, copy=False)[i]
    direction = np.stack([t[..., 0] ** 2, t[..., 1] ** 2, t[..., 2] ** 2, t[..., 0] * t[..., 1],
                          t[..., 0] * t[..., 2], t[..., 1] * t[..., 2]], axis=0)
    offset *= own
    direction *= own
    return {
        "heat": heat[None],
        "offset": offset,
        "direction": direction,
        "own": own[None],
        "fiber": (labels > 0)[None].astype(np.float32),
        "binder": _binder(data, window, labels.shape) * (labels <= 0)[None],
        "radius": (np.log(np.maximum(r, np.float32(0.5))) * own)[None],
    }


# Vector-component fixes for the 48 octahedral 3D symmetries (all 6 axis permutations x 8 sign flips; arrays (C, z, y, x)).
_DIR_INDEX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}
_DIR_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def flip(sample: dict, axis: int) -> dict:
    """Mirror along x (axis 0), y (1) or z (2) of the (x, y, z) components."""
    array_axis = {0: -1, 1: -2, 2: -3}[axis]
    out = {k: np.flip(v, array_axis) for k, v in sample.items()}  # views: the caller makes them contiguous once
    out["offset"][axis] *= -1
    for c, (a, b) in zip(range(3, 6), [(0, 1), (0, 2), (1, 2)]):
        if axis in (a, b):
            out["direction"][c] *= -1
    return out


def permute_axes(sample: dict, perm: tuple[int, int, int]) -> dict:
    """Permute (x, y, z) axes by ``perm``: new axis ``i`` comes from old axis ``perm[i]``."""
    if perm == (0, 1, 2):
        return sample
    # Array spatial axes are (z, y, x) = (2, 1, 0) in (x, y, z) indexing.
    spatial = tuple(2 - perm[2 - k] for k in range(3))
    out = {}
    for k, v in sample.items():
        lead = tuple(range(v.ndim - 3))
        out[k] = np.transpose(v, lead + tuple(v.ndim - 3 + a for a in spatial))
    out["offset"] = out["offset"][list(perm)]
    dir_perm = [_DIR_INDEX[(perm[a], perm[b])] for a, b in _DIR_PAIRS]
    out["direction"] = out["direction"][dir_perm]
    return out


def swap_xy(sample: dict) -> dict:
    return permute_axes(sample, (1, 0, 2))


_PERMS_3D = ((0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0))


def augment(sample: dict, rng: np.random.Generator, full_3d: bool = True) -> dict:
    """Random 3D octahedral symmetry (48 symmetries when ``full_3d``, else 16 xy-plane symmetries)."""
    if full_3d:
        sample = permute_axes(sample, _PERMS_3D[int(rng.integers(0, 6))])
    elif rng.random() < 0.5:
        sample = swap_xy(sample)
    for axis in range(3):
        if rng.random() < 0.5:
            sample = flip(sample, axis)
    return sample


def block(cin, cout, groups=None):
    groups = groups or min(8, cout // 4)
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
    )


class ResBlock3D(nn.Module):
    """Two 3x3x3 Conv-GroupNorm-SiLU layers with a residual skip connection."""

    def __init__(self, cin: int, cout: int, groups: int | None = None):
        super().__init__()
        groups = groups or min(8, cout // 4)
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, cout)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class UpBlock3D(nn.Module):
    """Trilinear 2x upsample followed by a 3x3x3 conv (avoids ConvTranspose3d checkerboard artifacts)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="trilinear", align_corners=False))


class SplitHead(nn.Module):
    """Separate geometry (heat, offset, direction, radius) and semantic (fiber, binder, void) heads
    reassembled into the standard 14-channel layout."""

    def __init__(self, cin: int, channels: int = HEAD_CHANNELS, groups: int | None = None):
        super().__init__()
        self.out_channels = channels
        groups = groups or min(8, cin // 4)
        self.geo = nn.Sequential(
            nn.Conv3d(cin, cin, 3, padding=1, bias=False), nn.GroupNorm(groups, cin), nn.SiLU(inplace=True),
            nn.Conv3d(cin, 11, 1),  # heat (0), offset (1-3), direction (4-9), radius (11)
        )
        self.sem = nn.Sequential(
            nn.Conv3d(cin, cin, 3, padding=1, bias=False), nn.GroupNorm(groups, cin), nn.SiLU(inplace=True),
            nn.Conv3d(cin, channels - 11, 1),  # fiber (10), binder (12), void (13)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, s = self.geo(x), self.sem(x)
        # Reassemble into [0..9: geo[:10], 10: fiber=s[:,0:1], 11: radius=g[:,10:11], 12..: binder/void=s[:,1:]]
        return torch.cat([g[:, :10], s[:, 0:1], g[:, 10:11], s[:, 1:]], dim=1)


class _AttnBlock3D(nn.Module):
    """Pre-norm multi-head self-attention + SiLU MLP block for 3D bottleneck tokens."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        # Zero-init residual projections so the block starts as an exact identity at step 0.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        h = self.heads
        q = q.view(b, n, h, c // h).transpose(1, 2)
        k = k.view(b, n, h, c // h).transpose(1, 2)
        v = v.view(b, n, h, c // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(y)
        return x + self.mlp(self.norm2(x))


def _pos_embed_3d(nz: int, ny: int, nx: int, dim: int, device, dtype) -> torch.Tensor:
    """Dynamic 3D sinusoidal positional encoding for arbitrary (nz, ny, nx) bottleneck grids."""
    # Split channels into 3 even bands for z, y, x.
    cz = (dim // 6) * 2
    cy = (dim // 6) * 2
    cx = dim - cz - cy

    def band(length: int, c: int) -> torch.Tensor:
        half = c // 2
        pos = torch.linspace(-1.0, 1.0, length, device=device, dtype=torch.float32)
        freq = torch.exp(torch.linspace(0.0, math.log(10.0), half, device=device, dtype=torch.float32)) * math.pi
        ang = pos[:, None] * freq[None, :]
        return torch.cat([ang.sin(), ang.cos()], dim=-1)

    ez = band(nz, cz)[:, None, None, :].expand(nz, ny, nx, cz)
    ey = band(ny, cy)[None, :, None, :].expand(nz, ny, nx, cy)
    ex = band(nx, cx)[None, None, :, :].expand(nz, ny, nx, cx)
    pe = torch.cat([ez, ey, ex], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.reshape(1, nz * ny * nx, dim).to(dtype=dtype)


class BottleneckAttn3D(nn.Module):
    """Global 3D self-attention at the U-Net bottleneck (e.g. 8x8x8 = 512 tokens on 128^3 crops)."""

    def __init__(self, dim: int, heads: int = 8, depth: int = 2):
        super().__init__()
        while dim % heads != 0 and heads > 1:
            heads //= 2
        self.blocks = nn.ModuleList([_AttnBlock3D(dim, heads=heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, nz, ny, nx = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        pe = _pos_embed_3d(nz, ny, nx, c, x.device, x.dtype)
        h = tokens + pe
        for blk in self.blocks:
            h = blk(h)
        # Subtract pe so the zero-init residual starts as exact identity on x.
        return (h - pe).transpose(1, 2).reshape(b, c, nz, ny, nx)


class AxialAttn3D(nn.Module):
    """3D Axial Self-Attention (Z, Y, X) for finer-scale feature maps (e.g. Level 3: 16x16x16 at 8x downsample).
    Zero-initialized residual projections so it starts as an exact identity when initialized from res_attn."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        while dim % heads != 0 and heads > 1:
            heads //= 2
        self.heads = heads
        self.norm_z = nn.LayerNorm(dim)
        self.qkv_z = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_z = nn.Linear(dim, dim)
        self.norm_y = nn.LayerNorm(dim)
        self.qkv_y = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_y = nn.Linear(dim, dim)
        self.norm_x = nn.LayerNorm(dim)
        self.qkv_x = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_x = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        for layer in (self.proj_z, self.proj_y, self.proj_x, self.mlp[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _axis_attn(self, x: torch.Tensor, norm, qkv, proj, axis: int) -> torch.Tensor:
        # x: (B, C, D, H, W); attend along spatial axis (2=D, 3=H, 4=W)
        perm = [0] + [a for a in (2, 3, 4) if a != axis] + [axis, 1]
        inv = [0] * 5
        for i, p in enumerate(perm):
            inv[p] = i
        t = x.permute(*perm).contiguous()  # (B, A1, A2, L, C)
        b, a1, a2, L, c = t.shape
        t2 = t.view(b * a1 * a2, L, c)
        # 1D sinusoidal positional encoding along this axis
        half = c // 2
        pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=torch.float32)
        freq = torch.exp(torch.linspace(0.0, math.log(10.0), half, device=x.device, dtype=torch.float32)) * math.pi
        ang = pos[:, None] * freq[None, :]
        pe = torch.cat([ang.sin(), ang.cos()], dim=-1)
        if pe.shape[-1] < c:
            pe = F.pad(pe, (0, c - pe.shape[-1]))
        pe = pe[None].to(dtype=t2.dtype)
        q, k, v = qkv(norm(t2 + pe)).chunk(3, dim=-1)
        h = self.heads
        q = q.view(b * a1 * a2, L, h, c // h).transpose(1, 2)
        k = k.view(b * a1 * a2, L, h, c // h).transpose(1, 2)
        v = v.view(b * a1 * a2, L, h, c // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b * a1 * a2, L, c)
        t2 = t2 + proj(y)
        return t2.view(b, a1, a2, L, c).permute(*inv).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._axis_attn(x, self.norm_z, self.qkv_z, self.proj_z, axis=2)
        x = self._axis_attn(x, self.norm_y, self.qkv_y, self.proj_y, axis=3)
        x = self._axis_attn(x, self.norm_x, self.qkv_x, self.proj_x, axis=4)
        b, c, d, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = t + self.mlp(self.norm_mlp(t))
        return t.transpose(1, 2).reshape(b, c, d, h, w)


class UNet3D(nn.Module):
    def __init__(self, base: int = 16, levels: int = 4, channels: int = HEAD_CHANNELS, group_sizes=None,
                 condition: bool = False, code_size: int = HINT_CODE, arch: str = "res"):
        """``group_sizes``: channels per norm group at each level (default: 8 groups, at least 4 channels each);
        a widened network keeps its source's group sizes, so the old channels stay in groups of their own.
        ``arch``: ``"res_attn2"`` (res_attn + Level-3 3D axial attention + global-to-fine bottleneck gating),
        ``"res_attn"`` (residual U-Net + 3D bottleneck self-attention), ``"res"`` (residual blocks,
        trilinear+conv upsampling, split geo/semantic heads, deep supervision aux heads) or ``"plain"`` (legacy)."""
        super().__init__()
        self.arch = arch
        is_res = arch in ("res", "res_attn", "res_attn2")
        widths = [base * 2**k for k in range(levels + 1)]
        self.group_sizes = list(group_sizes) if group_sizes else None
        g = [w // group_sizes[k] for k, w in enumerate(widths)] if group_sizes else [None] * len(widths)
        make_block = ResBlock3D if is_res else block
        self.down = nn.ModuleList([make_block(1, widths[0], g[0])] + [make_block(widths[k], widths[k + 1], g[k + 1])
                                                                      for k in range(levels)])
        self.bottleneck_attn = BottleneckAttn3D(widths[-1], heads=8, depth=2) if arch in ("res_attn", "res_attn2") else None
        self.level3_attn = AxialAttn3D(widths[-2], heads=8) if (arch == "res_attn2" and levels >= 2) else None
        if arch == "res_attn2":
            self.gate_widths = [widths[k] for k in range(min(3, levels))]
            self.global_gate = nn.Sequential(
                nn.Linear(widths[-1], 128), nn.SiLU(), nn.Linear(128, 2 * sum(self.gate_widths)),
            )
            nn.init.zeros_(self.global_gate[-1].weight)
            nn.init.zeros_(self.global_gate[-1].bias)
        else:
            self.gate_widths = None
            self.global_gate = None
        if is_res:
            self.up = nn.ModuleList([UpBlock3D(widths[k + 1], widths[k]) for k in range(levels)])
            self.merge = nn.ModuleList([ResBlock3D(2 * widths[k], widths[k], g[k]) for k in range(levels)])
            self.head = SplitHead(widths[0], channels, g[0])
            # Deep supervision aux heads at decoder levels 1 (1/2 scale) and 2 (1/4 scale): heat + 3-way classes
            self.aux = nn.ModuleList([nn.Conv3d(widths[k], 4, 1) for k in range(1, min(3, levels))])
        else:
            self.up = nn.ModuleList([nn.ConvTranspose3d(widths[k + 1], widths[k], 2, stride=2) for k in range(levels)])
            self.merge = nn.ModuleList([block(2 * widths[k], widths[k], g[k]) for k in range(levels)])
            self.head = nn.Conv3d(widths[0], channels, 1)
            self.aux = None
        # Optional conditioning on what the user says about the scan (``size_code``): a small network turns the
        # code into a per-channel scale and shift after every block (FiLM). Its last layer starts at zero, so a
        # conditioned network starts out computing exactly what the network it was made from computes.
        self.condition = condition
        if condition:
            self.film_widths = [widths[k] for k in range(levels + 1)] + [widths[k] for k in range(levels)]
            self.film = nn.Sequential(nn.Linear(code_size, 64), nn.SiLU(), nn.Linear(64, 2 * sum(self.film_widths)))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def _run(self, x, code=None):
        films = None
        if self.condition:
            if code is None:
                code = torch.zeros((x.shape[0], self.film[0].in_features), device=x.device)
            films = list(torch.split(self.film(code), [2 * w for w in self.film_widths], dim=1))

        def apply(y, i):
            if films is None:
                return y
            scale, shift = films[i].chunk(2, dim=1)
            return y * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]

        skips = []
        for k, layer in enumerate(self.down):
            x = apply(layer(x if k == 0 else F.max_pool3d(x, 2)), k)
            skips.append(x)
        x = skips.pop()
        if getattr(self, "bottleneck_attn", None) is not None:
            x = self.bottleneck_attn(x)
        gates = None
        if getattr(self, "global_gate", None) is not None:
            g_vec = x.mean(dim=(2, 3, 4))
            gates = list(torch.split(self.global_gate(g_vec), [2 * w for w in self.gate_widths], dim=1))
        aux_outs = []
        for k in reversed(range(len(self.up))):
            x = apply(self.merge[k](torch.cat([self.up[k](x), skips.pop()], dim=1)), len(self.down) + k)
            if k == len(self.up) - 1 and getattr(self, "level3_attn", None) is not None:
                x = self.level3_attn(x)
            if gates is not None and k < len(gates):
                sc, sh = gates[k].chunk(2, dim=1)
                x = x * (1 + sc[:, :, None, None, None]) + sh[:, :, None, None, None]
            if self.aux is not None and 1 <= k <= len(self.aux):
                aux_outs.append((k, self.aux[k - 1](x)))
        return self.head(x), aux_outs

    def forward(self, x, code=None):
        return self._run(x, code)[0]

    def forward_with_aux(self, x, code=None):
        """Return ``(out, aux_outs)`` where ``aux_outs`` is a list of ``(level, logits_4ch)`` for deep supervision."""
        return self._run(x, code)


def _soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-batch soft Dice loss on a single class probability map (N, z, y, x)."""
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    # Only average over batch items where the class is present or predicted, avoiding NaN on empty crops.
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def loss_terms(out: torch.Tensor, batch: dict, aux_outs=None) -> dict:
    heat = batch["heat"]
    weight = 1.0 + 9.0 * (heat > 0.1)
    own = batch["own"]
    n_own = own.sum().clamp(min=1.0)
    fiber = batch["fiber"]
    binder = batch["binder"]
    # Radius-normalized offset loss: a 0.5-voxel error on a thin 3.5-voxel fiber matters far more than on a
    # 28-voxel fiber, matching the 0.5*r centerline F1 metric.
    r_scale = torch.clamp(torch.exp(batch["radius"]), min=1.5)
    offset_err = F.smooth_l1_loss(out[:, OFFSET] / r_scale, batch["offset"] / r_scale, reduction="none", beta=0.25)
    # Direction MSE + unit-trace regularization (tr(t t^T) = 1).
    pred_dir = out[:, DIRECTION]
    dir_mse = ((pred_dir - batch["direction"]) ** 2 * own).sum() / (6 * n_own) * 10.0
    trace_pen = (((pred_dir[:, 0] + pred_dir[:, 1] + pred_dir[:, 2] - 1.0) ** 2) * own[:, 0]).sum() / n_own
    # 3-way weighted CE + soft Dice on fiber and binder (boosts thin binder menisci & webs).
    logits = class_logits(out)
    ce = (F.cross_entropy(logits, class_target(batch), reduction="none")
          * (1.0 + FIBER_POSITIVE * fiber[:, 0] + BINDER_POSITIVE * binder[:, 0])).mean()
    probs = torch.softmax(logits, dim=1)
    dice = 0.5 * (_soft_dice_loss(probs[:, 1], fiber[:, 0]) + _soft_dice_loss(probs[:, 2], binder[:, 0]))
    terms = {
        "heat": (F.binary_cross_entropy_with_logits(out[:, HEAT], heat, reduction="none") * weight).mean(),
        "offset": (offset_err * own).sum() / (3 * n_own),
        "direction": dir_mse + 0.5 * trace_pen,
        "radius": (F.smooth_l1_loss(out[:, RADIUS], batch["radius"], reduction="none", beta=0.1) * own).sum() / n_own,
        "classes": ce + 0.5 * dice,
    }
    if aux_outs:
        aux_total = out.new_tensor(0.0)
        for level, aux in aux_outs:
            scale = 2 ** level
            h_ds = F.avg_pool3d(heat, scale)
            f_ds = (F.avg_pool3d(fiber, scale) > 0.25).float()
            b_ds = (F.avg_pool3d(binder, scale) > 0.25).float()
            t_ds = torch.where(f_ds[:, 0] > 0.5, 1, torch.where(b_ds[:, 0] > 0.5, 2, 0)).long()
            w_ds = 1.0 + 9.0 * (h_ds > 0.1)
            h_loss = (F.binary_cross_entropy_with_logits(aux[:, 0:1], h_ds, reduction="none") * w_ds).mean()
            c_loss = (F.cross_entropy(aux[:, 1:4], t_ds, reduction="none")
                      * (1.0 + FIBER_POSITIVE * f_ds[:, 0] + BINDER_POSITIVE * b_ds[:, 0])).mean()
            aux_total = aux_total + (0.25 / level) * (h_loss + c_loss)
        terms["aux"] = aux_total
    return terms


def class_logits(out: torch.Tensor) -> torch.Tensor:
    """The 3-way call's logits, (N, 3, z, y, x): background, fiber, binder."""
    return torch.cat([out[:, VOID], out[:, FIBER], out[:, BINDER]], dim=1)


def class_target(batch: dict) -> torch.Tensor:
    """The 3-way call's target, (N, z, y, x): 0 background, 1 fiber, 2 binder (fiber wins where both are set)."""
    fiber, binder = batch["fiber"][:, 0] > 0.5, batch["binder"][:, 0] > 0.5
    return torch.where(fiber, 1, torch.where(binder, 2, 0)).long()


def load(path, device: str) -> nn.Module:
    """A saved network (any layout or arch) on ``device``; ``model.layout`` says which (see ``predict``)."""
    state = torch.load(path, map_location=device)
    weights = state["model"]
    arch = state.get("arch") or (
        "res_attn2" if "level3_attn.norm_z.weight" in weights
        else "res_attn" if "bottleneck_attn.blocks.0.norm1.weight" in weights
        else "res" if "head.geo.0.weight" in weights
        else "plain"
    )
    if arch in ("res", "res_attn", "res_attn2"):
        channels = 11 + weights["head.sem.3.weight"].shape[0]
        base = state.get("base") or weights["down.0.conv1.weight"].shape[0]
    else:
        channels = weights["head.weight"].shape[0]
        base = state.get("base", 16)
    film = [k for k in weights if k.startswith("film.")]
    model = UNet3D(base=base, channels=channels, group_sizes=state.get("group_sizes"),
                   condition=bool(film), code_size=weights["film.0.weight"].shape[1] if film else SIZE_CODE,
                   arch=arch).to(device)
    model.load_state_dict(weights)
    layout = state.get("layout")
    if layout != "classes":  # the older layouts, told apart by their outputs where the checkpoint doesn't say
        layout = {14: "bondpoints"}.get(channels) or layout or {13: "types", 12: "fibers"}[channels]
    model.layout = layout
    return model


_TTA_FLIPS = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))  # (x=0, y=1, z=2) flip combinations


def _unflip_maps(m: torch.Tensor, axes: tuple[int, ...]) -> torch.Tensor:
    """Undo spatial flips on a predicted (CHANNELS, z, y, x) map tensor, fixing offset & direction signs."""
    if not axes:
        return m
    dims = [{0: -1, 1: -2, 2: -3}[a] for a in axes]
    out = torch.flip(m, dims).clone()
    for a in axes:
        out[OFFSET.start + a] = -out[OFFSET.start + a]
        for c, (p, q) in zip(range(3, 6), ((0, 1), (0, 2), (1, 2))):
            if a in (p, q):
                out[DIRECTION.start + c] = -out[DIRECTION.start + c]
    return out


@torch.no_grad()
def predict(model: nn.Module, volume: np.ndarray, device: str, grey: tuple[float, float] | None = None,
            diameters=None, bonds: bool | None = None, bond_ratio: float | None = None,
            tta: int = 1, **hints) -> np.ndarray:
    """The network's maps for a whole scan (sides divisible by 16), float32 (CHANNELS, z, y, x): heatmap, fiber
    and binder as probabilities (binder 0 for networks without it), offsets in voxels, the direction tensor as
    predicted, the radius in voxels. ``diameters``, ``bonds``, ``bond_ratio`` and ``hints`` (``ratios``,
    ``hollow``, ``broken``, ``dust``, ``voids``) are the optional hints of ``size_code``; a network trained
    before a hint existed does not read it. ``tta`` (1, 4 or 8) averages predictions across 3D flip symmetries."""
    model.eval()
    x0 = torch.from_numpy(normalize(volume, grey))[None, None].to(device)
    code_t = None
    if getattr(model, "condition", False):
        code = size_code(diameters, bonds, bond_ratio, **hints)[: model.film[0].in_features]
        code_t = torch.from_numpy(code)[None].to(device)
    layout = getattr(model, "layout", "classes")
    flips = _TTA_FLIPS[: max(1, min(int(tta), len(_TTA_FLIPS)))]
    acc = None
    for axes in flips:
        dims = [{0: -1, 1: -2, 2: -3}[a] for a in axes]
        x = torch.flip(x0, dims) if dims else x0
        out = (model(x, code_t) if code_t is not None else model(x))[0]
        maps = torch.zeros((CHANNELS, *out.shape[1:]), device=out.device)
        maps[HEAT] = torch.sigmoid(out[HEAT])
        maps[OFFSET], maps[DIRECTION] = out[OFFSET], out[DIRECTION]
        if layout == "classes":
            p = torch.softmax(class_logits(out[None])[0], dim=0)
            maps[FIBER], maps[BINDER] = p[1:2], p[2:3]
            maps[RADIUS] = torch.exp(out[RADIUS])
        elif layout in ("fibers", "bonds", "bondpoints"):
            maps[FIBER] = torch.sigmoid(out[FIBER])
            maps[RADIUS] = torch.exp(out[RADIUS])
            if layout in ("bonds", "bondpoints"):
                maps[BINDER] = torch.sigmoid(out[BINDER])  # a bondpoints network's bond-point channel is not read
        else:  # a first-layout network: fiber = not void, radius from its fine / coarse call
            p = torch.softmax(out[_OLD_TYPE], dim=0)
            maps[FIBER] = 1.0 - p[0:1]
            maps[RADIUS] = torch.where(p[2:3] > p[1:2], _OLD_RADIUS[1], _OLD_RADIUS[0])
        maps = _unflip_maps(maps, axes)
        acc = maps if acc is None else (acc + maps)
    return (acc / len(flips)).cpu().numpy()


def widen(small: nn.Module, base: int) -> nn.Module:
    """A wider copy of ``small`` (Net2Net style) that starts out computing the same maps.

    Every layer's trained channels are copied into the first channels of the wider layer; the new channels get
    fresh weights for their own outputs but zero weight wherever they feed an old channel, so on the first step
    they change nothing downstream. Each level keeps its norm groups' size, so the old channels stay in groups of
    their own; ``base`` must keep every level a whole number of groups (a ValueError names widths that do). A
    hint-conditioned network stays conditioned: its hint network is copied and every old channel keeps its scale
    and shift, while the new channels start with none. It keeps ``small``'s outputs and hint inputs: grow those
    first (train.py --init does) to widen a network from before the newer outputs or hints.
    """
    arch = getattr(small, "arch", "plain")
    levels = len(small.down)
    if arch == "res":
        old_w = [small.down[0].conv1.out_channels * 2**k for k in range(levels)]
        sizes = [w // small.down[k].norm1.num_groups for k, w in enumerate(old_w)]
    else:
        old_w = [small.down[0][0].out_channels * 2**k for k in range(levels)]
        sizes = [w // small.down[k][1].num_groups for k, w in enumerate(old_w)]
    new_w = [base * 2**k for k in range(levels)]
    if base <= old_w[0] or any(n % size for n, size in zip(new_w, sizes)):
        step = math.lcm(*(size // math.gcd(size, 2**k) for k, size in enumerate(sizes)))
        fits = [(old_w[0] // step + 1 + i) * step for i in range(3)]
        raise ValueError(f"can't widen base {old_w[0]} to {base}: its norm groups ({', '.join(map(str, sizes))} "
                         f"channels, level by level) need a wider base that is a multiple of {step}, e.g. "
                         f"{', '.join(map(str, fits))}")
    condition = getattr(small, "condition", False)
    wide = UNet3D(base=base, channels=small.head.out_channels, group_sizes=sizes, condition=condition,
                  code_size=small.film[0].in_features if condition else HINT_CODE, arch=arch)
    small_state, wide_state = small.state_dict(), wide.state_dict()
    for name, target in wide_state.items():
        source = small_state[name]
        if target.shape == source.shape:
            wide_state[name] = source.clone()
            continue
        target = target.clone()
        if name.startswith("film."):
            # the hint network's last layer: per block, a scale row for each channel, then a shift row for each;
            # the old channels keep theirs, the new ones start at zero (left as they are)
            target.zero_()
            old_at = new_at = 0
            for o, n in zip(small.film_widths, wide.film_widths):
                target[new_at:new_at + o] = source[old_at:old_at + o]
                target[new_at + n:new_at + n + o] = source[old_at + o:old_at + 2 * o]
                old_at, new_at = old_at + 2 * o, new_at + 2 * n
        elif target.ndim > 1:
            target[:, source.shape[1]:] = 0.0  # new inputs feed nothing yet
            if name.startswith("merge.") and (name.endswith(".0.weight") or name.endswith(".conv1.weight") or name.endswith(".skip.weight")):
                # the first conv / skip of a merge block reads [upsampled, skip]: both halves move
                k = int(name.split(".")[1])
                o, n = old_w[k], new_w[k]
                target[:, :n * 2] = 0.0
                target[: source.shape[0], :o] = source[:, :o]
                target[: source.shape[0], n:n + o] = source[:, o:]
            elif arch == "plain" and name.startswith("up.") and name.endswith(".weight"):
                # transposed conv: (in, out, ...)
                target[source.shape[0]:] = 0.0
                target[: source.shape[0], : source.shape[1]] = source
            else:
                target[: source.shape[0], : source.shape[1]] = source
        else:
            target[: source.shape[0]] = source
        wide_state[name] = target
    wide.load_state_dict(wide_state)
    return wide
