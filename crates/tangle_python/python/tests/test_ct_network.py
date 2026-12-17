"""``tangle.ct.find_fibers``: the CT map network tutorial's pipeline in one call that returns a Tangle fit.

The tests that run the network need PyTorch. No trained network is published yet, so they use a tiny untrained
one (the pipeline runs end to end and finds nothing); with ``TANGLE_CT_NETWORK`` set to a trained network's .pt
file, one more test checks that ``find_fibers`` finds the same fibers as the tutorial's ``find_fibers.py``.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import tangle.ct as ct
from tangle.ct._find import _command_line

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "ct_unet"


def test_package_copy_is_up_to_date():
    spec = importlib.util.spec_from_file_location("sync_package", EXAMPLES / "sync_package.py")
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    assert sync.stale() == [], "tangle/ct/_network is out of date: run examples/ct_unet/sync_package.py"


def test_settings_become_the_tutorial_options():
    settings = ct.NetworkSettings(network="net.pt", voxel_size=1.3e-6, diameters=[12e-6, 30e-6], bonded=True,
                                  crop={"x": (100, 612), "z": (200, 456)}, levels=(-1000, 85), min_length=50e-6,
                                  stacks=False, binder=True, device="cpu")
    argv = _command_line("scan.tif", settings, "out")
    assert argv[:3] == ["scan.tif", "--weights", "net.pt"]
    pairs = dict(zip(argv[3::1], argv[4::1]))
    assert pairs["--voxel-size"] == "1.3um"
    assert pairs["--diameters"] == "12um,30um"
    assert pairs["--bonded"] == "yes"
    assert pairs["--crop"] == "x=100:612,z=200:456"
    assert pairs["--min-length"] == "50um"
    assert pairs["--stacks"] == "no"
    assert pairs["--out"] == "out"
    assert "--levels=-1000,85" in argv and "--binder" in argv
    assert _command_line("scan.tif", ct.NetworkSettings(network="net.pt"), None)[3:] == [
        "--bonded", "unknown", "--stacks", "auto", "--device", "auto"]


def _scan(folder: Path) -> Path:
    """A 64-voxel cube: three bright straight fibers, 6 voxels across, on a noisy dark background."""
    z, y, x = np.mgrid[:64, :64, :64]
    volume = 10.0 + np.random.default_rng(0).normal(0.0, 1.0, (64, 64, 64))
    for y0, z0 in ((20, 20), (40, 30), (30, 45)):
        volume[(y - y0) ** 2 + (z - z0) ** 2 < 9] = 100.0
    path = folder / "scan.npy"
    np.save(path, volume.astype(np.float32))
    return path


def test_bonds_csv_gives_where_each_bond_holds_its_fibers(tmp_path):
    from tangle.ct._network.fiber_outputs import Fibers, write_tables

    lines = [np.array([[0.0, 0, 5], [10, 0, 5], [20, 0, 5]]), np.array([[12.0, -5, 7], [12, 5, 7]])]
    fibers = Fibers(lines=lines, radii=np.array([1.0, 1.0]), types=np.array([0, 0]), support=np.ones(2),
                    bonds=[{"fibers": (0, 1), "center": (12.0, 0.5, 6.0), "strength": 0.9}], voxel_um=2.0,
                    shape=(10, 10, 30), type_names=["4 um"])
    write_tables(fibers, tmp_path)
    import csv
    with (tmp_path / "bonds.csv").open(newline="") as handle:
        (row,) = csv.DictReader(handle)
    a = [float(row[f"a_{k}_um"]) for k in "xyzs"]
    b = [float(row[f"b_{k}_um"]) for k in "xyzs"]
    assert a == pytest.approx([24.0, 0.0, 10.0, 24.0])  # micrometers: 2 um voxels
    assert b == pytest.approx([24.0, 1.0, 14.0, 11.0])


@pytest.fixture(scope="module")
def tiny_network(tmp_path_factory) -> Path:
    torch = pytest.importorskip("torch")
    from tangle.ct._network import maps

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("network") / "tiny.pt"
    torch.save({"model": maps.UNet3D(base=8, condition=True).state_dict(), "base": 8, "layout": "classes"}, path)
    return path


def test_find_fibers_returns_a_tangle_fit(tiny_network, tmp_path):
    settings = ct.NetworkSettings(network=tiny_network, voxel_size=2e-6, diameters=[12e-6], bonded=False,
                                  device="cpu")
    fit = ct.find_fibers(_scan(tmp_path), settings, out=tmp_path / "found")
    assert isinstance(fit, ct.FitResult)
    assert fit.folder == tmp_path / "found"
    assert fit.voxel_size == pytest.approx(2e-6)
    assert fit.shape == (64, 64, 64)
    for name in ("summary.txt", "run.json", "fit.json", "fibers.csv", "overlay.png", "overlay.tif", "labels.tif"):
        assert (fit.folder / name).exists(), name
    rows = (fit.folder / "fibers.csv").read_text().splitlines()
    assert len(fit.centerlines) == len(rows) - 1
    assert fit.bonds == []


@pytest.mark.skipif(not os.environ.get("TANGLE_CT_NETWORK"), reason="set TANGLE_CT_NETWORK to a trained network")
def test_find_fibers_matches_the_tutorial_script(tmp_path):
    pytest.importorskip("torch")
    network = os.environ["TANGLE_CT_NETWORK"]
    scan = _scan(tmp_path)
    fit = ct.find_fibers(scan, ct.NetworkSettings(network=network, voxel_size=2e-6, device="cpu"), out=tmp_path / "api")
    subprocess.run([sys.executable, str(EXAMPLES / "find_fibers.py"), str(scan), "--weights", network,
                    "--voxel-size", "2um", "--device", "cpu", "--out", str(tmp_path / "script")],
                   check=True, cwd=EXAMPLES, capture_output=True)
    ours, theirs = (json.loads((tmp_path / name / "fit.json").read_text())["fibers"] for name in ("api", "script"))
    assert len(fit.centerlines) == len(ours) >= 3  # the three fibers of the test scan, at least
    assert [f["centerline"] for f in ours] == [f["centerline"] for f in theirs]
    assert [f["diameter"] for f in ours] == [f["diameter"] for f in theirs]


def _binder_between(a, b, x_range, half=1):
    """Binder voxel centers (x, y, z) filling the gap between fibers along x at y = a and y = b (z 10), for x in
    ``x_range``, ``half`` voxels either side in z."""
    return np.array([(x + 0.5, y + 0.5, z + 0.5) for x in x_range for y in range(a, b)
                     for z in range(10 - half, 10 + half + 1)], float)


def test_bonds_come_from_binder_filling_the_gap_between_fibers():
    pytest.importorskip("torch")  # bonds.py reads the map layout from maps.py
    from tangle.ct._network.bonds import bonds_from_binder

    # three parallel fibers of radius 2 along x, surfaces 2 voxels apart: y = 10, 16, 22, all at z = 10.5
    lines = [np.array([[0.0, y + 0.5, 10.5], [40.0, y + 0.5, 10.5]]) for y in (10, 16, 22)]
    radii = [2.0, 2.0, 2.0]
    # a neck of binder between fibers 0 and 1 around x = 10: one bond, near there
    bonds = bonds_from_binder(_binder_between(13, 14, range(8, 13)), lines, radii)
    assert [b["fibers"] for b in bonds] == [(0, 1)]
    assert bonds[0]["center"][0] == pytest.approx(10.5, abs=0.6)
    # one web around x = 30 filling both gaps and wrapping over the middle fiber: each fiber is bonded to its
    # direct neighbours, not the outer two to each other (their binder meets only through the middle fiber's)
    over = np.array([(x + 0.5, y + 0.5, z + 0.5) for x in range(28, 33) for y in range(13, 20) for z in (12, 13)])
    web = np.concatenate([_binder_between(13, 14, range(28, 33)), _binder_between(19, 20, range(28, 33)), over])
    assert sorted(b["fibers"] for b in bonds_from_binder(web, lines, radii)) == [(0, 1), (1, 2)]
    # a coating along one side of fiber 0, away from the others: no bond
    coating = np.array([(x + 0.5, 7.5, z + 0.5) for x in range(5, 35) for z in range(9, 12)], float)
    assert bonds_from_binder(coating, lines, radii) == []
    # coatings on fibers 0 and 1 merging where the two touch: bonded (binder runs from one surface to the other)
    touching = [np.array([[0.0, 10.5, 10.5], [40.0, 10.5, 10.5]]), np.array([[20.5, 0.0, 15.0], [20.5, 30.0, 15.0]])]
    shell = np.array([(x + 0.5, y + 0.5, z + 0.5) for x in range(14, 27) for y in range(4, 17) for z in range(6, 20)
                      if any(r < np.linalg.norm(np.cross(np.array([x + 0.5, y + 0.5, z + 0.5]) - l[0], l[1] - l[0]))
                             / np.linalg.norm(l[1] - l[0]) <= r + 1.0 for l, r in zip(touching, (2.0, 2.0)))])
    assert [b["fibers"] for b in bonds_from_binder(shell, touching, [2.0, 2.0])] == [(0, 1)]
    # loose binder far from every fiber: no bond
    assert bonds_from_binder(np.array([[20.5, 40.5, 30.5]]), lines, radii) == []


def test_three_way_call_starts_from_a_bond_point_network():
    torch = pytest.importorskip("torch")
    from tangle.ct._network import maps

    torch.manual_seed(0)
    old = maps.UNet3D(base=8)
    out = torch.randn(1, maps.HEAD_CHANNELS, 2, 2, 2) * 3
    # a background logit of 0 next to the old fiber and binder logits: the softmax keeps the old calls' order
    out[:, maps.VOID] = 0.0
    p = torch.softmax(maps.class_logits(out), dim=1)
    assert torch.allclose(p.sum(1), torch.ones(1, 2, 2, 2))
    fiber, binder = torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 1, 2, 2, 2)
    fiber[..., 0, 0, 0] = 1.0
    binder[..., 0, 0, :] = 1.0  # one voxel marked both: fiber wins
    target = maps.class_target({"fiber": fiber, "binder": binder})
    assert target[0, 0, 0, 0] == 1 and target[0, 0, 0, 1] == 2 and target[0, 1, 1, 1] == 0
    assert old.head.out_channels == maps.HEAD_CHANNELS


def test_res_unet_forward_aux_widen_and_legacy_load(tmp_path):
    torch = pytest.importorskip("torch")
    from tangle.ct._network import maps

    torch.manual_seed(0)
    x = torch.randn(1, 1, 16, 16, 16)
    code = torch.zeros(1, maps.HINT_CODE)

    # New res architecture: forward, deep supervision aux, widen preserves output, save/load round-trip
    res = maps.UNet3D(base=8, condition=True, arch="res").eval()
    with torch.no_grad():
        out, aux = res.forward_with_aux(x, code)
    assert out.shape == (1, maps.HEAD_CHANNELS, 16, 16, 16)
    assert [a.shape for _, a in aux] == [(1, 4, 4, 4, 4), (1, 4, 8, 8, 8)]
    wide = maps.widen(res, 16).eval()
    with torch.no_grad():
        assert torch.allclose(wide(x, code), out, atol=1e-4)
    p_res = tmp_path / "res.pt"
    torch.save({"model": res.state_dict(), "base": 8, "arch": "res", "layout": "classes"}, p_res)
    reloaded = maps.load(p_res, "cpu").eval()
    assert reloaded.arch == "res"
    with torch.no_grad():
        assert torch.allclose(reloaded(x, code), out, atol=1e-5)

    # Legacy plain architecture checkpoint (without "arch" key) still loads cleanly
    plain = maps.UNet3D(base=8, condition=True, arch="plain").eval()
    p_plain = tmp_path / "plain.pt"
    torch.save({"model": plain.state_dict(), "base": 8, "layout": "classes"}, p_plain)
    reloaded_plain = maps.load(p_plain, "cpu").eval()
    assert reloaded_plain.arch == "plain"
    with torch.no_grad():
        assert torch.allclose(reloaded_plain(x, code), plain(x, code), atol=1e-5)


def test_full_3d_octahedral_augment_equivariance():
    pytest.importorskip("torch")
    from tangle.ct._network import maps

    # Single fiber voxel at (x=1, y=2, z=3) with known offset and tangent t
    t = np.array([0.2, -0.5, 0.84261498], dtype=np.float32)
    t /= np.linalg.norm(t)
    off = np.array([0.7, -1.2, 0.4], dtype=np.float32)
    sample = {
        "image": np.zeros((1, 6, 6, 6), np.float32),
        "offset": np.zeros((3, 6, 6, 6), np.float32),
        "direction": np.zeros((6, 6, 6, 6), np.float32),
    }
    sample["image"][0, 3, 2, 1] = 1.0
    sample["offset"][:, 3, 2, 1] = off
    sample["direction"][:, 3, 2, 1] = [t[0]**2, t[1]**2, t[2]**2, t[0]*t[1], t[0]*t[2], t[1]*t[2]]
    for perm in maps._PERMS_3D:
        permuted = maps.permute_axes(sample, perm)
        zz, yy, xx = np.nonzero(permuted["image"][0] > 0.5)
        z, y, x = int(zz[0]), int(yy[0]), int(xx[0])
        old_xyz = (1, 2, 3)
        assert (x, y, z) == tuple(old_xyz[p] for p in perm)
        assert np.allclose(permuted["offset"][:, z, y, x], off[list(perm)])
        tp = t[list(perm)]
        expected_dir = np.array([tp[0]**2, tp[1]**2, tp[2]**2, tp[0]*tp[1], tp[0]*tp[2], tp[1]*tp[2]])
        assert np.allclose(permuted["direction"][:, z, y, x], expected_dir, atol=1e-6)


def test_nearest_points_preserves_own_fiber_at_contacts_and_thick_rims():
    sys.path.insert(0, str(EXAMPLES))
    import make_data

    # Fiber 1 along x at (y=20, z=20) with radius 14 (d=28); Fiber 2 along x at (y=36, z=20) with radius 2.
    # A voxel of fiber 1 at y=33.5 is distance 13.5 from fiber 1 (> old REACH=12) and only 2.5 from fiber 2!
    x = np.arange(0.5, 40.0, 0.5, dtype=np.float32)
    pos1 = np.stack([x, np.full_like(x, 20.0), np.full_like(x, 20.0)], axis=1)
    pos2 = np.stack([x, np.full_like(x, 36.0), np.full_like(x, 20.0)], axis=1)
    pos = np.vstack([pos1, pos2])
    fid = np.concatenate([np.full(len(pos1), 1, np.int32), np.full(len(pos2), 2, np.int32)])
    labels = np.zeros((40, 40, 40), np.int32)
    labels[20, 33, 10] = 1  # outer rim of thick fiber 1, right next to fiber 2
    labels[20, 36, 10] = 2
    near = make_data.nearest_points(labels.shape, pos, labels, fid)
    assert make_data.REACH >= 18.0
    assert near[20, 33, 10] >= 0 and fid[near[20, 33, 10]] == 1
    assert near[20, 36, 10] >= 0 and fid[near[20, 36, 10]] == 2


def test_scanner_filters_paganin_and_tv():
    from tangle.ct._scanner import Scanner, acquire

    vol = np.zeros((16, 24, 24), np.float32)
    vol[:, 9:15, 9:15] = 0.02
    for filt in ("shepp-logan", "ram-lak", "cosine", "hamming", "hann"):
        sc = Scanner(photons=2000.0, angles=24, filter=filt, propagation=2.0, delta_beta=5.0,
                     paganin_alpha=0.5 if filt == "hann" else 0.0,
                     tv_weight=0.15 if filt == "cosine" else 0.0)
        rec = acquire(vol, sc, np.random.default_rng(0))
        assert rec.shape == vol.shape and np.isfinite(rec).all()
        assert rec[:, 11:13, 11:13].mean() > rec[:, 1:4, 1:4].mean()
    # Cone-beam FDK (360 deg full scan)
    cone_sc = Scanner(photons=3000.0, angles=48, cone_angle=12.0, filter="hann", propagation=1.5, delta_beta=4.0)
    rec_cone = acquire(vol, cone_sc, np.random.default_rng(1))
    assert rec_cone.shape == vol.shape and np.isfinite(rec_cone).all()
    assert rec_cone[4:12, 11:13, 11:13].mean() > rec_cone[4:12, 1:4, 1:4].mean() + 0.005


def test_heat_weighted_vote_cells():
    pytest.importorskip("torch")
    from tangle.ct._network import maps, trace_maps

    m = np.zeros((maps.CHANNELS, 8, 8, 8), np.float32)
    m[maps.FIBER, 4, 4, 4] = 0.9
    m[maps.HEAT, 4, 4, 4] = 1.0  # weight 1.0 -> votes to (4.5, 4.5, 4.5)
    m[maps.RADIUS, 4, 4, 4] = 5.0
    m[maps.FIBER, 4, 4, 5] = 0.9
    m[maps.HEAT, 4, 4, 5] = 0.0  # weight 0.25 -> votes to (4.9, 4.5, 4.5)
    m[maps.OFFSET.start, 4, 4, 5] = -0.6
    m[maps.RADIUS, 4, 4, 5] = 1.0
    key, count, pos, _, rad = trace_maps.vote_cells(m)
    assert len(key) == 1
    assert count[0] == pytest.approx(0.9 * 1.25)
    # Heat-weighted mean radius = (5.0 * 1.0 + 1.0 * 0.25) / 1.25 = 4.2 (not unweighted 3.0)
    assert (rad[0] / count[0]) == pytest.approx(4.2)


def test_loss_terms_with_deep_supervision_and_high_vf_settings():
    torch = pytest.importorskip("torch")
    from tangle.ct._network import maps

    sys.path.insert(0, str(EXAMPLES))
    import mixed

    s = mixed.high_vf_settings(500_001)
    assert s["family"] == "highvf" and 0.30 <= s["total"] <= 0.55
    assert s["scanner"]["filter"] in ("shepp-logan", "ram-lak", "cosine", "hamming", "hann")

    net = maps.UNet3D(base=8, arch="res")
    x = torch.randn(1, 1, 16, 16, 16)
    out, aux = net.forward_with_aux(x)
    batch = {
        "heat": torch.rand(1, 1, 16, 16, 16),
        "offset": torch.randn(1, 3, 16, 16, 16),
        "direction": torch.zeros(1, 6, 16, 16, 16),
        "own": (torch.rand(1, 1, 16, 16, 16) > 0.7).float(),
        "fiber": (torch.rand(1, 1, 16, 16, 16) > 0.7).float(),
        "binder": (torch.rand(1, 1, 16, 16, 16) > 0.95).float(),
        "radius": torch.full((1, 1, 16, 16, 16), float(np.log(4.0))),
    }
    batch["direction"][:, 0] = 1.0  # unit tangent along x
    terms = maps.loss_terms(out, batch, aux_outs=aux)
    assert set(terms) == {"heat", "offset", "direction", "radius", "classes", "aux"}
    total = sum(terms.values())
    total.backward()
    assert all(torch.isfinite(v) for v in terms.values())
