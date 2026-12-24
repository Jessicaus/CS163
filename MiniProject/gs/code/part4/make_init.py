"""Part 4: build a LiDAR-based initialisation  ->  part4/my_init.npz

    python part4/make_init.py --debug
    python part4/train.py --init file --init-file part4/my_init.npz --out runs/p4_lidar

Steps:
  1. load_drive1_lidar   drive-1 scans only (time window of train_front), drop the robot's own returns (< 2 m) and noisy far
                         returns (> 80 m), transform every return into the world frame
  2. voxel_downsample    one point per 8 cm voxel (the voxel centroid)
  3. visible_and_colour  keep only points a training camera actually sees (in the image, not occluded, not masked, within
                         60 m) and colour each from the closest training view that sees it
  4. cap + save          at most --max-points points, written as xyz float32 / rgb uint8
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gsmini import paths as _paths, Scene

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = "train_front"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=_paths.data_dir("part4_robot"))
    ap.add_argument("--out", default=os.path.join(HERE, "my_init.npz"))
    ap.add_argument("--voxel", type=float, default=0.08, help="voxel size in metres (bigger = fewer points)")
    ap.add_argument("--min-range", type=float, default=2.0, help="drop returns closer than this to the LiDAR (the robot itself)")
    ap.add_argument("--max-range", type=float, default=80.0, help="drop returns farther than this from the LiDAR (noisy)")
    ap.add_argument("--max-depth", type=float, default=60.0, help="a point must be seen by a training camera within this distance")
    ap.add_argument("--zbuf-down", type=int, default=2, help="occlusion test resolution: image size / this")
    ap.add_argument("--occ-tol", type=float, default=0.10, help="occluded if more than (1 + tol) * zbuf + 0.5 m away")
    ap.add_argument("--max-points", type=int, default=600_000, help="cap on the number of points (random subsample above it)")
    ap.add_argument("--debug", action="store_true", help="save part4/init_debug.jpg: LiDAR projected onto one training image")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


# ---------------------------------------------------------------------------------------------------- 1. LiDAR
def load_drive1_lidar(data, min_range, max_range):
    """All drive-1 LiDAR returns in the world frame, as xyz [N, 3]."""
    S = np.load(os.path.join(data, "lidar", "scans.npz"))
    pts = S["points"].astype(np.float32)
    sid = S["scan_id"].astype(np.int64)
    T = S["world_T_lidar"].astype(np.float64)
    st = S["scan_time"]
    print(f"{len(T)} scans, {len(pts):,} returns, scan_time {st.min():.2f} .. {st.max():.2f}")

    # drive 1 = the time span of the training frames (no test-drive data in the initialisation)
    cams = json.load(open(os.path.join(data, "cameras.json")))
    ftimes = np.array([cams["frames"][i]["time"] for i in cams["splits"][TRAIN]], float)
    lo, hi = ftimes.min() - 0.5, ftimes.max() + 0.5
    ok_scan = (st >= lo) & (st <= hi)
    print(f"  {ok_scan.sum()} / {len(T)} scans fall inside the drive-1 training time window [{lo:.1f}, {hi:.1f}]")
    if not ok_scan.any():
        raise SystemExit("no LiDAR scan inside the training time window - check the time units in cameras.json vs scans.npz")

    r = np.linalg.norm(pts, axis=1)
    keep = np.isfinite(pts).all(1) & (r > min_range) & (r < max_range) & ok_scan[sid]
    pts, sid = pts[keep], sid[keep]

    xyz = np.empty(pts.shape, np.float64)
    for k in np.unique(sid):                       # scan k: p_world = R p + t
        m = sid == k
        xyz[m] = pts[m] @ T[k, :3, :3].T + T[k, :3, 3]
    print(f"  {len(xyz):,} returns after range filter")
    return xyz


# ---------------------------------------------------------------------------------------------------- 2. voxels
def voxel_downsample(xyz, voxel):
    """One point per voxel: the centroid of the returns inside it."""
    key = np.floor(xyz / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nvox = len(cnt)
    vox = np.stack([np.bincount(inv, xyz[:, d], minlength=nvox) for d in range(3)], 1) / cnt[:, None]
    print(f"  {nvox:,} voxels")
    return vox


# ---------------------------------------------------------------------------------------------------- 3. visibility + colour
def project(P, w2c, K, w, h):
    """World points -> pixel coordinates (u, v), depth z, and a mask of points in front of the camera and inside the image."""
    pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uvw = pc @ K.T
        u, v = uvw[:, 0] / z, uvw[:, 1] / z
    ok = (z > 0.3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, ok


def save_debug_image(img, u, v, z, ok):
    from PIL import Image
    ov = img.copy()
    allv = np.where(ok)[0]
    zz = np.clip(z[allv] / 40.0, 0, 1)
    ov[v[allv].astype(int), u[allv].astype(int)] = np.stack([1 - zz, zz, np.zeros_like(zz)], 1)
    Image.fromarray((np.concatenate([img, ov], 1) * 255).astype(np.uint8)).save(os.path.join(HERE, "init_debug.jpg"))
    print("  saved init_debug.jpg (right: LiDAR, red = near, green = far) - it must line up with the image")


def visible_and_colour(scene, ids, xyz, a):
    """Keep the points that some training camera sees; colour each from the closest such camera."""
    N = len(xyz)
    best = np.full(N, np.inf)                      # distance to the closest camera that sees the point so far
    rgb = np.zeros((N, 3), np.float32)
    dbg = ids[len(ids) // 2]
    for j, i in enumerate(ids):
        b = scene.get(i, "cpu")
        img = b["image"].numpy().astype(np.float32)
        K = b["K"].numpy().astype(np.float64)
        w2c = b["w2c"].numpy().astype(np.float64)
        w, h = int(b["w"]), int(b["h"])
        mask = b["mask"].numpy().astype(bool) if b["mask"] is not None else None

        u, v, z, ok = project(xyz, w2c, K, w, h)

        # z-buffer: depth of the closest point per (downscaled) pixel
        ds = a.zbuf_down
        gw, gh = (w + ds - 1) // ds, (h + ds - 1) // ds
        zbuf = np.full(gw * gh, np.inf)
        io = np.where(ok)[0]
        ui, vi = u[io].astype(int), v[io].astype(int)
        pix = (vi // ds) * gw + ui // ds
        np.minimum.at(zbuf, pix, z[io])

        # visible = not behind something closer, within range, not masked
        vis = (z[io] <= zbuf[pix] * (1 + a.occ_tol) + 0.5) & (z[io] < a.max_depth)
        if mask is not None:
            vis &= mask[vi, ui]
        io, ui, vi = io[vis], ui[vis], vi[vis]

        # colour from this view if it is the closest one so far
        closer = z[io] < best[io]
        io, ui, vi = io[closer], ui[closer], vi[closer]
        best[io] = z[io]
        rgb[io] = img[vi, ui]

        if a.debug and i == dbg:
            save_debug_image(img, u, v, z, ok)
        if (j + 1) % 25 == 0:
            print(f"  coloured from {j + 1}/{len(ids)} views")

    seen = np.isfinite(best)
    print(f"  {seen.sum():,} / {N:,} LiDAR points are seen by a training camera")
    return xyz[seen], rgb[seen]


# ---------------------------------------------------------------------------------------------------- main
def main():
    a = parse_args()
    rng = np.random.default_rng(a.seed)
    scene = Scene(a.data)
    ids = scene.indices(TRAIN)

    xyz = load_drive1_lidar(a.data, a.min_range, a.max_range)
    xyz = voxel_downsample(xyz, a.voxel)
    xyz, rgb = visible_and_colour(scene, ids, xyz, a)

    if len(xyz) > a.max_points:
        sel = rng.choice(len(xyz), a.max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
        print(f"  subsampled to {a.max_points:,} (or raise --voxel)")

    np.savez(a.out, xyz=xyz.astype(np.float32), rgb=(np.clip(rgb.astype(np.float64), 0, 1) * 255 + 0.5).astype(np.uint8))
    print(f"wrote {a.out}: {len(xyz):,} points")


if __name__ == "__main__":
    main()