"""LiDAR depth supervision for part 4.

    from depth_supervision import make_depth_extra_loss
    depth_loss = make_depth_extra_loss(a.data, depth_weight=0.05)
    Trainer(scene, cfg, a.out, extra_loss=depth_loss).train()

Per training frame: take the LiDAR scan(s) closest in time, project them into the camera, drop points that are hidden
from the camera (LiDAR and camera sit in different places, so the LiDAR sees "behind" foreground objects), and compare
with the rendered expected depth (gsplat accumulated depth / alpha).

Changes vs. the first version:
  * loss on LOG depth (relative error): far points no longer dominate, near geometry (what the second drive sees) counts
  * occlusion filter: a LiDAR depth is dropped when a clearly closer LiDAR depth lies in its pixel neighbourhood
  * optional neighbouring scans (--depth-scans) for denser depth
  * per-frame targets cached on the GPU (reprojected every step only when pose optimisation changes the camera)
  * weight decays linearly to `final_frac` x depth_weight: strong early (sets the geometry), weak late (lets colour refine)
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import minimum_filter


def load_scans(data_root):
    with np.load(Path(data_root) / "lidar/scans.npz") as s:
        return {k: s[k] for k in ("points", "scan_id", "world_T_lidar", "scan_time")}


def scans_to_world(scans, ks, min_range=2.0, max_range=80.0):
    out = []
    for k in ks:
        local = scans["points"][scans["scan_id"] == k].astype(np.float64)
        r = np.linalg.norm(local, axis=1)
        local = local[np.isfinite(local).all(1) & (r > min_range) & (r < max_range)]   # drop the robot itself + noisy far returns
        T = scans["world_T_lidar"][k]
        out.append(local @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(out)


def sparse_depth(world, w2c, K, width, height, occl_win=9, occl_tol=0.5, max_depth=80.0):
    """Project world points -> sparse depth map. Returns rows, cols, depth (numpy) of the pixels that keep a value."""
    cam = world @ w2c[:3, :3].T + w2c[:3, 3]
    cam = cam[np.isfinite(cam).all(1) & (cam[:, 2] > 0.3) & (cam[:, 2] < max_depth)]
    uvw = cam @ K.T
    u = np.floor(uvw[:, 0] / uvw[:, 2]).astype(np.int64)
    v = np.floor(uvw[:, 1] / uvw[:, 2]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    depth = np.full((height, width), np.inf, np.float32)
    np.minimum.at(depth, (v[inside], u[inside]), cam[inside, 2].astype(np.float32))
    valid = np.isfinite(depth)
    if occl_win > 1:   # hidden points: something clearly closer lands right next to them
        local_min = minimum_filter(depth, size=occl_win, mode="nearest")
        valid &= depth <= local_min * (1 + occl_tol) + 0.3
    rows, cols = np.nonzero(valid)
    return rows, cols, depth[rows, cols]


def make_depth_extra_loss(data_root, depth_weight=0.05, final_frac=0.1, n_scans=1, mode="log",
                          occl_win=9, occl_tol=0.5, max_depth=80.0, min_alpha=0.05, split="train_front"):
    """depth_weight: weight at step 0; it decays linearly to final_frac * depth_weight at the last step.
    n_scans: number of LiDAR scans nearest in time to each frame (1 = only the closest).
    mode: "log" (relative error, default), "inv" (inverse depth), or "l1" (metres, like the first version)."""
    data_root = Path(data_root)
    cameras = json.load(open(data_root / "cameras.json"))
    scans = load_scans(data_root)
    frames_by_name = {Path(cameras["frames"][i]["file"]).stem: cameras["frames"][i] for i in cameras["splits"][split]}
    world_cache, target_cache = {}, {}

    def depth_extra_loss(ctx):
        batch, rendered = ctx["batch"], ctx["render"]
        name = Path(batch["name"]).stem
        if name not in frames_by_name:
            raise KeyError(f"training frame {name!r} not found in {split}")
        dev = rendered["depth"].device

        if name not in world_cache:
            dt = np.abs(scans["scan_time"] - frames_by_name[name]["time"])
            world_cache[name] = scans_to_world(scans, np.argsort(dt)[:n_scans])

        # the camera pose only changes during training when pose optimisation is on: cache unless it differs
        w2c_t = batch["w2c"].detach()
        hit = target_cache.get(name)
        if hit is None or not torch.allclose(hit[0], w2c_t, atol=1e-6):
            rows, cols, d = sparse_depth(world_cache[name], w2c_t.cpu().double().numpy(),
                                         batch["K"].detach().cpu().double().numpy(), int(batch["w"]), int(batch["h"]),
                                         occl_win, occl_tol, max_depth)
            hit = (w2c_t.clone(), torch.as_tensor(rows, device=dev), torch.as_tensor(cols, device=dev),
                   torch.as_tensor(d, device=dev, dtype=torch.float32))
            target_cache[name] = hit
        _, rows, cols, measured = hit
        if len(rows) == 0:
            return None, {}

        alpha = rendered["alpha"][rows, cols]
        usable = alpha > min_alpha
        if batch["mask"] is not None:
            usable = usable & (batch["mask"][rows, cols] > 0)
        if not usable.any():
            return None, {}

        pred = (rendered["depth"][rows, cols] / alpha.clamp_min(1e-6))[usable].clamp_min(1e-3)
        meas = measured[usable]
        if mode == "log":
            err = (torch.log(pred) - torch.log(meas)).abs().mean()
        elif mode == "inv":
            err = (1.0 / pred - 1.0 / meas).abs().mean()
        else:
            err = torch.nn.functional.smooth_l1_loss(pred, meas, beta=0.1)

        t = ctx["step"] / max(ctx["steps"] - 1, 1)
        w = depth_weight * (1.0 - (1.0 - final_frac) * t)
        return w * err, {"depth": err.item(), "depth_px": int(usable.sum())}

    return depth_extra_loss


if __name__ == "__main__":   # quick check: overlay one frame's filtered LiDAR depth on its image
    import sys
    import matplotlib.pyplot as plt
    from PIL import Image
    data_root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/part4_robot")
    cameras = json.load(open(data_root / "cameras.json"))
    scans = load_scans(data_root)
    frame = cameras["frames"][cameras["splits"]["train_front"][0]]
    k = int(np.argmin(np.abs(scans["scan_time"] - frame["time"])))
    c2w = np.asarray(frame["c2w"], float)
    rows, cols, d = sparse_depth(scans_to_world(scans, [k]), np.linalg.inv(c2w), np.asarray(frame["K"], float),
                                 frame["w"], frame["h"])
    print(f"{frame['file']}: scan {k} (dt = {abs(scans['scan_time'][k] - frame['time']):.3f} s), "
          f"{len(d):,} depth pixels, {d.min():.1f} .. {d.max():.1f} m")
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(Image.open(data_root / frame["file"]).convert("RGB"))
    sc = ax.scatter(cols, rows, c=d, s=1, cmap="turbo", vmin=0, vmax=np.percentile(d, 98))
    fig.colorbar(sc, ax=ax, label="depth (m)")
    fig.savefig("part4/depth_overlay.png", dpi=150, bbox_inches="tight")
    print("saved part4/depth_overlay.png")