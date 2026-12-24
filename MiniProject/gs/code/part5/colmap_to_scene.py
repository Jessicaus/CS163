"""Convert a COLMAP model (TXT format) into a gsmini scene folder:  images/, cameras.json, points.npz

    python part5/colmap_to_scene.py --colmap part5/sparse/main --images part5/images --out data/part5_mine --cam-height 1.0

--cam-height: how high above the floor you held the phone, in metres (sets the metric scale).

What it does:
  1. reads cameras.txt / images.txt / points3D.txt, converts COLMAP world->camera poses to c2w (OpenCV convention,
     the same one cameras.json uses)
  2. removes lens distortion from the images (COLMAP's SIMPLE_RADIAL / RADIAL / OPENCV models) so they are pinhole
  3. finds the floor (RANSAC plane roughly perpendicular to the cameras' "up"), rotates the world so the floor is
     z = 0 with z up and x = the walking direction, origin under the first camera
  4. scales to metres so the median camera height equals --cam-height
  5. writes images/, cameras.json (splits "train" and "val" = every 8th frame) and points.npz (xyz float32, rgb uint8)
     plus debug_projection.jpg: the points projected into one frame (they must line up with the image)
"""
import argparse, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--colmap", required=True, help="folder with cameras.txt, images.txt, points3D.txt")
ap.add_argument("--images", required=True, help="folder with the frames COLMAP used")
ap.add_argument("--out", required=True, help="output scene folder")
ap.add_argument("--cam-height", type=float, default=None, help="phone height above the floor in metres (sets the scale)")
ap.add_argument("--scale", type=float, default=None, help="alternative: metres per COLMAP unit, if you know it")
ap.add_argument("--fps", type=float, default=10.0, help="frame rate you extracted at (only used for the 'time' field)")
ap.add_argument("--val-every", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)


# ------------------------------------------------------------------ read COLMAP text model
def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        cid, model, w, h, p = int(v[0]), v[1], int(v[2]), int(v[3]), [float(x) for x in v[4:]]
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = p[0]; cx, cy = p[1], p[2]
            dist = [0, 0, 0, 0] if model == "SIMPLE_PINHOLE" else [p[3], 0, 0, 0] if model == "SIMPLE_RADIAL" else [p[3], p[4], 0, 0]
        elif model in ("PINHOLE", "OPENCV"):
            fx, fy, cx, cy = p[:4]
            dist = [0, 0, 0, 0] if model == "PINHOLE" else p[4:8]
        else:
            raise SystemExit(f"camera model {model} not supported - rerun COLMAP with --camera_model OPENCV or SIMPLE_RADIAL")
        cams[cid] = dict(w=w, h=h, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), dist=np.array(dist, float), model=model)
    return cams


def read_images(path):
    lines = [l.rstrip("\n") for l in open(path) if not l.startswith("#")]
    out = []
    i = 0
    while i < len(lines):
        v = lines[i].split()
        if len(v) >= 10:
            R = qvec2rotmat([float(x) for x in v[1:5]]); t = np.array([float(x) for x in v[5:8]])
            w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = t
            out.append(dict(name=" ".join(v[9:]), cam=int(v[8]), c2w=np.linalg.inv(w2c)))
            i += 2                       # the next line holds this image's 2D points (may be empty)
        else:
            i += 1
    return sorted(out, key=lambda d: d["name"])


def read_points(path):
    xyz, rgb, err, trk = [], [], [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        xyz.append([float(x) for x in v[1:4]]); rgb.append([int(c) for c in v[4:7]])
        err.append(float(v[7])); trk.append((len(v) - 8) // 2)
    return np.array(xyz), np.array(rgb, np.uint8), np.array(err), np.array(trk)


cams = read_cameras(os.path.join(a.colmap, "cameras.txt"))
imgs = read_images(os.path.join(a.colmap, "images.txt"))
xyz, rgb, err, trk = read_points(os.path.join(a.colmap, "points3D.txt"))
print(f"COLMAP: {len(cams)} camera(s), {len(imgs)} registered images, {len(xyz):,} points")

keep = (err < 2.0) & (trk >= 3)                 # drop poorly triangulated points
xyz, rgb = xyz[keep], rgb[keep]
C = np.stack([d["c2w"][:3, 3] for d in imgs])   # camera centres
d = np.linalg.norm(xyz - C.mean(0), axis=1)
keep = d < 5 * np.median(d)                     # drop far outliers
xyz, rgb = xyz[keep], rgb[keep]
print(f"  {len(xyz):,} points after removing high-error / far-away ones")

# ------------------------------------------------------------------ find the floor
up_hint = -np.stack([d["c2w"][:3, 1] for d in imgs]).mean(0)   # OpenCV camera: +y is image-down
up_hint /= np.linalg.norm(up_hint)
thr = 0.01 * np.median(d)                                      # 1% of the scene size
best, best_n, best_p = 0, None, None
for _ in range(3000):
    s = xyz[rng.choice(len(xyz), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
    if nn < 1e-12:
        continue
    n /= nn
    if n @ up_hint < 0:
        n = -n
    if n @ up_hint < np.cos(np.radians(30)):        # must be roughly horizontal
        continue
    if np.median((C - s[0]) @ n) <= 0:              # cameras must be above it
        continue
    cnt = (np.abs((xyz - s[0]) @ n) < thr).sum()
    if cnt > best:
        best, best_n, best_p = cnt, n, s[0]

if best_n is None or best < 0.03 * len(xyz):
    print("  WARNING: no clear floor found - using the cameras' average 'up' and putting the floor --cam-height below them")
    n = up_hint
    h_units = None
else:
    inl = xyz[np.abs((xyz - best_p) @ best_n) < thr]
    c0 = inl.mean(0)
    n = np.linalg.svd(inl - c0)[2][2]               # refine the plane on its inliers
    if n @ up_hint < 0:
        n = -n
    best_p = c0
    h_units = float(np.median((C - best_p) @ n))
    print(f"  floor: {len(inl):,} points ({100 * len(inl) / len(xyz):.0f}%), tilted {np.degrees(np.arccos(np.clip(n @ up_hint, -1, 1))):.1f} deg "
          f"from the cameras' up, cameras {h_units:.3f} COLMAP units above it")

# ------------------------------------------------------------------ scale
if a.scale is not None:
    s = a.scale
elif a.cam_height is not None and h_units is not None:
    s = a.cam_height / h_units
elif a.cam_height is not None:
    s = 1.0
    print("  (no floor: --cam-height only sets where the floor is, the scale stays COLMAP units)")
else:
    s = 1.0
    print("  WARNING: no --cam-height or --scale given - the scene stays in COLMAP units, not metres")
if h_units is None:
    h_units = (a.cam_height or 1.0) / s
    best_p = C.mean(0) - h_units * n

# ------------------------------------------------------------------ rotation: z = floor normal, x = walking direction
fwd = np.stack([d["c2w"][:3, 2] for d in imgs]).mean(0)
if len(C) > 1 and np.linalg.norm(C[-1] - C[0]) > 1e-6:
    fwd = C[-1] - C[0]                                   # prefer the direction actually walked
x = fwd - (fwd @ n) * n; x /= np.linalg.norm(x)
y = np.cross(n, x)
R = np.stack([x, y, n])                                  # world -> aligned
o = C[0] - ((C[0] - best_p) @ n) * n                     # floor point under the first camera


def tf(P):
    return s * (P - o) @ R.T


xyz_w = tf(xyz)
print(f"  scale {s:.4f} m per COLMAP unit; scene spans {np.ptp(xyz_w, 0).round(2)} m (x, y, z)")

# ------------------------------------------------------------------ write images (undistorted), cameras.json, points.npz
os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
try:
    import cv2
except ImportError:
    cv2 = None
frames = []
for i, im in enumerate(imgs):
    cam = cams[im["cam"]]
    src = os.path.join(a.images, im["name"])
    dst_name = os.path.splitext(os.path.basename(im["name"]))[0] + ".jpg"
    dst = os.path.join(a.out, "images", dst_name)
    if np.abs(cam["dist"]).max() > 0:
        if cv2 is None:
            raise SystemExit("this COLMAP model has lens distortion and OpenCV is missing: pip install opencv-python, "
                             "or run COLMAP's image_undistorter first")
        img = cv2.imread(src)
        cv2.imwrite(dst, cv2.undistort(img, cam["K"], cam["dist"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        shutil.copy(src, dst)
    c2w = np.eye(4)
    c2w[:3, :3] = R @ im["c2w"][:3, :3]
    c2w[:3, 3] = tf(im["c2w"][:3, 3][None])[0]
    frames.append(dict(file=f"images/{dst_name}", w=cam["w"], h=cam["h"], K=cam["K"].tolist(), c2w=c2w.tolist(),
                       camera="phone", idx=i, time=i / a.fps, pass_=1))
for f in frames:
    f["pass"] = f.pop("pass_")

val = list(range(0, len(frames), a.val_every))
train = [i for i in range(len(frames)) if i not in set(val)]
meta = dict(name=os.path.basename(os.path.normpath(a.out)), units="metres" if (a.scale or a.cam_height) else "colmap units",
            world="floor z = 0, z up, x = walking direction, origin under the first camera",
            note="converted from COLMAP by colmap_to_scene.py; images undistorted to pinhole",
            size_wh=[frames[0]["w"], frames[0]["h"]])
json.dump(dict(meta=meta, frames=frames, splits=dict(train=train, val=val, all=list(range(len(frames))))),
          open(os.path.join(a.out, "cameras.json"), "w"))
np.savez(os.path.join(a.out, "points.npz"), xyz=xyz_w.astype(np.float32), rgb=rgb)
heights = np.array([f["c2w"][2][3] for f in frames])
print(f"wrote {a.out}: {len(frames)} frames ({len(train)} train / {len(val)} val), {len(xyz_w):,} points; "
      f"camera height {heights.min():.2f}..{heights.max():.2f} m")

# ------------------------------------------------------------------ debug: project the points into the middle frame
if cv2 is not None:
    f = frames[len(frames) // 2]
    img = cv2.imread(os.path.join(a.out, f["file"]))
    w2c = np.linalg.inv(np.array(f["c2w"])); K = np.array(f["K"])
    pc = xyz_w @ w2c[:3, :3].T + w2c[:3, 3]
    ok = pc[:, 2] > 0.05
    uv = pc[ok] @ K.T; uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    z = pc[ok, 2]
    inb = (uv[:, 0] >= 0) & (uv[:, 0] < f["w"]) & (uv[:, 1] >= 0) & (uv[:, 1] < f["h"])
    zz = np.clip(z[inb] / np.percentile(z[inb], 95), 0, 1)
    for (u, v), t in zip(uv[inb], zz):
        cv2.circle(img, (int(u), int(v)), 2, (0, int(255 * t), int(255 * (1 - t))), -1)
    cv2.imwrite(os.path.join(a.out, "debug_projection.jpg"), img)
    print(f"  saved {a.out}/debug_projection.jpg (dots red = near, green = far; they must sit on the scene)")