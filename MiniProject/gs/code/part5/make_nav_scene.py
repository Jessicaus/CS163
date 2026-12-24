"""Turn your own 3DGS scan into a scene for the navigation simulator, plus a benchmark file with one route along the
path you walked.

    python make_nav_scene.py --splat <gs-mini-project>/code/runs/p5/scene.ply \
                             --cameras <gs-mini-project>/code/data/part5_mine/cameras.json
    python evaluate.py --policy code/policy.py --benchmark mine --save_video videos/mine

Run it inside mini-project-nav/. It writes
    evaluation-scenes/mine/splat.ply   your 3DGS (copied)
    evaluation-scenes/mine/grid.npz    ground height 0 (the converter put the floor at z = 0), walkable = a corridor
                                       along your walking path
    evaluation-scenes/mine/mesh.ply    collision mesh: boxes where solid Gaussians are at robot height, except right on
                                       your walking path (you walked there, so anything on it is a floater)
    evaluation-scenes/mine.json        the camera settings of dev.json and one episode: start at the beginning of your
                                       walk, goal at its end, centerline = the path you walked

Assumes the scene came from colmap_to_scene.py: metres, z up, floor at z = 0.
"""
import argparse, json, os, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--splat", required=True, help="the trained 3DGS .ply (runs/p5/scene.ply)")
ap.add_argument("--cameras", required=True, help="cameras.json of the converted scene (data/part5_mine/cameras.json)")
ap.add_argument("--name", default="mine", help="scene id and benchmark name")
ap.add_argument("--root", default=os.getcwd(), help="the mini-project-nav folder (default: the folder you run this from)")
ap.add_argument("--half-width", type=float, default=1.0, help="walkable corridor: metres each side of the walked path")
ap.add_argument("--clear", type=float, default=0.45, help="ignore obstacles closer than this to the walked path (floaters)")
ap.add_argument("--min-pts", type=int, default=4, help="a 10 cm cell is an obstacle if it holds at least this many solid Gaussians")
ap.add_argument("--trim", type=float, default=0.0, help="start the route this many metres into the walk (skips the shaky start)")
ap.add_argument("--yaw-dist", type=float, default=2.0, help="start/end heading = direction over this many metres of the route")
ap.add_argument("--cam-height", type=float, default=None, help="override the robot camera height (dev.json uses 0.55 m)")
a = ap.parse_args()

RES = 0.1
ROBOT_Z = (0.15, 0.15 + 0.558)              # the robot's collision box spans these heights above the ground (sim/scene.py)


# ------------------------------------------------------------------ minimal binary PLY reader / writer (no extra packages)
def read_ply_vertices(path):
    with open(path, "rb") as f:
        props, n, fmt = [], 0, None
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[2]); in_vertex = True
            elif line.startswith("element"):
                in_vertex = False
            elif line.startswith("property") and in_vertex:
                t, name = line.split()[1:3]
                props.append((name, {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1",
                                     "int": "i4", "int32": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}[t]))
            elif line == "end_header":
                break
        if fmt != "binary_little_endian":
            raise SystemExit(f"{path}: expected a binary_little_endian .ply, got {fmt}")
        return np.frombuffer(f.read(n * np.dtype([(p, "<" + t) for p, t in props]).itemsize),
                             dtype=[(p, "<" + t) for p, t in props], count=n)


def write_mesh_ply(path, V, F):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
                 f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(np.asarray(V, "<f4").tobytes())
        faces = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        faces["n"] = 3; faces["i"] = F
        f.write(faces.tobytes())


BOX_F = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
                  [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


def boxes(lo, hi):
    """lo, hi: [N, 3] corners -> vertices, faces of N closed boxes."""
    c = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    V = lo[:, None, :] + c[None] * (hi - lo)[:, None, :]
    F = BOX_F[None] + 8 * np.arange(len(lo))[:, None, None]
    return V.reshape(-1, 3), F.reshape(-1, 3)


if not os.path.exists(os.path.join(a.root, "evaluation-scenes", "dev.json")):
    raise SystemExit(f"{a.root}/evaluation-scenes/dev.json not found - run this from inside mini-project-nav, or pass --root")

# ------------------------------------------------------------------ the walked path
cams = json.load(open(a.cameras))
P = np.array([np.array(f["c2w"])[:2, 3] for f in cams["frames"]])
order = np.argsort([f.get("time", i) for i, f in enumerate(cams["frames"])])
P = P[order]
# resample every 0.25 m along the path (smooths the hand-held wobble)
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
k = max(int(len(P) // 5), 1)                                  # light smoothing: moving average over ~5 frames
Ps = np.array([P[max(i - k // 2, 0): i + k // 2 + 1].mean(0) for i in range(len(P))])
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ps, axis=0), axis=1))]
s = np.arange(a.trim, seg[-1] + 1e-9, 0.25)
path = np.c_[np.interp(s, seg, Ps[:, 0]), np.interp(s, seg, Ps[:, 1])]
length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
print(f"walked path: {len(P)} frames, route length {length:.2f} m")
if length < 2.0:
    print("  WARNING: the route is shorter than 2 m - the robot will start almost at the goal (success = within 1 m of it)")


def heading(p, q):
    return float(np.arctan2(q[1] - p[1], q[0] - p[0]))


look = min(len(path) - 1, max(int(round(a.yaw_dist / 0.25)), 1))   # heading over the first / last --yaw-dist metres
yaw0 = heading(path[0], path[look])
yaw1 = heading(path[-1 - look], path[-1])
turn = float(np.degrees((yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi))

# ------------------------------------------------------------------ grid: ground height 0, walkable corridor
G = read_ply_vertices(a.splat)
xyz = np.stack([G["x"], G["y"], G["z"]], 1).astype(np.float64)
lo_xy = np.minimum(path.min(0), np.percentile(xyz[:, :2], 1, axis=0)) - 2.0
hi_xy = np.maximum(path.max(0), np.percentile(xyz[:, :2], 99, axis=0)) + 2.0
W, H = int(np.ceil((hi_xy[0] - lo_xy[0]) / RES)), int(np.ceil((hi_xy[1] - lo_xy[1]) / RES))
cx = lo_xy[0] + (np.arange(W) + 0.5) * RES
cy = lo_xy[1] + (np.arange(H) + 0.5) * RES
gx, gy = np.meshgrid(cx, cy)                                  # [H, W]: row = y, column = x (as sim/scene.py indexes it)
cells = np.stack([gx.ravel(), gy.ravel()], 1)


def dist_to_path(pts):
    d = np.full(len(pts), np.inf)
    for p, q in zip(path[:-1], path[1:]):
        v = q - p; L2 = max(v @ v, 1e-12)
        t = np.clip(((pts - p) @ v) / L2, 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (p + t[:, None] * v), axis=1))
    return d


walkable = (dist_to_path(cells) <= a.half_width).reshape(H, W)
grid = dict(ground_z=np.zeros((H, W), np.float32), walkable=walkable.astype(np.uint8),
            crosswalk=np.zeros((H, W), np.uint8), origin_xy=lo_xy.astype(np.float32),
            resolution_m=np.array([RES], np.float32))

# ------------------------------------------------------------------ collision mesh from solid Gaussians at robot height
opa = 1 / (1 + np.exp(-G["opacity"].astype(np.float64)))
scl = np.exp(np.stack([G["scale_0"], G["scale_1"], G["scale_2"]], 1).astype(np.float64)).max(1)
solid = (opa > 0.5) & (scl < 0.3) & (xyz[:, 2] > ROBOT_Z[0]) & (xyz[:, 2] < ROBOT_Z[1])
solid &= dist_to_path(xyz[:, :2]) > a.clear
col = np.floor((xyz[solid, 0] - lo_xy[0]) / RES).astype(int)
row = np.floor((xyz[solid, 1] - lo_xy[1]) / RES).astype(int)
ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
count = np.zeros((H, W), int)
np.add.at(count, (row[ok], col[ok]), 1)
occ_r, occ_c = np.nonzero(count >= a.min_pts)
if len(occ_r):
    lo = np.c_[lo_xy[0] + occ_c * RES, lo_xy[1] + occ_r * RES, np.full(len(occ_r), ROBOT_Z[0])]
    V, F = boxes(lo, lo + [RES, RES, ROBOT_Z[1] - ROBOT_Z[0]])
else:                                                        # nothing to hit: one tiny box far below the scene
    V, F = boxes(np.array([[0.0, 0.0, -100.0]]), np.array([[0.01, 0.01, -99.99]]))
blocked = (count >= a.min_pts) & walkable
print(f"collision mesh: {len(occ_r):,} obstacle cells (10 cm) from {solid.sum():,} solid Gaussians at robot height; "
      f"{blocked.sum()} of them inside the walkable corridor")

# ------------------------------------------------------------------ write the scene and the benchmark file
out = os.path.join(a.root, "evaluation-scenes", a.name)
os.makedirs(out, exist_ok=True)
shutil.copy(a.splat, os.path.join(out, "splat.ply"))
np.savez(os.path.join(out, "grid.npz"), **grid)
write_mesh_ply(os.path.join(out, "mesh.ply"), V, F)

dev = json.load(open(os.path.join(a.root, "evaluation-scenes", "dev.json")))
camera = dict(dev["camera"])
if a.cam_height is not None:
    camera["height_m"] = a.cam_height
episode = dict(route_id=f"{a.name}_0", start=path[0].tolist(), yaw=yaw0, end=path[-1].tolist(), length=length,
               turn_deg=turn, centerline=path.tolist())
dev_ep = next(iter(dev["scenes"].values()))["episodes"][0]
missing = [k for k in dev_ep if k not in episode]
for k in missing:                                            # unknown extra fields: copy the type of dev's value sensibly
    print(f"  NOTE: dev.json episodes also have '{k}' (= {str(dev_ep[k])[:60]}); copied as-is - check it makes sense")
    episode[k] = dev_ep[k]
bench = dict(camera=camera, scenes={a.name: dict(id=a.name, episodes=[episode])})
json.dump(bench, open(os.path.join(a.root, "evaluation-scenes", f"{a.name}.json"), "w"), indent=1)

print(f"wrote {out}/ (splat.ply, grid.npz {H}x{W}, mesh.ply) and evaluation-scenes/{a.name}.json")
print(f"route: start {np.round(path[0], 2).tolist()} yaw {np.degrees(yaw0):.0f} deg -> end {np.round(path[-1], 2).tolist()}, "
      f"{length:.2f} m, turn {turn:.0f} deg; robot camera at {camera['height_m']} m")
print(f"\nnext:  python evaluate.py --policy code/policy.py --benchmark {a.name} --save_video videos/{a.name}")