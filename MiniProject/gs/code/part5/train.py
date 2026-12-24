"""Part 5 (extra credit): train 3DGS on your own COLMAP scene and export the .ply

    python part5/train.py data/part5_mine runs/p5
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gsmini import Config, Scene, Trainer
try:
    from gsmini.gs import export_ply
except ImportError:
    from gsmini import export_ply

data = sys.argv[1] if len(sys.argv) > 1 else "data/part5_mine"
out = sys.argv[2] if len(sys.argv) > 2 else "runs/p5"

scene = Scene(data)
p = np.load(os.path.join(data, "points.npz"))
scene.init_points = {"xyz": p["xyz"].astype(np.float32), "rgb": p["rgb"].astype(np.uint8)}
print(f"init from COLMAP points: {len(p['xyz']):,}")

cfg = Config(steps=7000, train_split="train", eval_splits=["val"])
t = Trainer(scene, cfg, out)
t.train()
export_ply(t.g.params, os.path.join(out, "scene.ply"))
print(f"exported {out}/scene.ply - open it in https://superspl.at/editor")