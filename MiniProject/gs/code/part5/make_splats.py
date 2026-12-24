import numpy as np
from plyfile import PlyData, PlyElement

xyz, rgb = [], []
for line in open("part5/sparse/main/points3D.txt"):
    if line.startswith("#"): continue
    v = line.split(); xyz.append([float(x) for x in v[1:4]]); rgb.append([int(c) for c in v[4:7]])
xyz, rgb = np.array(xyz, np.float32), np.array(rgb, np.float32) / 255

n = len(xyz); C0 = 0.28209479177387814
el = np.empty(n, dtype=[(k, "f4") for k in ["x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity",
                                             "scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]])
el["x"], el["y"], el["z"] = xyz.T
el["f_dc_0"], el["f_dc_1"], el["f_dc_2"] = ((rgb - 0.5) / C0).T
el["opacity"] = 5.0                                   # nearly opaque
for k in ("scale_0", "scale_1", "scale_2"): el[k] = np.log(0.01)   # small dots
el["rot_0"], el["rot_1"], el["rot_2"], el["rot_3"] = 1, 0, 0, 0
PlyData([PlyElement.describe(el, "vertex")]).write("part5/sparse_splats.ply")
print(n, "points -> part5/sparse_splats.ply")