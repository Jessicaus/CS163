import subprocess
import numpy as np

refine_vals = np.geomspace(368, 900, 4).round().astype(int)   # [50, 136, 368, 1000]
reset_vals = np.geomspace(500, 7000, 4).round().astype(int)   # [500, 1205, 2905, 7000]

for r in refine_vals:
    for s in reset_vals:
        print(f"===== refine={r} reset={s} =====", flush=True)
        subprocess.run([
            "python", "part3/train.py", 
            "--refine-every", str(r),
            "--reset-every", str(s),
            "--out", f"runs/p3_r_{r}_s_{s}"
        ])