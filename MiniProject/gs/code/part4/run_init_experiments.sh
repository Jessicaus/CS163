#!/usr/bin/env bash
# Part 4 initialization experiments (NO depth supervision): voxel size and max depth.
# Run from the gs-mini-project/code folder:   bash part4/run_init_experiments.sh
# Make sure part4/train.py ends with   Trainer(scene, cfg, a.out).train()   (depth loss OFF) before running.
set -e
INIT_DIR=data/part4_init                   # the initializations are data: kept out of code/ (and out of the submission)
mkdir -p "$INIT_DIR"

run () {   # run <name> <make_init options...>
    name=$1; shift
    echo "=== $name ==="
    python part4/make_init.py --out "$INIT_DIR/init_$name.npz" "$@"
    python part4/train.py --init file --init-file "$INIT_DIR/init_$name.npz" --out runs/p4_init_$name
}

run default                      # 8 cm voxels, points seen within 60 m (our setting)
run voxel05  --voxel 0.05        # denser: 5 cm voxels
run voxel15  --voxel 0.15        # sparser: 15 cm voxels
run depth30  --max-depth 30      # only points seen within 30 m

# ---- results table
python - <<'EOF'
import json, os
rows = [("baseline (random)", "runs/p4_base")] + [(n, f"runs/p4_init_{n}") for n in ["default", "voxel05", "voxel15", "depth30"]]
print(f"\n{'run':<20}{'PSNR':>8}{'SSIM':>8}{'LPIPS':>8}{'#Gauss':>10}")
for name, d in rows:
    f = os.path.join(d, "metrics.json")
    if not os.path.exists(f):
        print(f"{name:<20}  (no {f})"); continue
    m = json.load(open(f)); v = m["val_pass2"]
    print(f"{name:<20}{v['psnr']:8.2f}{v['ssim']:8.3f}{v['lpips']:8.3f}{m['num_gaussians']:10,}")
EOF