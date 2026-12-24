# Part 5 (extra credit): 3DGS of my own scene + robot driving

Pipeline: phone video → frames → COLMAP camera poses → gsmini scene → 3DGS training → `scene.ply` → robot drives in it
(navigation project simulator).

All commands in steps 0–5 are run from the `code/` folder of the 3DGS project.

| File | What it does |
|---|---|
| `colmap_to_scene.py` | converts the COLMAP model into a gsmini scene (`images/`, `cameras.json`, `points.npz`): undistorts the images, aligns the floor to z = 0, scales to metres |
| `train.py` | trains 3DGS on that scene and exports `scene.ply` |
| `make_splats.py` | (optional) turns COLMAP's sparse points into a `.ply` that opens in SuperSplat |
| `make_nav_scene.py` | turns the trained `scene.ply` into a scene + route for the navigation simulator |

## 0. Requirements

```bash
sudo apt install ffmpeg colmap        # or: conda install -c conda-forge ffmpeg colmap
pip install opencv-python             # used to undistort the images
```

## 1. Record the scan

- About 10 s of video, walking slowly along the path the robot will drive, phone at roughly robot-camera height.
- Drift a little sideways while walking; don't spin in place. Lock exposure/focus. Avoid blank walls and moving people.
- Note roughly how high you held the phone (e.g. 1.0 m) — this sets the metric scale.

## 2. Extract frames

```bash
mkdir -p part5/images
ffmpeg -i yrl.mp4 -vf "fps=10,scale=1280:-1" -q:v 2 part5/images/%04d.jpg
ls part5/images | wc -l               # ~100 frames (mine: 116)
```

## 3. Camera poses with COLMAP

```bash
# features
QT_QPA_PLATFORM=offscreen colmap feature_extractor \
    --database_path part5/database.db --image_path part5/images \
    --ImageReader.single_camera 1 --SiftExtraction.use_gpu 0

# matching: sequential (video frames), low memory
colmap sequential_matcher --database_path part5/database.db \
    --SiftMatching.use_gpu 0 --SiftMatching.num_threads 4 --SiftMatching.max_num_matches 16384 \
    --SequentialMatching.overlap 15

# reconstruction
mkdir -p part5/sparse
colmap mapper --database_path part5/database.db --image_path part5/images --output_path part5/sparse
```

> Newer COLMAP versions rename the `SiftExtraction` / `SiftMatching` options to `FeatureExtraction` / `FeatureMatching`.
> If a command is `Killed` (out of memory), lower `num_threads` to 2. Exhaustive matching (`automatic_reconstructor`)
> ran out of memory on my machine, which is why sequential matching is used.

**Pick the good model.** COLMAP may write several (`part5/sparse/0`, `1`, …). Check each:

```bash
colmap model_analyzer --path part5/sparse/0
colmap model_analyzer --path part5/sparse/1
```

Use the one whose **Registered images** is close to the number of frames (mine: `sparse/1`, 116/116 images,
57,877 points, 0.96 px reprojection error). Rename it and export it as text:

```bash
mv part5/sparse/1 part5/sparse/main
colmap model_converter --input_path part5/sparse/main --output_path part5/sparse/main --output_type TXT
ls part5/sparse/main                  # cameras.txt  images.txt  points3D.txt  (+ .bin)
```

Optional: look at the sparse point cloud in SuperSplat. COLMAP's own `.ply` export stores colours as a plain point
cloud, which SuperSplat can't read, so `make_splats.py` rewrites the points as tiny coloured splats:

```bash
python part5/make_splats.py part5/sparse/main/points3D.txt part5/sparse_splats.ply
```

Copy `part5/sparse_splats.ply` to your computer, open https://superspl.at/editor, and **drag the file onto the 3D
view** (the file picker may grey it out; drag-and-drop or File → Import works). You should see the outline of the
scene as coloured dots; it will be tilted, which is normal (COLMAP doesn't know which way is up — step 4 fixes that).
If the dots are too small or too big, add a dot size at the end, e.g. `... part5/sparse_splats.ply 0.05`.

## 4. Convert to a gsmini scene

```bash
python part5/colmap_to_scene.py --colmap part5/sparse/main --images part5/images \
    --out data/part5_mine --cam-height 1.0
```

`--cam-height` = how high the phone was above the floor, in metres.

Check the printout (floor found, scene size in metres looks right) and open
`data/part5_mine/debug_projection.jpg`: the coloured dots (red = near, green = far) must sit on the objects in the photo.

Output: `data/part5_mine/` with `images/` (undistorted), `cameras.json` (splits `train`, `val` = every 8th frame, `all`)
and `points.npz` (initial points, metres, floor at z = 0, z up, x = walking direction).

## 5. Train and export

```bash
python part5/train.py data/part5_mine runs/p5
```

Results in `runs/p5/`: `metrics.json`, `renders/val/` (real | rendered side by side), and **`scene.ply`** — the 3DGS
reconstruction. Drag `scene.ply` onto https://superspl.at/editor to view it.

## 6. Drive the robot

In the navigation project (`nav-project/mini-project-nav`, with `nav-assets.tar` unpacked by `python unpack_files.py`):

```bash
uv pip install -r requirements.txt       # simulator packages (trimesh, python-fcl, efficientnet_pytorch, ...)
python check_setup.py

GS=~/projects/CS163-Projects-2026Fall/gs-mini-project/code
python $GS/part5/make_nav_scene.py --splat $GS/runs/p5/scene.ply --cameras $GS/data/part5_mine/cameras.json \
    --trim 0.8 --half-width 1.5
python evaluate.py --policy code/policy.py --benchmark mine --save_video videos/mine
```

`make_nav_scene.py` writes `evaluation-scenes/mine/` (`splat.ply`, collision mesh `mesh.ply`, walkable grid `grid.npz`)
and `evaluation-scenes/mine.json` (one route along the walked path):

- walkable = a corridor of ±1.5 m around the walked path
- collision mesh = 10 cm boxes where solid Gaussians are at robot height (0.15–0.71 m), ignoring anything within
  0.45 m of the walked path (I walked through there, so it can only be a floater)
- route = the camera trajectory; `--trim 0.8` skips the shaky first 0.8 m and the start heading is measured over 2 m,
  so the robot starts facing along the route (without this, it started ~40° off and left the walkable area)

The first-person video is written to `videos/mine/`; copy it to `drive.mp4`.

## 7. Submission

- `drive.mp4` (in gs.zip): the robot driving in the scene
- `links.txt` (in gs.zip): one Google Drive folder (shared "anyone with the link") with
  - the 3DGS reconstruction: `runs/p5/scene.ply`
  - the raw scan data: `yrl.mp4`