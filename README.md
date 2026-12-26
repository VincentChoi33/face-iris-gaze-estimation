# Face, Iris, and Gaze Estimation

Three notebooks take you from facial landmarks to iris geometry and gaze prediction. You can also check how Part 3 separates subjects using synthetic data on a CPU.

![Four synthetic subjects are evaluated one at a time. Each subject supplies three samples.](docs/subject-splits.svg)

## Try the evaluation without images

Run these commands from the repository root with Python 3.12 on macOS or Linux. The [demo](demo_gaze.py) uses a temporary CSV and twelve synthetic offsets. It never opens a camera, reads a face image or downloads a model.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# On Linux, install the CPU build before resolving the other requirements.
if [ "$(uname -s)" = Linux ]; then
  python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
fi
python -m pip install -r requirements-check.txt
python demo_gaze.py
python -m unittest -v test_gaze_validation
```

Each fictional subject has three offsets representing left, center and right. For each held-out subject, a nearest-neighbour rule uses only the other three subjects' offsets. The CSV rows are reversed to check that labels still match by filename.

The demo should report `12 rows checked once | 0 shared subjects per fold`. This checks the split and prediction order. It does not measure real gaze accuracy. To regenerate the diagram, run `python demo_gaze.py --svg > subject-splits.svg`.

## Notebook guide

| Notebook | Focus | Main ideas |
|----------|-------|------------|
| [`part1_face_landmark_detection.ipynb`](part1_face_landmark_detection.ipynb) | Face and eye landmark detection | MediaPipe Face Landmarker, blendshape-based blink signals |
| [`part2_iris_analysis.ipynb`](part2_iris_analysis.ipynb) | Iris analysis and distance estimation | Pinhole-camera geometry, iris ellipse fitting, depth estimation |
| [`part3_gaze_estimation.ipynb`](part3_gaze_estimation.ipynb) | Gaze estimation | L2CS-Net inference plus landmark-derived regression features |

<details>
<summary>Original notebook preview</summary>

![Notebook preview](thumbnail.png)

</details>

## Run the notebooks

Use only images you have permission to process. Put your PNG files in `images/` and prepare `labels.csv` for Part 3. In the same environment, run

```bash
python -m pip install -r requirements-notebooks.txt
jupyter lab
```

The original illustration grids index 19 images. The setup cell fetches the Face Landmarker task if the file is missing. For the optional L2CS section of Part 3, install [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) and supply a trusted `L2CSNet_gaze360.pkl`. To use only the landmark regressors, skip the L2CS imports, pipeline and example grids. The final head-pose cell is a sketch with placeholder points.

The notebooks use MediaPipe 0.10.21 for its legacy drawing API. Some Apple Silicon installations report an x86_64 wheel tag even when the native module contains an arm64 slice. To check that your Python environment can import the required API, run `python -c "from mediapipe import solutions, Image"`.

Part 3 reads a local `labels.csv` with one row per image, matched by filename. Direction 0 means center. Directions 1 through 8 run clockwise from up. For example, the following three rows show two subjects.

```csv
filename,direction,group
1.png,0,A
2.png,3,A
3.png,7,B
```

Use only the columns shown above. Assign the same nonempty group ID to all images of one subject and include at least two subjects for evaluation. To split by image only, remove the entire `group` column. This can put images of the same subject in both training and evaluation. Blank group IDs, duplicate headers and unexpected columns are rejected.

The linear and nonlinear models share the same deterministic folds, with each image held out once. The original 19 labels cover only five directions. These experiments cannot establish accuracy across all nine directions.

## References

- [MediaPipe Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe Iris](https://arxiv.org/abs/2006.11341)
- [L2CS-Net](https://github.com/Ahmednull/L2CS-Net)

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
