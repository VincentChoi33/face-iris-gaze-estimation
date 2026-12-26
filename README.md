# Face, Iris, and Gaze Estimation

Notebook-based face and eye analysis experiments using MediaPipe and L2CS-Net. The repository covers landmark detection, iris geometry, depth estimation, and gaze prediction in a structured, notebook-first format.

![thumbnail](thumbnail.png)

## Notebook guide

| Notebook | Focus | Main ideas |
|----------|-------|------------|
| [`part1_face_landmark_detection.ipynb`](part1_face_landmark_detection.ipynb) | Face and eye landmark detection | MediaPipe Face Landmarker, blendshape-based blink signals |
| [`part2_iris_analysis.ipynb`](part2_iris_analysis.ipynb) | Iris analysis and distance estimation | Pinhole-camera geometry, iris ellipse fitting, depth estimation |
| [`part3_gaze_estimation.ipynb`](part3_gaze_estimation.ipynb) | Gaze estimation | L2CS-Net inference plus landmark-derived regression features |

## Check evaluation on CPU

Start in the repository root with Python 3.12. The checks use synthetic tensors to verify split isolation, prediction order and label matching. They require no face images or model downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-check.txt
python -m unittest -v test_gaze_validation
```

## Run the notebooks

Install `requirements-notebooks.txt` in the same environment and run `jupyter lab`. Place your PNG files in `images/`. The original illustration grids index 19 images. The setup cell fetches the Face Landmarker task if the file is missing. For the optional L2CS section of Part 3, install [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) and supply a trusted `L2CSNet_gaze360.pkl`. Skip that section to use only the landmark regressors.

The notebooks use MediaPipe 0.10.21 for its legacy drawing API. Some Apple Silicon installations report an x86_64 wheel tag even when the native module contains an arm64 slice. To check that your Python environment can import the required API, run `python -c "from mediapipe import solutions, Image"`.

Part 3 reads a local `labels.csv` with one row per image, matched by filename. Direction 0 means center. Directions 1 through 8 run clockwise from up. For example, the following three rows show two subjects.

```csv
filename,direction,group
1.png,0,A
2.png,3,A
3.png,7,B
```

Use only the columns shown above. Assign the same nonempty group ID to all images of one subject and include at least two subjects for evaluation. To split by image only, remove the entire `group` column. This can put images of the same subject in both training and evaluation. Blank group IDs, duplicate headers and unexpected columns are rejected. The linear and nonlinear models share the same deterministic folds, with each image held out once. The original 19 labels cover only five directions. These experiments cannot establish accuracy across all nine directions.

## References

- [MediaPipe Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker)
- [MediaPipe Iris](https://arxiv.org/abs/2006.11341)
- [L2CS-Net](https://github.com/Ahmednull/L2CS-Net)

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
