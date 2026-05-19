# Simple Low-Altitude UAV Target Detection

YOLOv8-based target detection research project for low-altitude unmanned aerial
vehicle scenes. The repository focuses on small-object detection, class
imbalance, illumination variation, custom loss experiments, and reproducible
training logs.

This is a public showcase repository. It does not publish the private dataset,
raw training images, cache files, or large model checkpoints.

![Detection showcase](docs/figures/detection_showcase.jpg)

## Detection Visualizations

The visualization examples above are selected from local detection result
directories and compressed for public display. They show dense low-altitude UAV
scenes with small vehicles, people, ships, waterfront structures, roads, and
occluded targets.

![Detection detail](docs/figures/detection_detail.jpg)

![Training curves](docs/figures/results.png)

## Highlights

- YOLOv8x detector trained at 1280 resolution for low-altitude aerial scenes.
- Custom loss experiments include focal-style classification weighting,
  IoU-aware regression terms, and class-aware weighting.
- Augmentation scripts target small objects, scale changes, perspective shifts,
  and difficult illumination conditions.
- Illumination-invariance module experiments are included as standalone research
  scripts and configuration.
- Public experiment records include training arguments, per-epoch metrics,
  PR/F1/P/R curves, normalized confusion matrix, and label distribution.
- Curated detection-result screenshots are included, while the original dataset
  and full visualization folders remain local.

## Public Metrics

Run: `yolov8x_custom_loss2`

| Metric | Final value |
| --- | ---: |
| Precision | 0.82420 |
| Recall | 0.74664 |
| mAP50 | 0.79704 |
| mAP50-95 | 0.48214 |

| Best metric | Epoch | Value |
| --- | ---: | ---: |
| Best mAP50 | 230 | 0.79803 |
| Best mAP50-95 | 290 | 0.48214 |

![Precision-recall curve](docs/figures/BoxPR_curve.png)

![Normalized confusion matrix](docs/figures/confusion_matrix_normalized.png)

![Label distribution](docs/figures/labels.jpg)

## Dataset Disclosure

The local dataset is not included in this repository.

| Split | Instances | Public release policy |
| --- | ---: | --- |
| Train | 202,467 boxes | aggregate statistics only |
| Validation | 86,146 boxes | aggregate statistics only |

Class labels are anonymized as `class_0` to `class_3`.

Local-only materials used to prepare this public repository:

- original train/validation dataset
- four full detection visualization folders
- the `best.pt` checkpoint from the YOLOv8x custom-loss run

Only aggregate metrics and a small curated set of detection visualizations are
committed.

## Repository Layout

```text
src/                                training, loss, augmentation, inference, and validation scripts
configs/                            public config templates
docs/figures/                       aggregate training plots and metric figures
docs/model-card.md                  model summary, metrics, and limitations
experiments/yolov8x_custom_loss2/   public training args, CSV logs, and metrics summary
weights/README.md                   checkpoint release policy
```

## Quick Start

```powershell
git clone git@github.com:ddyy-hash/Simple-low-altitude-unmanned-aerial-vehicle-target-detection.git
cd Simple-low-altitude-unmanned-aerial-vehicle-target-detection

python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

copy configs\data.example.yaml data.yaml
# Edit data.yaml to point to your local YOLO-format dataset.

python src\train_yolov8_custom_loss.py --data data.yaml
```

For inference with a local checkpoint:

```powershell
python src\inference.py --model path\to\best.pt --source path\to\images
```

## Notes

- `best.pt` from the local run is about 136.9 MB and is not committed because it
  exceeds GitHub's standard 100 MB file limit.
- Raw training/validation images and YOLO batch visualizations are intentionally
  excluded.
- `experiments/yolov8x_custom_loss2/results.csv` and
  `metrics_summary.json` are included so reported metrics can be inspected.
