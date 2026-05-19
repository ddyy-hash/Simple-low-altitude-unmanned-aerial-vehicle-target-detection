# Model Card

## Task

Low-altitude unmanned aerial vehicle target detection with four anonymized
object classes.

## Base Model

- YOLOv8x detector
- 1280 image size
- AdamW optimizer
- cosine learning-rate schedule
- custom loss and augmentation experiments for class imbalance, small targets,
  and illumination variation

## Public Metrics

Metrics are from `experiments/yolov8x_custom_loss2/results.csv`.

| Metric | Final value |
| --- | ---: |
| Precision | 0.82420 |
| Recall | 0.74664 |
| mAP50 | 0.79704 |
| mAP50-95 | 0.48214 |

Best observed checkpoints:

| Metric | Epoch | Value |
| --- | ---: | ---: |
| Best mAP50 | 230 | 0.79803 |
| Best mAP50-95 | 290 | 0.48214 |

## Dataset Policy

The original dataset and batch visualizations are not included. The repository
only publishes aggregate metrics and figures that do not expose raw training
images.

Curated detection-result screenshots are included to demonstrate behavior on
low-altitude UAV scenes. Full visualization folders and original train/val data
remain local-only.

## Limitations

- Class names are anonymized as `class_0` to `class_3`.
- The public repository is intended for code and experiment review, not for
  direct benchmark reproduction without the private dataset.
- The `best.pt` checkpoint is excluded because it is larger than GitHub's
  normal file limit.
