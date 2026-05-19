# Weights

Model weights are intentionally not tracked in this public repository.

The local training run produced:

| File | Local size | Status |
| --- | ---: | --- |
| `best.pt` | 136.9 MB | excluded from GitHub because it exceeds the 100 MB file limit |
| YOLO base checkpoints | 5-137 MB | excluded; download through Ultralytics or store separately |

Recommended options for sharing weights:

- GitHub Releases, if the file is compressed below platform limits
- Git LFS, if the repository is configured for large binary assets
- a separate model registry or cloud storage link

The repository keeps `experiments/yolov8x_custom_loss2/args.yaml`,
`results.csv`, `metrics_summary.json`, and aggregate figures so the training
setup and reported metrics remain auditable without publishing large binaries.
