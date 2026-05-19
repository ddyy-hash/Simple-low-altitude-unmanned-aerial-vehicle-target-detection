# Source Layout

The source files are kept as standalone research scripts.

| Area | Files |
| --- | --- |
| Training | `train_yolov8.py`, `train_yolov8_custom_loss.py`, `train_yolov8_illumination.py`, `train_yolov8_phased.py`, `train_with_monitoring.py` |
| Losses | `custom_losses.py`, `yolov8_augmentation_config.py` |
| Illumination module | `illumination_core.py`, `illumination_integrator.py`, `illumination_pretrain.py`, `yolo_illumination_integration.py` |
| Data utilities | `convert_coco_to_yolo.py`, `yolo_to_coco.py`, `dataset_analysis.py`, `advanced_augmentation.py`, `extreme_image_processor.py` |
| Evaluation and inference | `inference.py`, `inference_with_illumination.py`, `validate_coco_results.py`, `validation_tool.py`, `training_monitor.py` |
| Debugging | `diagnose_nan_issue.py`, `hyperparameter_tuning.py` |

Use `configs/data.example.yaml` as the template for local dataset paths.
