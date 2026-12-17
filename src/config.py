from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = ROOT / "models" / "yolo11n_best.pt"
RESNET_WEIGHTS = ROOT / "models" / "resnet50_balanced_best.pth"
DEFAULT_IMAGE_SIZE = 640
DEFAULT_CONFIDENCE = 0.25
DEFAULT_NMS_IOU = 0.50
CLASSIFIER_SIZE = 224
