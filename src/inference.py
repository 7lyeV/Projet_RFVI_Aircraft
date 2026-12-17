"""Run YOLO11n detection followed by ResNet50 crop classification."""
import argparse
from pathlib import Path
import cv2
from PIL import Image
from ultralytics import YOLO

from .config import YOLO_WEIGHTS, RESNET_WEIGHTS, DEFAULT_IMAGE_SIZE, DEFAULT_CONFIDENCE, DEFAULT_NMS_IOU
from .classifier import load_classifier, classify_pil


def run(image_path, output_path=None, conf=DEFAULT_CONFIDENCE, iou=DEFAULT_NMS_IOU, imgsz=DEFAULT_IMAGE_SIZE):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not YOLO_WEIGHTS.is_file() or not RESNET_WEIGHTS.is_file():
        raise FileNotFoundError("Model weights missing in models/. See README.")
    detector = YOLO(str(YOLO_WEIGHTS))
    classifier, class_names, transform, device = load_classifier(RESNET_WEIGHTS)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Cannot read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = detector.predict(source=str(image_path), imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]

    predictions = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].detach().cpu().tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_bgr.shape[1], x2), min(image_bgr.shape[0], y2)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        label, cls_conf, _ = classify_pil(
            classifier, Image.fromarray(crop_rgb), transform, class_names, device
        )
        det_conf = float(box.conf[0].detach().cpu())
        predictions.append({
            "bbox_xyxy": [x1, y1, x2, y2],
            "class": label,
            "classification_confidence": cls_conf,
            "detection_confidence": det_conf,
        })
        cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
        caption = f"{label} {cls_conf * 100:.1f}%"
        cv2.putText(image_rgb, caption, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return predictions, image_rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="results/prediction.jpg")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    args = parser.parse_args()
    predictions, _ = run(args.image, args.output, args.conf, args.iou, args.imgsz)
    print(f"Aircraft detections classified: {len(predictions)}")
    for i, pred in enumerate(predictions, 1):
        print(f"{i}. {pred['class']} | classifier={pred['classification_confidence']:.3f} "
              f"| detector={pred['detection_confidence']:.3f} | bbox={pred['bbox_xyxy']}")
    print(f"Annotated image saved to: {args.output}")


if __name__ == "__main__":
    main()
