"""Dataset helpers for annotation filtering and YOLO label conversion."""
from pathlib import Path
import pandas as pd


def load_annotations(csv_path):
    df = pd.read_csv(csv_path)
    required = {"filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing annotation columns: {sorted(missing)}")
    return df


def filter_supported_classes(df, class_names):
    return df[df["class"].isin(set(class_names))].copy()


def xyxy_to_yolo(xmin, ymin, xmax, ymax, width, height):
    """Convert pixel xyxy to normalized YOLO center-x, center-y, width, height."""
    cx = ((xmin + xmax) / 2) / width
    cy = ((ymin + ymax) / 2) / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height
    return cx, cy, bw, bh


def write_yolo_labels(df, output_dir, class_id=0):
    """Write one YOLO txt file per image; all aircraft are collapsed to class 0."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, group in df.groupby("filename"):
        lines = []
        for row in group.itertuples():
            cx, cy, bw, bh = xyxy_to_yolo(
                row.xmin, row.ymin, row.xmax, row.ymax, row.width, row.height
            )
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (output_dir / f"{filename}.txt").write_text("\n".join(lines), encoding="utf-8")
