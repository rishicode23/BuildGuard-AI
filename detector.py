"""
detector.py
-----------
Stage 2 of the pipeline (Dual CV Engine - detection half).

Uses YOLOv8/v11 segmentation (Ultralytics, fully open-source, no API cost)
to detect and mask building defects: cracks, spalling, rebar exposure,
dampness/efflorescence.

FREE TRAINING DATA (public, no cost) you can use to fine-tune this model:
  1. SDNET2018            - 56,000+ labeled concrete crack images (Utah State Univ, open)
  2. METU Crack Dataset    - 40,000 crack/no-crack concrete patches (open)
  3. CODEBRIM              - multi-target concrete defect dataset (crack, spall,
                              efflorescence, corrosion, exposed rebar) - open
  4. Roboflow Universe "concrete-crack-detection" / "structural-defects"
     public projects - already YOLO-formatted, free to download.

For the MVP, this module ships with a zero-shot fallback: if no fine-tuned
weights are found, it uses the stock COCO-pretrained YOLO model just so the
pipeline runs end-to-end; you MUST swap in weights trained on the datasets
above (or your own labeled drone/mobile images) for real defect accuracy.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from ultralytics import YOLO


DEFECT_CLASSES = [
    "hairline_crack",
    "structural_crack",
    "spalling",
    "rebar_exposure",
    "water_seepage",
    "efflorescence",
    "coating_peel",
]


@dataclass
class Defect:
    class_name: str
    confidence: float
    bbox_xyxy: List[float]           # pixel coords [x1, y1, x2, y2]
    mask: np.ndarray | None          # binary segmentation mask (H x W), for measurement.py


class DefectDetector:
    def __init__(self, weights_path: str = "weights/buildguard_yolo_seg.pt"):
        """
        weights_path: path to a YOLO segmentation model fine-tuned on
        SDNET2018 / METU / CODEBRIM (see module docstring). Falls back to
        the public 'yolov8n-seg.pt' checkpoint (auto-downloaded by
        ultralytics) if custom weights aren't found, so the MVP still runs.
        """
        if Path(weights_path).exists():
            self.model = YOLO(weights_path)
            self.using_finetuned = True
        else:
            print(f"[detector] '{weights_path}' not found - falling back to "
                  f"stock yolov8n-seg.pt. Fine-tune on SDNET2018/CODEBRIM "
                  f"before production use.")
            self.model = YOLO("yolov8n-seg.pt")
            self.using_finetuned = False

    def detect(self, image_path: str, conf_threshold: float = 0.35) -> List[Defect]:
        results = self.model.predict(source=image_path, conf=conf_threshold, verbose=False)
        defects: List[Defect] = []

        for r in results:
            names = r.names
            if r.masks is None:
                continue
            for box, mask, cls_id, conf in zip(
                r.boxes.xyxy.cpu().numpy(),
                r.masks.data.cpu().numpy(),
                r.boxes.cls.cpu().numpy(),
                r.boxes.conf.cpu().numpy(),
            ):
                cls_name = names[int(cls_id)]
                defects.append(
                    Defect(
                        class_name=cls_name,
                        confidence=float(conf),
                        bbox_xyxy=box.tolist(),
                        mask=mask,
                    )
                )
        return defects


if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    det = DefectDetector()
    for d in det.detect(img):
        print(f"{d.class_name} ({d.confidence:.2f}) @ {d.bbox_xyxy}")
