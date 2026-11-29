"""
main.py
-------
FastAPI MVP backend: end-to-end pipeline.

    Upload image -> YOLO defect detection -> OpenCV measurement
    -> IS 456 limit check -> RAG audit note (free local LLM)
    -> JSON report

Run:
    uvicorn main:app --reload --port 8000

Test:
    curl -X POST "http://localhost:8000/inspect" \
         -F "file=@sample.jpg" \
         -F "altitude_m=15" -F "focal_length_mm=8.8" \
         -F "sensor_width_mm=13.2" -F "image_width_px=4000"
"""

import shutil
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from detector import DefectDetector
from measurement import GSDParams, check_is456_limit, crack_width_and_length, spall_area
from rag_compliance import ComplianceRAG

app = FastAPI(title="BuildGuard AI - MVP")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Loaded once at startup (models are heavy; don't reload per-request)
detector = DefectDetector()
rag = None  # lazy-loaded so the API still starts even if Ollama isn't running yet


def get_rag() -> ComplianceRAG:
    global rag
    if rag is None:
        rag = ComplianceRAG()
    return rag


@app.get("/health")
def health():
    return {"status": "ok", "using_finetuned_weights": detector.using_finetuned}


@app.post("/inspect")
async def inspect(
    file: UploadFile = File(...),
    sensor_width_mm: float = Form(13.2),
    focal_length_mm: float = Form(8.8),
    image_width_px: int = Form(4000),
    altitude_m: float | None = Form(None),
    known_reference_mm_per_pixel: float | None = Form(None),
    generate_audit_notes: bool = Form(True),
):
    # 1. Save upload
    ext = Path(file.filename).suffix or ".jpg"
    img_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    with img_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    img = cv2.imread(str(img_path))
    actual_width_px = img.shape[1] if img is not None else image_width_px

    gsd = GSDParams(
        sensor_width_mm=sensor_width_mm,
        focal_length_mm=focal_length_mm,
        image_width_px=actual_width_px,
        altitude_m=altitude_m,
        known_reference_mm_per_pixel=known_reference_mm_per_pixel,
    )

    # 2. YOLO detection
    defects = detector.detect(str(img_path))

    # 3. Measurement + 4. Compliance check + 5. RAG audit note (per defect)
    report = []
    for d in defects:
        entry = {
            "class_name": d.class_name,
            "confidence": round(d.confidence, 3),
            "bbox_xyxy": d.bbox_xyxy,
        }

        if "crack" in d.class_name:
            m = crack_width_and_length(d.mask, gsd)
            entry["measurement"] = m
            entry["is456_check"] = check_is456_limit(m["max_width_mm"])
        elif d.class_name in ("spalling", "coating_peel"):
            entry["measurement"] = {"area_m2": spall_area(d.mask, gsd)}
        else:
            entry["measurement"] = {}

        if generate_audit_notes:
            try:
                entry["audit_note"] = get_rag().generate_audit_note(
                    defect_description=f"{d.class_name} detected (confidence {d.confidence:.2f})",
                    measurement=entry["measurement"],
                )
            except Exception as e:
                entry["audit_note"] = f"[RAG unavailable - is Ollama running? ({e})]"

        report.append(entry)

    return {
        "image": str(img_path),
        "num_defects": len(report),
        "defects": report,
    }
