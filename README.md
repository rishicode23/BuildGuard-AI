# BuildGuard AI — MVP (Free/Open-Source Stack)

Working end-to-end pipeline: **YOLO detection → OpenCV measurement → free local LLM (RAG) compliance audit**, exposed via FastAPI. No paid API keys required anywhere.

## Pipeline
```
image/video upload
      │
      ▼
detector.py        YOLOv8-Seg (Ultralytics) → crack/spalling/rebar masks
      │
      ▼
measurement.py      OpenCV + skimage → GSD calibration, skeleton width, area (mm/cm/m²)
      │
      ▼
rag_compliance.py   FAISS + free local LLM (Ollama: Llama-3 / Mistral) → IS 456 audit note
      │
      ▼
main.py (FastAPI)   /inspect endpoint → JSON report
```

## 1. Setup

```bash
pip install -r requirements.txt --break-system-packages   # or use a venv

# Free local LLM (no API key, runs on your machine):
# 1. Install Ollama: https://ollama.com/download
# 2. ollama pull llama3        # or: ollama pull mistral
# 3. ollama serve
```

## 2. Get free defect-detection training data (to fine-tune YOLO)

The stock YOLO checkpoint (`yolov8n-seg.pt`) only fires as a placeholder so the
pipeline runs. For real crack/spalling detection, fine-tune on one of these
**free, public** datasets:

| Dataset | Content | Link type |
|---|---|---|
| SDNET2018 | 56,000+ labeled concrete crack images | Utah State Univ, open download |
| METU Crack Dataset | 40,000 crack / no-crack patches | Open, widely mirrored |
| CODEBRIM | Multi-defect: crack, spall, corrosion, efflorescence | Open, research dataset |
| Roboflow Universe | Search "concrete crack detection" / "structural defects" — pre-labeled in YOLO format, free tier | Roboflow Universe |

Fine-tune with Ultralytics:
```bash
yolo segment train data=your_dataset.yaml model=yolov8n-seg.pt epochs=100 imgsz=640
```
Save the resulting `best.pt` as `weights/buildguard_yolo_seg.pt`.

## 3. Run the API
```bash
uvicorn main:app --reload --port 8000
```

## 4. Test it
```bash
curl -X POST "http://localhost:8000/inspect" \
     -F "file=@sample_crack.jpg" \
     -F "altitude_m=15" -F "focal_length_mm=8.8" \
     -F "sensor_width_mm=13.2"
```
For handheld phone photos (no drone altitude), skip `altitude_m` and pass
`known_reference_mm_per_pixel` calibrated from a reference marker in-frame instead.

## What's included vs. what's a stub (be transparent for your project report)
- ✅ Real, runnable YOLO segmentation pipeline (swap in fine-tuned weights)
- ✅ Real OpenCV/skimage measurement math (GSD, skeletonization, IS 456 check)
- ✅ Real RAG: FAISS + free local LLM, sample IS 456/13920/NBC clauses included
- ⚠️ `sample_code_clauses.json` has only 5 illustrative clauses — expand with
  the full IS 456 / IS 13920 / NBC 2016 text (public documents) for production
- ⚠️ 3D Gaussian Splat / photogrammetry (COLMAP/OpenSfM), thermal fusion,
  blockchain audit vault, and dashboards from the full pitch are **not** in
  this MVP — this covers the core CV+measurement+compliance loop only

## Extending next
- Swap FAISS for PostGIS-backed spatial defect store (Digital Twin hierarchy)
- Add a `progression.py` for temporal crack-growth tracking (Stage: predictive time-to-criticality)
- Add CPWD Schedule-of-Rates lookup table → auto BOQ costing
