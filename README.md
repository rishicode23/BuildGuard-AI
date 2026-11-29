# BuildGuard AI 🏗️

### AI-Powered Building Inspection and Structural Defect Monitoring

BuildGuard AI is an intelligent building inspection system that uses computer vision and AI to detect structural defects, measure their dimensions, and assist with compliance checks against relevant Indian building standards.

The project combines YOLOv8, OpenCV, FAISS, and locally running LLMs to create an automated inspection workflow without requiring paid API keys.

## Key Features

- **Defect Detection:** Identifies cracks, concrete spalling and exposed reinforcement using YOLOv8 segmentation.
- **Defect Measurement:** Uses OpenCV and scikit-image to estimate crack width and damaged area.
- **Image Calibration:** Supports GSD-based real-world dimension estimation.
- **Compliance Assistance:** Uses FAISS and Ollama to retrieve relevant building code references and generate inspection notes.
- **Local AI Processing:** Supports Llama 3 and Mistral without paid AI APIs.

## System Pipeline

```
Image / Video Upload
        |
        v
YOLOv8 Segmentation
        |
        v
OpenCV + scikit-image
(Defect Measurement)
        |
        v
FAISS + Local LLM
(Compliance Analysis)
        |
        v
FastAPI
        |
        v
JSON Inspection Report
```

## Tech Stack

| Component        | Technology                 |
| ---------------- | -------------------------- |
| Detection        | YOLOv8 Segmentation        |
| Image Processing | OpenCV                     |
| Measurement      | scikit-image               |
| LLM              | Ollama (Llama 3 / Mistral) |
| Retrieval        | FAISS                      |
| Backend          | FastAPI                    |
| Language         | Python                     |

## Installation

Clone the repository:

```
git clone https://github.com/rishicode23/BuildGuard-AI.git
cd BuildGuard-AI
```

Install dependencies:

```
pip install -r requirements.txt
```

Install Ollama from [https://ollama.com/download](https://ollama.com/download) and pull a model:

```
ollama pull llama3
```

Start the application:

```
uvicorn main:app --reload --port 8000
```

## Current Limitations

- The default YOLO checkpoint is not fine-tuned for structural defect detection. Custom training is required for meaningful defect recognition.
- Public datasets such as SDNET2018, METU Crack Dataset, CODEBRIM and Roboflow Universe can be explored for model training.
- The compliance knowledge base currently contains only five illustrative clauses.
- 3D reconstruction, thermal fusion and moisture analysis are not implemented.
- Historical crack progression tracking and predictive maintenance are planned.
- Blockchain-based records and dashboards are outside the current MVP.

AI-generated compliance notes are intended as inspection assistance, not certified structural safety assessments.

## Future Scope

- 3D building reconstruction using COLMAP or OpenSfM.
- Temporal crack monitoring and progression analysis.
- Digital twin integration using PostGIS.
- Predictive maintenance and defect severity tracking.
- Automated repair cost estimation using CPWD Schedule of Rates.

---

**BuildGuard AI | Making building inspections smarter through AI.**
