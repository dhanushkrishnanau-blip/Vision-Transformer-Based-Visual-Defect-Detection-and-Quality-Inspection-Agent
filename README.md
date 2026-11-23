# Vision Transformer-Based Visual Defect Detection and Quality Inspection Agent

This capstone project explores industrial visual quality inspection: it learns the appearance of normal products from good images, detects and highlights possible defects, and may later use an AI agent to prepare inspection tickets and reports. The first baseline uses Anomalib's PatchCore model with the bottle category of the MVTec AD dataset; later AI-agent features are not included yet.

## How to set up

Run these commands from the project root in PowerShell. The dataset is not included or downloaded automatically; place the MVTec AD files so that `data\mvtec\bottle` exists before running the baseline.

```powershell
# Create an isolated Python environment for this project.
py -3.13 -m venv .venv

# Activate the environment in this PowerShell window.
.\.venv\Scripts\Activate.ps1

# Install the Python packages listed for the project.
python -m pip install -r requirements.txt

# Train and evaluate the PatchCore baseline.
python detector\baseline_anomalib.py
```

The first package installation may take a while because PyTorch is large. PatchCore can run without a GPU, but training and testing will be slower on CPU.

## PatchCore image upload milestone

The existing DINOv2 detector and demo CSV workflow remain separate from the PatchCore upload workflow.

The PatchCore checkpoint is loaded once by a persistent local inference service:

```text
results/Patchcore/MVTecAD/bottle/v0/weights/lightning/model.ckpt
```

The service is expected to run on `127.0.0.1:8001` from the CUDA environment. It must not be run in the CPU-only `.venv`.

### Start the services on Windows

Terminal 1:

```powershell
cd "E:\GeN AI PRO"
E:\GenAI-CUDA-Test\Scripts\activate.bat
python -m detector.patchcore_service
```

Terminal 2:

```powershell
cd "E:\GeN AI PRO"
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then start the React dashboard in Terminal 3:

```powershell
cd "E:\GeN AI PRO\frontend"
npm run dev
```

### Upload an image

Use the Upload inspection control on the React Inspections page, or send a multipart request:

```powershell
curl.exe -F "file=@E:\GeN AI PRO\data\mvtec\bottle\test\broken_large\000.png" http://127.0.0.1:8000/api/inspections/upload
```

Example response fields:

```json
{
  "inspection_id": 1,
  "filename": "000.png",
  "anomaly_score": 0.9340338706970215,
  "predicted_label": true,
  "decision": "defect",
  "decision_source": "checkpoint_predicted_label",
  "original_url": "/api/images/original/1",
  "heatmap_url": "/api/images/heatmap/1",
  "overlay_url": "/api/images/overlay/1",
  "status": "completed"
}
```

PatchCore's checkpoint-level image threshold is reported when available, but it is not used to replace the checkpoint's predicted label. A separate calibrated threshold must not be assumed from DINOv2 settings.

### Live camera inspection

With the dashboard and PatchCore service running, open **Live Inspection** and allow the browser to use the laptop camera. Start the camera, then start inspection to analyze a reduced frame every two seconds; frames are skipped while an earlier request is still processing. Live frames use `POST /api/live-inspections/frame` and are temporary, so they do not create an inspection or ticket for every preview. Use **Capture and Save Inspection** to send the current frame through the regular upload workflow and create a saved inspection.

### Image storage

- Uploaded originals: `data/mvtec/bottle/inspections/<inspection-id>/`
- PatchCore heatmaps and overlays: `demo_data/heatmaps/inspections/<inspection-id>/`
- Existing DINOv2 outputs remain under `results/output/` and `demo_data/`.

The inference service accepts only image paths under the upload folder. Browser responses contain relative API URLs, not internal filesystem paths.
