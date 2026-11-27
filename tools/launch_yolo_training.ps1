# Phase L9.2 — YOLOv8n training launcher with persistent log
# Run from the GeN AI PRO project root in its own PowerShell window.
# Output tees to both console and log file so a Claude Code crash won't kill it.

$ErrorActionPreference = "Stop"
$ProjectRoot = "e:\GeN AI PRO"
$CudaPython  = "E:\GenAI-CUDA-Test\Scripts\python.exe"
$Script      = "$ProjectRoot\tools\train_v5_yolo.py"
$LogFile     = "$ProjectRoot\results\yolo_v5\training_log.txt"

New-Item -ItemType Directory -Force -Path "$ProjectRoot\results\yolo_v5" | Out-Null

$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"[$timestamp] Starting YOLOv8n training (Phase L9.2)" | Tee-Object -FilePath $LogFile -Append

& $CudaPython -I $Script 2>&1 | Tee-Object -FilePath $LogFile -Append

$exitCode = $LASTEXITCODE
$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"[$timestamp] Training finished with exit code $exitCode" | Tee-Object -FilePath $LogFile -Append
