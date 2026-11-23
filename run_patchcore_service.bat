@echo off
cd /d "%~dp0"
call "E:\GenAI-CUDA-Test\Scripts\activate.bat"
python -m detector.patchcore_service
