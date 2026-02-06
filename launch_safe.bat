@echo off
echo ============================================================
echo MusicGen Studio - SAFE MODE (Small Model)
echo ============================================================
echo.
echo This will show ALL logging output.
echo If anything looks wrong, press Ctrl+C to stop immediately.
echo.
echo Press any key to start...
pause > nul

:: Set environment variables
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

:: Activate conda environment
call C:\Users\charl\miniconda3\Scripts\activate.bat musicgen

:: Change to app directory
cd /d C:\Claude\Moosack

:: Show GPU status before starting
echo.
echo Checking GPU before start...
python -c "import torch; m=torch.cuda.memory_allocated()/1024**3; t=torch.cuda.get_device_properties(0).total_memory/1024**3; print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'VRAM: {m:.1f}GB used / {t:.1f}GB total')"
echo.

:: Launch with unbuffered output so we see everything immediately
echo Starting dashboard...
echo.
python -u musicgen_dashboard.py

echo.
echo Server stopped.
pause
