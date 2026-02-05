@echo off
echo ============================================================
echo MusicGen Studio - Launching...
echo ============================================================

:: Set environment variables to avoid conflicts
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTORCH_ENABLE_MPS_FALLBACK=1

:: Activate conda environment
call C:\Users\charl\miniconda3\Scripts\activate.bat musicgen

:: Change to app directory
cd /d C:\Claude\Moosack

:: Launch the dashboard
python musicgen_dashboard.py

pause
