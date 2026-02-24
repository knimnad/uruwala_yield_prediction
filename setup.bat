@echo off
echo ======================================
echo  Uruwala Tea Harvest Prediction
echo  Setup Script (GPU-Ready)
echo ======================================
echo.
echo [1/2] Installing Python dependencies...
pip install -r requirements.txt
echo.
echo [2/2] Checking GPU availability...
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>nul
if %errorlevel% neq 0 (
    echo   No NVIDIA GPU detected. XGBoost will run on CPU.
) else (
    echo   GPU detected! XGBoost will auto-use CUDA if available.
)
echo.
echo Done! Open tea_harvest_prediction.ipynb in Jupyter or VS Code.
echo.
pause
