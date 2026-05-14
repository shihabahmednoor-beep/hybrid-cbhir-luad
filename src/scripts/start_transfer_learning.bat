@echo off
chcp 65001 >nul
echo ================================================
echo Transfer Learning with Domain Generalization
echo نقل التعلم مع تحليل تعميم المجال
echo ================================================
echo.

REM Activate virtual environment if exists
if exist "..\venv\Scripts\activate.bat" (
    call ..\venv\Scripts\activate.bat
)

REM Check for GPU
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
echo.

REM Set default paths
set DATA_DIR=..\data
set OUTPUT_DIR=..\output\transfer_learning

REM Run transfer learning
echo Starting Transfer Learning Training...
echo.

python run_transfer_learning.py ^
    --data_dir %DATA_DIR% ^
    --output_dir %OUTPUT_DIR% ^
    --num_classes 5 ^
    --batch_size 16 ^
    --epochs 50 ^
    --lr 0.0001 ^
    --dataset_ratios 0.1,0.25,0.5,0.75,1.0

echo.
echo ================================================
echo Training Complete!
echo اكتمل التدريب!
echo ================================================
pause
