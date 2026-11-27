@echo off
rem One-click runner for the multi-dataset study (Windows).
rem 1) sets up .venv and packages (GPU build of PyTorch if an NVIDIA GPU is present)
rem 2) starts 4 parallel jobs (UCI HAR, WISDM, MotionSense x2), 4 CPU threads each
rem Progress: logs\*.log. Safe to stop and re-run: finished runs are skipped.
cd /d "%~dp0"
if not exist logs mkdir logs
set LOG=logs\setup.log
echo === setup %date% %time% === >> %LOG%

set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY (
  echo ERROR: Python not found. Install Python 3.10+ from python.org
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv .venv >> %LOG% 2>&1
)
set VPY=%CD%\.venv\Scripts\python.exe
echo Checking packages...
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  "%VPY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
  if errorlevel 1 "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu124 >> %LOG% 2>&1
)
"%VPY%" -m pip install -q -r requirements.txt >> %LOG% 2>&1

echo Starting 4 parallel jobs (minimised windows). Progress is in the logs folder.
start "HAR job 1 - UCI HAR" /min cmd /c ""%VPY%" -u multidataset_study.py --datasets ucihar --threads 4 > logs\job1_ucihar.log 2>&1"
start "HAR job 2 - WISDM" /min cmd /c ""%VPY%" -u multidataset_study.py --datasets wisdm --threads 4 > logs\job2_wisdm.log 2>&1"
start "HAR job 3 - MotionSense 0-4" /min cmd /c ""%VPY%" -u multidataset_study.py --datasets motionsense --repeats 5 --threads 4 > logs\job3_motionsense_a.log 2>&1"
start "HAR job 4 - MotionSense 5-9" /min cmd /c ""%VPY%" -u multidataset_study.py --datasets motionsense --first-repeat 5 --threads 4 > logs\job4_motionsense_b.log 2>&1"
echo Started. Leave the 4 minimised "HAR job" windows open until they close by themselves.
timeout /t 15
