@echo off
REM ================================================================
REM  Demo: Motion-Aware Edge-Preserving Video Deinterlacing
REM  Double-click to run on the DAVIS "judo" clip, or:
REM     run_demo.bat breakdance
REM  To try YOUR OWN video, drag the video file onto run_demo.bat
REM ================================================================
setlocal
cd /d "%~dp0"
set "DAVIS=%USERPROFILE%\Downloads\DAVIS\JPEGImages\480p"
set "MODEL=models\checkpoints\T_A_l1\best.pt"
if not exist "%MODEL%" set "MODEL=models\checkpoints\A_l1\best.pt"
if not exist "%MODEL%" (
  echo No trained model found in models\checkpoints. Train one first ^(see README^).
  pause & exit /b 1
)
set "INPUT=%~1"
if "%INPUT%"=="" set "INPUT=judo"
if exist "%INPUT%" (
  set "SRC=%INPUT%"
  set "NAME=%~n1"
) else (
  set "SRC=%DAVIS%\%INPUT%"
  set "NAME=%INPUT%"
)
REM If DAVIS is not on this computer, use the sample clip shipped with the code
if not exist "%SRC%" if exist "data\sample\%INPUT%" set "SRC=data\sample\%INPUT%"
if not exist "%SRC%" (
  echo Could not find "%SRC%". Check the DAVIS path at the top of run_demo.bat.
  pause & exit /b 1
)
if not exist outputs\demo mkdir outputs\demo
echo.
echo Input : %SRC%
echo Model : %MODEL%
echo.
echo Step 1/2  Interlacing the video, then deinterlacing it with linear interpolation and with our CNN ...
python scripts\make_result_video.py --checkpoint "%MODEL%" --seq_dirs "%SRC%" --name "Our CNN" --max_frames 60 --out "outputs\demo\%NAME%_comparison.mp4"
if errorlevel 1 ( echo Something went wrong - see the message above. & pause & exit /b 1 )
echo.
echo Step 2/2  Opening the comparison video ...
if exist "outputs\demo\%NAME%_comparison.mp4" (
  start "" "outputs\demo\%NAME%_comparison.mp4"
) else (
  start "" "outputs\demo\%NAME%_comparison.avi"
)
echo.
echo Done. The video is in outputs\demo\
pause
