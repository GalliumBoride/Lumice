@echo off
setlocal
pushd "%~dp0"
if exist "%~dp0path_flux\viewer.py" (
  python "%~dp0path_flux\viewer.py"
) else (
  python "%~dp0viewer.py"
)
if errorlevel 1 pause
popd
endlocal
