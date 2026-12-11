@echo off
setlocal
cd /d "%~dp0"
for %%D in (dataset models src app results tests) do (
    if not exist "%%D" mkdir "%%D"
)
if not exist "dataset\source" mkdir "dataset\source"
echo Project folders are ready.
echo Location: %CD%
pause
