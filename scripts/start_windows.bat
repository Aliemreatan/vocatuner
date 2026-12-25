@echo off
REM VocaTuner Native Windows 10/11 Launcher (CMD wrapper)
powershell -ExecutionPolicy Bypass -File "%~dp0start_windows.ps1" %*
pause
