@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\web-ui.ps1" -OpenBrowser
if errorlevel 1 pause
