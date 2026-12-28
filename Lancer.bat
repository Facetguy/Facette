@echo off
title Facette
cd /d "%~dp0"
echo Starting... your browser will open by itself. / Demarrage... le navigateur va s'ouvrir tout seul.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py"
pause
