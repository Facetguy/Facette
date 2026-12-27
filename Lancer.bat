@echo off
title Facette
cd /d "%~dp0"
echo Demarrage... le navigateur va s'ouvrir automatiquement.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py"
pause
