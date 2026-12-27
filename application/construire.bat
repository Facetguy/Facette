@echo off
rem Reconstruit Facette.exe a partir de Facette.cs, avec le compilateur fourni par Windows.
cd /d "%~dp0"
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /warnaserror /optimize /target:winexe /out:..\Facette.exe /win32icon:facette.ico /win32manifest:facette.manifest /resource:logo.png,logo.png /r:System.Windows.Forms.dll /r:System.Drawing.dll Facette.cs
if errorlevel 1 (echo Echec) else (echo Facette.exe est pret)
