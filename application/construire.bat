@echo off
rem Reconstruit Photofacette.exe a partir de Photofacette.cs, avec le compilateur fourni par Windows.
cd /d "%~dp0"
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /warnaserror /optimize /target:winexe /out:..\Photofacette.exe /win32icon:photofacette.ico /win32manifest:photofacette.manifest /resource:logo.png,logo.png /r:System.Windows.Forms.dll /r:System.Drawing.dll Photofacette.cs
if errorlevel 1 (echo Echec) else (echo Photofacette.exe est pret)
