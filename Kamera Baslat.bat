@echo off
rem Kamera baslaticisini konsolsuz acar. Sanal ortam bu klasorde, yoksa ust klasorde aranir.
setlocal
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%~dp0..\.venv\Scripts\pythonw.exe"
start "" "%PYW%" "%~dp0kamera_baslatici.pyw"
