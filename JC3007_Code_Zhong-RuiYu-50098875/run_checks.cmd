@echo off
rem Runs the three checkers and the word count on the released measurements.
rem Usage: run_checks.cmd ["C:\path\to\python.exe"]   (the interpreter needs numpy)
setlocal
set "PY=%~1"
if "%PY%"=="" set "PY=python"
cd /d "%~dp0newTask"
"%PY%" verify_report.py || exit /b 1
"%PY%" style_check.py report.tex || exit /b 1
"%PY%" check_pointers.py report.tex || exit /b 1
"%PY%" count_words.py report.tex
