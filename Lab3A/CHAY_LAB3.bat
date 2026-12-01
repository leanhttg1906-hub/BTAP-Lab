@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Lab 3A - Exercise 1: Sentiment Analysis with Hugging Face
echo ============================================================
echo   LAB 3A - Exercise 1: Sentiment Analysis with Hugging Face
echo ============================================================
echo.

set "PY="
python --version >nul 2>nul && set "PY=python"
if not defined PY (
    py -3 --version >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    echo Khong tim thay Python tren may.
    echo Hay mo VS Code, mo terminal tai thu muc nay va go:  python run_lab3.py
    pause
    exit /b 1
)

echo Dung Python: %PY%
%PY% --version
echo.
%PY% run_lab3.py

echo.
echo ============================================================
echo Xong. Ket qua: sentiment_analysis_project\outputs\results_summary.md
echo Log chi tiet : run_lab3.log
echo ============================================================
pause
