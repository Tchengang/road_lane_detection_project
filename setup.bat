@echo off
echo ========================================
echo Lane Detection Project Setup
echo ========================================
echo.

echo Creating directory structure...
mkdir data\images\train 2>nul
mkdir data\images\val 2>nul
mkdir data\images\test 2>nul
mkdir data\masks\train 2>nul
mkdir data\masks\val 2>nul
mkdir data\masks\test 2>nul
mkdir models 2>nul
mkdir src 2>nul
mkdir notebooks 2>nul
mkdir videos\input 2>nul
mkdir videos\output 2>nul
mkdir results 2>nul

echo Creating __init__.py...
type nul > src\__init__.py

echo.
echo Directory structure created successfully!
echo.
echo Next steps:
echo 1. Place your Python files in the correct locations
echo 2. Add your dataset to data\images and data\masks
echo 3. Run: pip install -r requirements.txt
echo 4. Run: python main.py
echo.
pause