@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo Dang chay FaceCrop3x4 (che do debug, dotnet run)...
echo.

dotnet run
if errorlevel 1 (
    echo.
    echo Chay that bai, xem loi o tren.
    pause
)
