@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   FaceCrop3x4 - Build
echo ============================================
echo.

echo [1/3] Dang don dep ban build cu (bin, obj)...
if exist bin (
    rmdir /s /q bin 2>nul
    if exist bin (
        echo   Canh bao: khong xoa duoc thu muc bin ^(co the dang bi khoa boi file dang mo/dang chay^).
        echo   Hay dong FaceCrop3x4.exe neu dang chay, roi chay lai file .bat nay.
        pause
        exit /b 1
    )
)
if exist obj rmdir /s /q obj 2>nul

echo [2/3] Dang khoi phuc goi NuGet...
dotnet restore
if errorlevel 1 (
    echo.
    echo LOI khi restore goi NuGet. Kiem tra ket noi mang.
    pause
    exit /b 1
)

echo [3/3] Dang build (Release)...
dotnet build -c Release
if errorlevel 1 (
    echo.
    echo ============================================
    echo   BUILD THAT BAI - xem loi chi tiet o tren
    echo ============================================
    pause
    exit /b 1
)

echo.
echo ============================================
echo   BUILD THANH CONG!
echo   File chay: bin\Release\net8.0-windows\FaceCrop3x4.exe
echo ============================================
pause
