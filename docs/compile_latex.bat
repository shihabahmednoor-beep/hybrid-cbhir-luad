@echo off
echo ========================================
echo Compiling LaTeX Architecture Diagrams
echo ========================================
echo.

REM Check if pdflatex is available
where pdflatex >nul 2>&1
if errorlevel 1 (
    echo ERROR: pdflatex not found!
    echo Please install MiKTeX or TeX Live:
    echo   - MiKTeX: https://miktex.org/download
    echo   - TeX Live: https://tug.org/texlive/
    pause
    exit /b 1
)

echo Compiling architecture_diagram.tex...
pdflatex -interaction=nonstopmode architecture_diagram.tex

echo.
echo Compiling architecture_simple.tex...
pdflatex -interaction=nonstopmode architecture_simple.tex

echo.
echo ========================================
echo Done! PDF files created:
echo   - architecture_diagram.pdf
echo   - architecture_simple.pdf
echo ========================================
pause
