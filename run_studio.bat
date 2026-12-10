@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\streamlit.exe" (
    echo Starting AI Music Studio...
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    echo Virtual environment not found. Falling back to streamlit on PATH...
    streamlit run app.py
)
pause

