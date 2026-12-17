@echo off
cd /d "%~dp0"

rem Skip Streamlit first-run email prompt (otherwise a fresh machine blocks on it)
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

echo.
echo  ============================================
echo    Engineering QA (RAG) starting...
echo    Browser will open http://localhost:8501
echo    Close this window to stop the service
echo  ============================================
echo.

python -m streamlit run app.py
pause
