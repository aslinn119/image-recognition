@echo off
cd /d "%~dp0"
python -m streamlit run scripts/defense_app.py --server.address 127.0.0.1 --server.port 8518 --browser.gatherUsageStats false --theme.base light --theme.primaryColor "#06478e"
if errorlevel 1 pause
