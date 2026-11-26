@echo off
cd /d "%~dp0"
python -m streamlit run app_final_v11_4_6_ultrafast_navigation.py --server.port 8522 --server.headless true
pause
