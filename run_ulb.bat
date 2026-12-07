@echo off
call .venv\Scripts\activate
python src\run_cacs.py --dataset ulb --seed 11 --round 0
pause
