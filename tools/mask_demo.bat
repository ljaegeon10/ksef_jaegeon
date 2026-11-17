@echo off
rem 최종 비식별화 모델 확인 화면 (이 PC 브라우저에서만 열림). 더블클릭으로 실행.
cd /d "%~dp0.."
python tools\mask_demo.py --names C:\ksef_data\names\names_v2.json --a-ner ./ner_v2_chat --b-ner ./ner_v5_mix2 --columns final,nodict --open
pause
