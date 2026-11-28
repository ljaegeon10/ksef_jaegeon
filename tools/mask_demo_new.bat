@echo off
chcp 65001 > nul
cd /d "%~dp0.."
rem 새 NER 모델로 확인 화면을 연다 (이 PC 브라우저에서만). 더블클릭하거나: tools\mask_demo_new.bat ner_v11_nikl
rem 칸: final = 이름 사전 + v2·새 모델 평균 / nodict = 사전 없이 v2·새 모델 평균 / b = 새 모델 + 사전
set M=%1
if "%M%"=="" set M=ner_v11_nikl
if not exist "%M%\config.json" (
  echo %M% 폴더에 모델이 없습니다. 학습이 끝났는지 확인하세요.
  pause
  goto :eof
)
python tools\mask_demo.py --names C:\ksef_data\names\names_v3.json --a-ner ./ner_v2_chat --b-ner ./%M% --columns final,nodict,b --open
pause
