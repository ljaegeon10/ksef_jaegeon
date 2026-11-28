@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0.."
rem 새 NER 모델을 우리 채팅방 정답(400줄)에서 이름 사전이 있을 때와 없을 때로 비교한다. 숫자만 출력.
rem   tools\eval_room.bat ner_v11_nikl
rem 비교하는 줄 (정확 P / R / F1)
rem   지금 최종 방식      v2·m4 확률 평균 (기준 0.60) + 사전(엄격)   = C 데이터를 만든 방식
rem   새 모델로 바꾸면    v2·n  확률 평균 (기준 0.60) + 사전(엄격)
rem   사전 없이           v2·n  확률 평균 NER 단독, n NER + 필터      = 처음 보는 대화에서의 모습
if "%1"=="" (
  echo 사용법: tools\eval_room.bat ^<모델 폴더 이름^>   예: tools\eval_room.bat ner_v11_nikl
  goto :eof
)
if not exist "%1\config.json" (
  echo %1 폴더에 모델이 없습니다. 학습이 끝났는지 확인하세요.
  goto :eof
)
python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold\gold.json --split all --names C:\ksef_data\names\names_v3.json --ner v2=./ner_v2_chat,m4=./ner_v5_mix2,n=./%1 --avg v2+m4,v2+n --avg-thresh 0.6 > eval_room_%1.log 2>&1
type eval_room_%1.log
