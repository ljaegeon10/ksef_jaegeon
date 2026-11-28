@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0.."
rem ner_v11_nikl: r(ner_v7_chatreal) 과 같은 설정 + 국립국어원 개체명 분석 말뭉치 2020 중 무작위 10만 문장 (사람 이름 포함).
rem 말뭉치와 이 모델은 PC 밖으로 내보내지 않는다 (이용 약관: 논문의 성능 수치로만 사용).
rem   tools\train_v11.bat inspect  말뭉치 구조를 숫자로만 보기
rem   tools\train_v11.bat prep     학습용으로 바꾸기
rem   tools\train_v11.bat train    학습 (카톡 데이터는 들어가지 않음)
rem   tools\train_v11.bat eval     우리 카톡 400줄에서 비교 (새 평가 세트와 공개 대화는 재지 않음)
set NIKL=C:\ksef_data\nikl_ne2020
set EX=C:\ksef_data\extra_ner
if "%1"=="inspect" (
  python tools/nikl_inspect.py %NIKL%
) else if "%1"=="prep" (
  python tools/ner_import.py --format nikl --src %NIKL% --out %EX%\nikl2020.jsonl
) else if "%1"=="train" (
  echo 시작 %date% %time% > train_v11.log
  python train_ner.py --model klue/roberta-large --mode sentence --epochs 5 --grad-accum 2 --chat-aug 6000 --contrast 3000 --extra-ner %EX%\chat_real.jsonl,%EX%\nikl2020.jsonl --extra-max 100000 --output ./ner_v11_nikl >> train_v11.log 2>&1
  echo 끝 %date% %time% >> train_v11.log
  python tools/cleanup_models.py --checkpoints --yes >> train_v11.log 2>&1
  python -c "import re;[print(l.rstrip()) for l in open('train_v11.log',encoding='utf-8',errors='replace').read().replace(chr(13),chr(10)).split(chr(10)) if re.search('시작|끝|정밀도=|train_runtime|KLUE|PS|extra|Error|error|지웠|저장',l) and 'it/s' not in l]"
) else if "%1"=="eval" (
  python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold\gold.json --split all --ner v2=./ner_v2_chat,r=./ner_v7_chatreal,n=./ner_v11_nikl --avg v2+n --avg-thresh 0.4,0.5,0.6 --breakdown > eval_v11_dev.log 2>&1
  type eval_v11_dev.log
) else (
  echo 사용법: tools\train_v11.bat inspect ^| prep ^| train ^| eval
)
