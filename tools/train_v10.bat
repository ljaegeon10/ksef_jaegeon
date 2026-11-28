@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0.."
rem ner_v10_randname: r(ner_v7_chatreal) 과 똑같은 데이터에서 '성 없는 한국 이름'의 절반만 무작위 2글자 이름으로 바꾼 것.
rem 검토 결과 r 의 진짜 놓침 25개 중 16개가 2글자 이름이라, 모델이 실제 이름 목록에 기대지 않고 문맥으로 잡게 하려는 실험.
rem   tools\train_v10.bat prep    학습 데이터 만들기 (먼저 처음 데이터가 똑같이 다시 만들어지는지 확인)
rem   tools\train_v10.bat train   학습 (카톡 데이터는 들어가지 않음)
rem   tools\train_v10.bat eval    우리 카톡 400줄에서 비교 (새 평가 세트와 공개 대화는 재지 않음)
set CB=C:\ksef_data\chat_corpora\ChatbotData.csv
set SM=C:\ksef_data\chat_corpora\smilestyle_dataset.tsv
set EX=C:\ksef_data\extra_ner
if "%1"=="prep" (
  python tools/chat_corpus_ner.py --chatbot %CB% --smile %SM% --ner ./ner_v2_chat --inject legacy --out %EX%\chat_real_check.jsonl
  fc /b %EX%\chat_real_check.jsonl %EX%\chat_real.jsonl > nul && echo [확인] 처음 데이터와 똑같이 다시 만들어짐 || echo [확인] 처음 데이터와 다름 - 여기서 멈추고 알려 줘
  python tools/chat_corpus_ner.py --chatbot %CB% --smile %SM% --ner ./ner_v2_chat --inject legacy --random-names 0.5 --out %EX%\chat_real_rand.jsonl
) else if "%1"=="train" (
  echo 시작 %date% %time% > train_v10.log
  python train_ner.py --model klue/roberta-large --mode sentence --epochs 5 --grad-accum 2 --chat-aug 6000 --contrast 3000 --extra-ner %EX%\chat_real_rand.jsonl --output ./ner_v10_randname >> train_v10.log 2>&1
  echo 끝 %date% %time% >> train_v10.log
  python tools/cleanup_models.py --checkpoints --yes >> train_v10.log 2>&1
  python -c "import re;[print(l.rstrip()) for l in open('train_v10.log',encoding='utf-8',errors='replace').read().replace(chr(13),chr(10)).split(chr(10)) if re.search('시작|끝|정밀도=|train_runtime|KLUE|PS|Error|error|지웠|저장',l) and 'it/s' not in l]"
) else if "%1"=="eval" (
  python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold\gold.json --split all --ner v2=./ner_v2_chat,r=./ner_v7_chatreal,n=./ner_v10_randname --avg v2+n --avg-thresh 0.4,0.5,0.6 --breakdown > eval_v10_dev.log 2>&1
  type eval_v10_dev.log
) else (
  echo 사용법: tools\train_v10.bat prep ^| train ^| eval
)
