@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0.."
rem ner_v9_psfree: r(ner_v7_chatreal) 과 같은 설정 + 사람 이름이 없는 한국해양대 말뭉치 문장 (이름의 여집합 예시)
rem   tools\train_v9.bat clean   쓰지 않는 모델과 중간 저장본 정리
rem   tools\train_v9.bat prep    이름 없는 문장 뽑기
rem   tools\train_v9.bat train   학습 (카톡 데이터는 들어가지 않음)
rem   tools\train_v9.bat eval    우리 카톡 400줄에서 비교 (새 평가 세트와 공개 대화는 재지 않음)
if "%1"=="clean" (
  python tools/cleanup_models.py --checkpoints --remove ner_v6_contrast,ner_v6_contrast_kmou,ner_v7_chatreal_kmou,ner_v8_recall --yes
) else if "%1"=="prep" (
  python tools/ner_import.py --format kmou_corpus --src "C:\ksef_data\kmou_repo\말뭉치 - 형태소_개체명" --ps-free --out C:\ksef_data\extra_ner\kmou_corpus_psfree.jsonl
) else if "%1"=="train" (
  echo 시작 %date% %time% > train_v9.log
  python train_ner.py --model klue/roberta-large --mode sentence --epochs 5 --grad-accum 2 --chat-aug 6000 --contrast 3000 --extra-ner C:\ksef_data\extra_ner\chat_real.jsonl,C:\ksef_data\extra_ner\kmou_corpus_psfree.jsonl --output ./ner_v9_psfree >> train_v9.log 2>&1
  echo 끝 %date% %time% >> train_v9.log
  python tools/cleanup_models.py --checkpoints --yes >> train_v9.log 2>&1
  python -c "import re;[print(l.rstrip()) for l in open('train_v9.log',encoding='utf-8',errors='replace').read().replace(chr(13),chr(10)).split(chr(10)) if re.search('시작|끝|정밀도=|train_runtime|KLUE|PS|bias|Error|error|지웠|저장',l) and 'it/s' not in l]"
) else if "%1"=="eval" (
  python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold\gold.json --split all --ner v2=./ner_v2_chat,r=./ner_v7_chatreal,n=./ner_v9_psfree --avg v2+n --avg-thresh 0.3,0.4,0.5,0.6 --breakdown > eval_v9_dev.log 2>&1
  type eval_v9_dev.log
) else (
  echo 사용법: tools\train_v9.bat clean ^| prep ^| train ^| eval
)
