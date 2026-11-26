@echo off
chcp 65001 > nul
rem 고른 설정 하나로 LLM 검증을 한 번 잰다 (명령이 길어 채팅에서 잘리지 않게 파일로 둠).
rem   tools\verify_pick.bat dev    우리 카톡 400줄 (확인용)
rem   tools\verify_pick.bat test   새 평가 세트 gold2 (한 번만)
rem   tools\verify_pick.bat ext    공개 대화 (한 번만)
rem 설정: v2·r 확률 평균 0.40 후보 + LLM 검증 · base 질문 · 앞 문맥 2줄 · 검증 기준 0.1 · NER 확신 0.8 이상은 유지
set OPTS=--ner v2=./ner_v2_chat,r=./ner_v7_chatreal --avg v2+r --avg-thresh 0.4 --verify Qwen/Qwen2.5-7B-Instruct --verify-4bit --verify-cands 평균 --verify-style base --verify-context 2 --verify-thresh 0.1 --verify-keep 0.8
if "%1"=="dev" (
  python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold\gold.json --split all %OPTS% > eval_verify_pick_dev.log 2>&1
  type eval_verify_pick_dev.log
) else if "%1"=="test" (
  python tools/eval_gold.py --src C:\ksef_data\ksef_clean --gold C:\ksef_data\gold2\gold.json --split test %OPTS% > eval_verify_pick_test.log 2>&1
  type eval_verify_pick_test.log
) else if "%1"=="ext" (
  python tools/eval_gold.py --src C:\ksef_data\ext_kakao --gold C:\ksef_data\ext_gold\gold.json --split all %OPTS% > eval_verify_pick_ext.log 2>&1
  type eval_verify_pick_ext.log
) else (
  echo 사용법: tools\verify_pick.bat dev ^| test ^| ext
)
