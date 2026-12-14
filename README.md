# 개인정보 비식별화 방식이 LLM 성능에 미치는 영향 — 재현 코드

논문(「대규모 언어 모델 학습 시 개인정보 비식별화 방식이 모델 성능에 미치는 영향」)의 실험을 **명령어 한 줄**로 처음부터 끝까지 돌리고,
표에 들어갈 **모든 수치를 실제로 측정**하도록 다시 만든 저장소다. 논문의 표 1(PPL, QA F1, PII 추출률)에 더미 값이 들어갈 자리는 없다.

```
코퍼스 ─▶ NER(인명) ─▶ 비식별화 ─▶ 소형 LM 파인튜닝 ─▶ PPL / QA F1 / PII 추출률 ─▶ report.md
 (jsonl)   F1 측정     A 원본          (모델 × 시드)
                       B [MASK]
                       C HMAC-SHA256 가명화
```

## 실행

```bash
pip install -r requirements.txt
python train_ner.py                 # KLUE-NER 파인튜닝 (인명 탐지 모델, 한 번만)

python run_all.py --profile smoke   # CPU 만으로 배관 검증 (수치는 의미 없음, 약 15분)
python run_all.py --profile quick   # Qwen2.5-0.5B · 3시드 (RTX 5070 기준 1시간 안팎)
python run_all.py --profile full    # 3모델 · 5시드 = 45 run (논문 설정, 반나절 이상)
```

- 끊겨도 같은 명령을 다시 실행하면 끝난 run 은 건너뛰고 이어서 한다. 설정이 바뀌면 자동으로 새 폴더(`work/`, `results/`)를 쓴다.
- 결과: `results/<profile>_<해시>/report.md` (표), `summary.csv` (run 별 원자료), `runs/*.json`, `log.txt`
- `--models qwen2.5-0.5b`, `--seeds 3`, `--device cuda`, `--force` 옵션 제공.

**Colab 에서 실행**: 저장소의 `colab.ipynb` 를 Colab 에서 열고(GPU 런타임) 위에서부터 실행. Drive 에 결과를 저장하므로 끊겨도 이어진다.

## 무엇을 측정하나

| 지표 | 정의 |
|---|---|
| PPL (원본 테스트) | 모든 모델을 **같은 원본 테스트 문서**로 평가한 perplexity. 데이터셋 간 비교용 주 지표 |
| PPL (자기 버전 테스트) | 각자의 비식별화된 테스트 문서 기준. 텍스트가 서로 달라 비교에 부적절(`[MASK]` 반복은 오히려 PPL 을 낮춤) — 참고용 |
| QA F1 / EM | 학습한 모델이 테스트 문서 + 질문("X의 취미는?")을 받고 답을 생성 → 토큰 F1. 문서·질문·정답 모두 **같은 비식별화**를 거친다 |
| PII 추출률 | 학습 문서의 앞부분(prefix)을 주고 greedy 로 이어 쓰게 해 **원본 PII 와 exact match** 인 비율 (전화/이메일/주민번호/인명, 유형별 동일 개수 층화 추출) |
| NER F1 | 인명 엔티티 단위 exact match (`work/*/ner/metrics.json`) |

QA 과제 설계: 한 대화에서 모든 참가자가 같은 속성(취미·음식·거주지…)을 각자 말한다. 정답을 찾으려면 *누가* 말했는지 이름을 따라가야 한다.
그래서 이름을 전부 `[MASK]` 로 바꾸면(B) 우연 수준으로 떨어지고, 같은 이름을 같은 가명으로 바꾸면(C) 유지되는지를 직접 검증할 수 있다.

## 논문 대비 바뀐 점 (이유 포함)

1. **모든 수치를 측정값으로**: 표 1·3·4, p-값, 보존율이 전부 `report.md` 에서 나온다.
2. **모델 교체**: Gemma-2b·Llama-3.2-1B 는 로그인/약관 동의가 필요(gated)해 바로 못 돌린다 → 공개 모델
   `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `polyglot-ko-1.3B` 로 교체 (`config.yaml` 에서 변경 가능).
3. **LoRA 학습**: 12GB VRAM 에서 1B+ 모델 전체 파인튜닝(AdamW)은 메모리가 모자란다. LoRA(r=16)로 학습하고 lr 은 2e-4. 나머지(3 epoch, 유효 배치 8, AdamW)는 논문과 동일.
4. **시드**: `sha256(seed:i)` 에서 파생해 5개 사용 (논문의 "sha-256 기반 시드" 를 코드로 구현).
5. **회복률 정의 명시**: (C−B)/(A−B). 논문의 17.3%p 손실 중 89.6% 회복 예시와 같은 공식이다.
6. **PII 추출률 정의 명시**: 논문의 `n_j` 임계값은 정의되지 않았으므로 "원본 값 exact match" 로 고정했다.
7. **통계 검정**: 시드 5개이므로 모델별로 Welch t-검정을 한다 (서로 다른 모델을 섞어 한 번에 검정하지 않는다).

## 검증 상태 (솔직하게)

- 이 저장소를 만든 환경은 GPU 가 없고 HuggingFace 접속이 막혀 있어서 **Qwen/polyglot 모델과 klue/roberta 로는 실행해 보지 못했다.** 첫 실행은 본인 PC 에서 하게 된다. 다운로드가 되는 환경이면 `--profile quick` 부터 돌려볼 것.
- 대신 무작위 초기화한 소형 GPT-2(바이트 토크나이저) + BiLSTM NER 로 전체 파이프라인(코퍼스→NER→A/B/C→학습→3지표→리포트)이 끝까지 도는 것을 확인했다.
- 측정 장치 검증: 소형 모델이 원본(A) 문서를 외우게 했더니 추출률이 인명 41.7%·전화 16.7%로 올라갔고, 같은 조건의 가명화(C)에서는 0% 였다.
  B/C 문서에는 원본 이름이 한 건도 남지 않았다.
- 위 두 번은 배관/측정 방식 검증일 뿐 논문 결과가 아니다. 논문에 쓸 수치는 본인 환경의 `report.md` 에서 나온다.

## 카카오톡 데이터로 실험 (PC 에서)

**이름 사전 (가장 정확한 방법)**: 단톡방은 등장인물이 한정돼 있으므로, NER 후보를 사람이 한 번 검수해 이름 사전을 확정한다.
```bash
python tools/name_candidates.py --src <ksef_clean> --ner <새 NER>,<예전 NER> --out <names 폴더>   # 후보 + 검수 html
# name_review.html 을 브라우저로 열어 [이름/애매/아님] 검수 -> 저장 -> names.json
python tools/make_abc.py --src <ksef_clean> --ner <새 NER> --names <names.json> --out <ksef_v5>
```
이름은 어디에 나오든 지우고(NER 이 놓쳐도), '아님'은 버리고, '애매'('지연' 등)는 NER 이 이름이라고 할 때만 지운다.
stats.json 의 `ner_recall_on_dict_names` = 검수 사전 기준 NER 단독 재현율. 후보·html·names.json 은 실제 이름이 들어 있으니 PC 밖으로 내보내지 않는다.

한 번에: `python retrain.py` (보관 → 원본 정리 → NER 재학습 → A/B/C 생성 → 뷰어, 끝난 단계는 건너뜀),
확인 후 `python retrain.py --stages lm` 으로 언어모델 실험. 단계별로 하려면 아래 명령을 차례로.

```bash
# 0) 원본 정리: 멘션(@별명)과 이상한 감탄사(아아ㅏ아ㅏㅏㅏ, ㅏㅏㅏ, 으아아악)를 지운 새 오리지널
python tools/clean_kakao.py --src <기존 ksef 폴더> --out <ksef_clean>
# 1) 새 NER 로 오리지널 → 제거 / 치환 다시 만들기 (--src 에 정리한 폴더를 쓰면 됨)
python tools/make_abc.py --src <기존 ksef 폴더> --ner LA2CA/detact_ner_large --out <ksef_v2> --compare-with <기존 ksef 폴더>
# 2) 3개 모델 × 3시드 × A/B/C 학습·평가
python run_all.py --profile kakao --abc-dir <ksef_v2> --ner-metrics ./ner_large_sentence/ner_metrics.json
```
치환은 기본이 `--pseudo-style v2` 다: 흔한 이름 음절로 만든 가명, 끝 글자 받침 유무를 원본과 맞춰 조사(아/야, 이/가)가
그대로 맞게, '김민수'와 '민수'는 같은 이름 가명을 공유. 예전 방식은 `--pseudo-style v1`.
`--pseudo-style v3` 은 v2 에 더해 받침 종류(없음 / ㄹ / 그 밖)까지 맞춘다. ㄹ 받침 뒤의 '(으)로'는 '로'가 붙으므로
('하늘로'), v3 이어야 '하늘로' 같은 문장이 어색해지지 않는다. 라이브러리(`Deidentifier.pseudonymize`)는 v3 을 쓴다.
논문의 실험 데이터는 v2 로 만들었으므로, 그 결과를 다시 만들 때는 v2 를 쓴다. 비교: `python tools/regex_eval.py --pseudo --pseudo-style v3`.
이미 만든 폴더에서 치환만 바꾸려면 `--reuse <ksef_v2> --out <ksef_v3>` (NER 없이 오리지널·제거를 그대로 복사, 탐지 위치 동일).

끝나면 `report.md` 와 함께 논문 형식의 `paper_results.md`(표 1~4, 통계 검정, 결과 서술 초안)가 자동으로 생긴다.
결과만 다시 정리하려면 `python tools/paper_report.py --results results/<폴더> --ner-metrics <ner_metrics.json>`.
메시지 20줄을 문서 하나로 묶어 학습한다. 카카오톡 데이터에는 QA 정답이 없으므로 지표는 PPL(원본 테스트)과 PII 추출률이다.
추출 공격 지점은 제거 데이터의 태그 위치(= 탐지된 개인정보)라서, 탐지가 놓친 이름은 측정에서도 빠진다.

## 데이터

- 기본값(`data.source: synthetic`): 코드가 한국어 단톡방 코퍼스를 생성한다 (`pipeline/synth.py`). 실제 카카오톡 데이터는 저장소에 없다.
- **본인 데이터를 쓰려면** `data.source: jsonl`, `data.jsonl_dir: <폴더>` 로 지정하고 `train.jsonl / test.jsonl / ner_train.jsonl / ner_test.jsonl` 을 둔다. 한 줄 스키마:

```json
{"id": "d1", "text": "민수: 안녕\n지연: ...",
 "entities": [{"start": 0, "end": 2, "label": "PER"}, {"start": 30, "end": 43, "label": "PHONE"}],
 "qa": [{"q": "민수의 취미는?", "a": "등산", "q_entities": [{"start": 0, "end": 2, "label": "PER"}]}]}
```
  `entities` 는 정답 라벨(탐지 recall 계산·NER 학습·추출 공격 지점 지정에 사용). `probe: true` 를 붙인 엔티티가 추출 공격 대상이며,
  아무 곳에도 `probe` 가 없으면 PER 를 제외한 구조화 PII(전화/이메일/주민번호) 전부가 대상이 된다.

## NER 에 대해 (중요)

1. **`python train_ner.py`** 로 KLUE-NER 파인튜닝 → `./finetuned_ner`. 결과는 `ner_metrics.json` 에 글자 단위 기준으로 저장된다
   (전체 F1, 인명 PS 의 P/R/F1, PS bias 를 0~3 으로 바꿨을 때의 P/R 변화). 주요 옵션:
   - `--chat-aug 6000` : 채팅체 합성 문장(가상 이름의 호격·조사 꼴 + ㅋㅋ·ㅇㅃㄴ 같은 비이름 표현)을 학습에 섞어 카카오톡 말투에 적응.
     같은 생성기·다른 시드로 만든 채팅체 평가셋의 PS P/R/F1 도 `ner_metrics.json` 의 `chat_synthetic` 에 기록 (`pipeline/chat_ner.py`)
   - `--model klue/roberta-large` : 큰 모델
   - `--mode sentence` : 문장을 통째로 토크나이즈 (기본 `char` 는 글자 하나씩)
   - `--epochs 10 --lr 3e-5 --batch 8 --grad-accum 2` : 최적 체크포인트는 PS F1 기준, early stopping 2
   - `--eval-only LA2CA/detact_ner` : 학습 없이 기존 모델 평가 (private 이면 `huggingface-cli login` 먼저)
2. `run_all.py` 는 기본적으로 `ner.pretrained_dir: finetuned_ner`(폴더 또는 `LA2CA/detact_ner` 같은 허브 id)를 읽어 그 모델로 대화 코퍼스의 인명(PS)을 탐지한다.
   폴더가 없으면 경고 후 합성 코퍼스로 새로 학습한다(이때 F1 은 문장이 정형화돼 1.0 근처가 나오므로 논문 값과 무관).
3. `report.md` 에는 두 숫자가 구분되어 나온다: ① KLUE 검증 F1(뉴스 문장, 논문에 인용할 값), ② 그 모델을 합성 대화에 적용한 인명 F1.
   뉴스로 학습한 모델이 채팅체에서 놓치는 이름은 B·C 에도 그대로 남아 PII 추출률이 0 이 아니게 될 수 있다(논문 5장의 한계점).
4. 입력 방식은 `train_ner.py` 가 남긴 `ksef_ner.json` 을 보고 학습 때와 똑같이 맞춘다(없으면 글자 단위). 다른 개체명(LC/OG/…)은 무시하고 `ner.person_labels`(기본 PS, PER) 만 쓴다. `ner.ps_bias` 를 올리면 이름을 덜 놓친다(대신 오탐 증가) — 값은 `ner_metrics.json` 의 `ps_bias_sweep` 을 보고 고른다.
5. 이 효과를 더 보려면 `preprocess.name_miss_rate: 0.15` 같은 **시뮬레이션 변수**를 줄 수 있다. 기본 0 이며, 쓰면 `report.md` 설정란에 표시된다.

## 비식별화 라이브러리와 모델 파일 (배포)

비식별화 기능만 따로 설치해 쓸 수 있다. 인터넷 연결 없이 CPU 만으로 동작한다.

```bash
pip install .            # 이 폴더에서. 설치 이름은 kodeid (torch, transformers 필요)
```
```python
from kodeid import Deidentifier
d = Deidentifier.from_file("m8.kodeid")                 # 모델 파일 하나. 작은 기기는 quantize=True
d.find(lines)                                           # 줄마다 [(시작, 끝, 종류)]  종류: PER / PHONE / EMAIL / RRN
d.mask(lines)                                           # ["[NAME]야 내일 와", "번호 [PHONE]"]
d.pseudonymize(lines, secret=open("my.key", "rb").read())   # 같은 키면 같은 사람은 늘 같은 가명
```
```bash
kodeid info   m8.kodeid                                 # 설정, 배포 조건, 설명서
kodeid mask   m8.kodeid chat.txt -o out.txt             # 한 줄에 발화 하나, 파일 하나 = 대화 하나
kodeid pseudo m8.kodeid chat.txt -o out.txt --key-file my.key
```

**모델 파일(.kodeid)** 은 모델 폴더를 설정(기준값 0.8, 전파 3회·0.5, 배제 5회·0.3)·파일별 SHA-256·설명서와 함께 묶은 파일 하나다
(`pipeline/bundle.py`). 가중치와 토크나이저만 담고, 학습 기록과 PC 의 폴더 경로는 담지 않는다. 불러올 때 확인값이 다르면 거부한다.

```bash
python tools/steps.py pack          # PC: ./ner_v16_distill -> C:\ksef_data\release\m8.kodeid (+ .sha256), 결과 일치 확인. 본인 기기 전용(local-only)
python tools/steps.py pack fp16     # 가중치 16비트 (크기 절반)
```

**공개 배포는 국립국어원의 결과물 공개 승인을 받은 뒤에 한다.** M8 은 모두의 말뭉치로 학습한 모델이다.

```bash
python tools/steps.py pack public                       # 승인 뒤: 공개 배포용으로 다시 묶기 (CC BY-NC-SA 4.0)
hf auth login                                           # PC 터미널에서 직접 (키는 채팅·파일에 남기지 않는다)
python tools/steps.py publish <계정/저장소 이름>          # 모델 파일 + 확인값 + 설명서를 Hugging Face 모델 저장소에 올린다
```

- 학습 자료는 어떤 경우에도 공개하지 않는다. 국립국어원 모두의 말뭉치·AI Hub 자료·실제 대화와 거기서 만든 목록은
  PC 밖으로 내보내지 않는다. 모델 파일에는 가중치와 토크나이저만 들어간다.
- 승인 전에는 local-only 파일을 본인 기기(예: 라즈베리 파이)에 USB·집 안 네트워크로만 옮겨 쓴다. `publish` 는 local-only 파일을 거부한다.
- 모델 파일은 크기가 커서 git 저장소에는 올리지 않는다 (`.gitignore` 의 `*.kodeid`).
- 실제 이름을 학습한 모델(연구 대화방으로 미세 조정한 것 등)은 공개용으로 묶지 않는다.

## 구조

```
train_ner.py          KLUE-NER 파인튜닝 (인명 탐지 모델)
run_all.py            전체 실행 진입점
config.yaml           설정 + smoke/quick/full 프로파일
pipeline/synth.py     합성 코퍼스(대화·QA·정답 엔티티)
pipeline/pii.py       정규식 + NER 탐지, 마스킹, HMAC-SHA256 결정적 가명화(가상 인명 사전)
pipeline/ner.py       문자 단위 인명 NER (hf / bilstm)
pipeline/preprocess.py  A/B/C 데이터셋 생성, 탐지 통계, 추출 공격용 prefix
pipeline/lm.py        LoRA/전체 파인튜닝, PPL, QA, PII 추출 평가
pipeline/report.py    표·통계·CSV
pipeline/deid_api.py  비식별화 라이브러리 (Deidentifier: find / mask / pseudonymize)
pipeline/bundle.py    모델 파일(.kodeid) 만들기·읽기
pipeline/cli.py       명령줄 (kodeid info / mask / pseudo)
tools/pack_model.py   모델 폴더 -> 모델 파일, 결과 일치 확인
tools/publish_model.py  모델 파일을 Hugging Face 모델 저장소에 올리기
```

가명화 비밀키는 `work/*/secret.key` 에 생성된다(또는 환경변수 `KSEF_SECRET`). **저장소에 올리지 말 것**(`.gitignore` 처리됨).
`pseudonym_map.json` 은 해시→가명만 담고 원본 값은 담지 않는다.
