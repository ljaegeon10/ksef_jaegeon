#!/usr/bin/env python3
"""처음부터 다시: 보관 → 원본 정리 → NER 재학습(채팅체 적응) → A/B/C 재생성 → 뷰어 → (확인 후) 언어모델 실험.

  python retrain.py                          # 기본: archive,clean,ner,abc,view 까지 하고 멈춤
  python retrain.py --stages upload          # NER 확인 후: 새 NER 을 Hugging Face 비공개 저장소에 올리기
  python retrain.py --stages lm              # 뷰어 확인 후: 3개 모델 × 3시드 × A/B/C 학습·평가

단계마다 결과 파일이 이미 있으면 건너뛰므로, 중간에 끊겨도 같은 명령을 다시 실행하면 이어서 한다.
진행 기록은 retrain_log.txt 에 남는다. 데이터·secret.key·결과·뷰어 html 은 어디에도 올리지 말 것.

단계
  archive  기존 NER(ner_large_sentence)·데이터(ksef_v2, ksef_v3)·결과(results/kakao_*)를 --archive 폴더로 옮긴다 (삭제 없음)
  clean    tools/clean_kakao.py: 멘션(@별명)·이상한 감탄사 제거 → <data-root>/ksef_clean
  ner      train_ner.py: klue/roberta-large, 문장 입력, KLUE + 채팅체 합성 문장 → ./ner_v2_chat
           예전 NER 도 같은 기준(KLUE 검증 + 채팅체 평가셋)으로 평가해 비교표를 출력
  abc      tools/make_abc.py: 정리된 원본 + 새 NER → <data-root>/ksef_v4 (오리지널/제거/치환, 가명 v2)
  view     tools/view_ner.py: 새 NER 이 찾은 이름을 표시한 ner_view_v4.html (로컬에서만 열어 볼 것)
  upload   새 NER 모델을 Hugging Face 비공개 저장소(--hf-repo)에 올린다 (HF_TOKEN 또는 huggingface-cli login 필요)
  lm       run_all.py --profile kakao: 모델별로 차례대로, 끝나면 paper_results.md
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
ALL = ["archive", "clean", "ner", "abc", "view", "upload", "lm"]
MODELS = ["qwen2.5-0.5b", "polyglot-ko-1.3b", "qwen2.5-1.5b"]

ap = argparse.ArgumentParser()
ap.add_argument("--stages", default="archive,clean,ner,abc,view", help=f"쉼표로 구분: {','.join(ALL)}")
ap.add_argument("--data-root", default=r"C:\ksef_data", help="ksef(원본)·ksef_clean·ksef_v4 가 있는 폴더")
ap.add_argument("--src", default=None, help="원본 폴더 (기본 <data-root>/ksef)")
ap.add_argument("--archive", default=r"C:\ksef_archive\v1", help="기존 결과를 옮겨 둘 폴더")
ap.add_argument("--ner-out", default="./ner_v2_chat")
ap.add_argument("--ner-model", default="klue/roberta-large")
ap.add_argument("--ner-epochs", default="10")
ap.add_argument("--chat-aug", default="6000")
ap.add_argument("--old-ner", default="LA2CA/detact_ner_large", help="비교용 예전 NER")
ap.add_argument("--drop-laughter", action="store_true", help="정리할 때 ㅋㅋ·ㅎㅎ·ㅠㅠ 도 지움")
ap.add_argument("--hf-repo", default="LA2CA/detact_ner_chat")
ap.add_argument("--micro-batch", default="2")
ap.add_argument("--models", default=",".join(MODELS))
a = ap.parse_args()

stages = [s.strip() for s in a.stages.split(",") if s.strip()]
bad = set(stages) - set(ALL)
if bad:
    ap.error(f"모르는 단계: {bad}")
src = a.src or os.path.join(a.data_root, "ksef")
clean_dir = os.path.join(a.data_root, "ksef_clean")
abc_dir = os.path.join(a.data_root, "ksef_v4")
ner_metrics = os.path.join(a.ner_out, "ner_metrics.json")
old_eval = os.path.join(ROOT, "ner_eval_old")
logf = open(os.path.join(ROOT, "retrain_log.txt"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    logf.write(line + "\n"), logf.flush()


def run(*args):
    cmd = [sys.executable, *args]
    log("실행: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        log(f"실패 (exit {r.returncode}). 원인을 고친 뒤 같은 명령을 다시 실행하면 이 단계부터 이어서 합니다.")
        sys.exit(r.returncode)


def done(path, what):
    if os.path.exists(path):
        log(f"건너뜀: {what} (이미 있음: {path})")
        return True
    return False


def archive():
    res = sorted(glob.glob(os.path.join(ROOT, "results", "kakao_*")))
    targets = [(t, os.path.join(a.archive, os.path.basename(t))) for t in
               (os.path.join(ROOT, "ner_large_sentence"), os.path.join(a.data_root, "ksef_v2"),
                os.path.join(a.data_root, "ksef_v3"))]
    targets += [(t, os.path.join(a.archive, "results", os.path.basename(t))) for t in res]
    moved = 0
    for t, dst in targets:
        if not os.path.exists(t):
            continue
        if os.path.exists(dst):
            log(f"보관 폴더에 이미 있어 옮기지 않음: {dst}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(t, dst)
        moved += 1
        log(f"보관: {t} -> {dst}")
    log(f"보관 완료: {moved}개 이동 (삭제한 것 없음)")


def clean():
    if done(os.path.join(clean_dir, "clean_stats.json"), "원본 정리"):
        return
    run("tools/clean_kakao.py", "--src", src, "--out", clean_dir, *(["--drop-laughter"] if a.drop_laughter else []))


def ner():
    if not done(ner_metrics, "NER 학습"):
        run("train_ner.py", "--model", a.ner_model, "--mode", "sentence", "--epochs", a.ner_epochs, "--grad-accum", "2",
            "--chat-aug", a.chat_aug, "--output", a.ner_out)
    old_m = os.path.join(old_eval, "eval_" + a.old_ner.replace("/", "_"), "ner_metrics.json")
    if a.old_ner and not done(old_m, "예전 NER 평가"):
        run("train_ner.py", "--mode", "sentence", "--eval-only", a.old_ner, "--output", old_eval)
    rows = [("예전 " + a.old_ner, old_m), ("새 " + a.ner_out, ner_metrics)]
    log("NER 비교 (KLUE 검증 = 뉴스 문장 / 채팅체 = 합성 평가셋, 새 모델은 같은 생성기로 학습해 낙관적)")
    log(f"{'모델':<40} {'KLUE PS P':>9} {'R':>7} {'F1':>7} {'전체F1':>7} | {'채팅 PS P':>9} {'R':>7} {'F1':>7}")
    for name, p in rows:
        if os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            c = m.get("chat_synthetic", {})
            log(f"{name:<40} {m['PS_precision']:>9.4f} {m['PS_recall']:>7.4f} {m['PS_f1']:>7.4f} {m['f1']:>7.4f} | "
                f"{c.get('PS_precision', float('nan')):>9.4f} {c.get('PS_recall', float('nan')):>7.4f} "
                f"{c.get('PS_f1', float('nan')):>7.4f}")


def abc():
    if done(os.path.join(abc_dir, "stats.json"), "A/B/C 생성"):
        return
    run("tools/make_abc.py", "--src", clean_dir, "--ner", a.ner_out, "--out", abc_dir)


def view():
    out = os.path.join(ROOT, "ner_view_v4.html")
    if done(out, "뷰어"):
        return
    run("tools/view_ner.py", "--orig", clean_dir, "--new", abc_dir, "--out", out)
    log(f"브라우저로 {out} 을 열어 새 NER 결과를 확인하세요 (로컬에서만).")


def upload():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.hf_repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=a.ner_out, repo_id=a.hf_repo, ignore_patterns=["checkpoint-*", "*.pt", "runs/*"])
    log(f"업로드 완료: {a.hf_repo} (비공개). 모델 파일과 ner_metrics.json·ksef_ner.json 만 올림")


def lm():
    for m in [x.strip() for x in a.models.split(",") if x.strip()]:
        run("run_all.py", "--profile", "kakao", "--abc-dir", abc_dir, "--models", m, "--ner-metrics", ner_metrics,
            "--micro-batch", a.micro_batch)
    log("언어모델 실험 완료: results/kakao_*/paper_results.md")


log(f"=== retrain 시작: 단계 {stages}")
for s in ALL:
    if s in stages:
        log(f"--- {s}")
        globals()[s]()
log("=== 끝" + ("" if "lm" in stages else ". 뷰어와 비교표를 확인한 뒤 --stages lm 으로 언어모델 실험을 시작하세요."))
