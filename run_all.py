#!/usr/bin/env python3
"""전체 실험을 한 번에 실행: 코퍼스 -> NER -> 비식별화(A/B/C) -> 학습/평가 -> 리포트.

  python run_all.py --profile smoke    # 다운로드·GPU 없이 배관 검증 (수치는 의미 없음)
  python run_all.py --profile quick    # 1개 모델 · 3시드
  python run_all.py --profile full     # 3개 모델 · 5시드 (논문 설정)

중간에 끊겨도 같은 명령을 다시 실행하면 끝난 run 은 건너뛰고 이어서 진행한다.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys

import torch
import yaml

from pipeline import abc, lm, ner as nermod, preprocess, report, synth


def deep_update(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v
    return a


def fp(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def derive_seeds(base, n):
    return [int(hashlib.sha256(f"{base}:{i}".encode()).hexdigest()[:8], 16) % 2**31 for i in range(n)]


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--profile", default="quick")
    ap.add_argument("--models", help="쉼표로 구분한 모델 id (config 의 일부만 실행)")
    ap.add_argument("--seeds", type=int, help="시드 수 덮어쓰기")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="이 설정의 중간 산출물/결과를 지우고 처음부터")
    ap.add_argument("--abc-dir", help="오리지널/제거/치환 폴더 경로 (data.source=abc)")
    ap.add_argument("--general-eval", default=None,
                    help="일반 문장 평가 세트, 이름=경로 를 쉼표로 (tools/make_general_eval.py 출력, 예: klue=...\\klue.jsonl,ext=...\\ext.jsonl)")
    ap.add_argument("--missed-gold", default=None,
                    help="tools/missed_label.py 로 만든 gold_train.json: 탐지기가 놓친 이름도 추출 공격 지점으로 넣는다 (data.source=abc)")
    ap.add_argument("--datasets", default="ABC", help="학습할 데이터셋 (예: A = 원본만, 학습량 정하기용 예비 실험)")
    ap.add_argument("--epochs", type=int, help="lm.epochs 덮어쓰기")
    ap.add_argument("--lr", type=float, help="lm.lr 덮어쓰기")
    ap.add_argument("--save-models", action="store_true",
                    help="학습한 모델(LoRA 어댑터)을 결과 폴더 models/ 에 저장 -> tools/chat_lm.py 로 직접 대화. 원본(A) 모델은 개인정보를 외우고 있으니 PC 밖으로 내보내지 말 것")
    ap.add_argument("--micro-batch", type=int,
                    help="GPU 에 한 번에 올리는 문서 수 (유효 배치 크기는 그대로라 결과 폴더도 그대로). 메모리 부족·느려짐 시 2 또는 1")
    ap.add_argument("--ner-metrics", help="train_ner.py 의 ner_metrics.json (리포트 표시용)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    deep_update(cfg, cfg.pop("profiles").get(a.profile) or {})
    if a.models:
        keep = set(a.models.split(","))
        cfg["lm"]["models"] = [m for m in cfg["lm"]["models"] if m["id"] in keep]
    if a.seeds:
        cfg["lm"]["n_seeds"] = a.seeds
    if a.epochs:
        cfg["lm"]["epochs"] = a.epochs
    if a.lr:
        cfg["lm"]["lr"] = a.lr
    cfg["datasets"] = [d for d in a.datasets.upper() if d in "ABC"]
    if a.abc_dir:
        cfg["data"]["source"], cfg["data"]["abc_dir"] = "abc", a.abc_dir
    if a.ner_metrics:
        cfg["data"]["ner_metrics"] = a.ner_metrics
    if a.missed_gold:
        cfg["data"]["missed_gold"] = a.missed_gold
    if a.general_eval:
        cfg["data"]["general_eval"] = dict(x.split("=", 1) for x in a.general_eval.split(",") if "=" in x)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    data_fp = fp([cfg["seed"], cfg["data"], cfg["ner"], cfg["preprocess"]])
    lm_cfg = {k: v for k, v in cfg["lm"].items() if k not in ("models", "n_seeds")}
    work = os.path.join(cfg["work_root"], f"{a.profile}_{data_fp}")
    out = os.path.join(cfg["results_root"], f"{a.profile}_{fp([data_fp, lm_cfg])}")
    if a.micro_batch:  # 기울기 누적이라 학습 결과는 같다: 결과 폴더(지문)에 넣지 않는다
        cfg["lm"]["micro_batch_size"] = a.micro_batch
    cfg["save_models"] = a.save_models  # 결과에 영향 없음: 지문에 넣지 않는다
    if a.force:
        shutil.rmtree(work, ignore_errors=True), shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    os.makedirs(work, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True), logf.write(s + "\n"), logf.flush()

    log(f"=== profile={a.profile} device={device}\n    work={work}\n    results={out}")
    if device == "cpu" and a.profile != "smoke":
        log("!! GPU 가 없습니다. smoke 외 프로파일은 CPU 에서 매우 오래 걸립니다.")

    if cfg["data"]["source"] == "abc":  # 이미 만든 오리지널/제거/치환으로 바로 실험 (tools/make_abc.py 출력)
        paths, st = abc.build(cfg["data"]["abc_dir"], os.path.join(work, "datasets"),
                              cfg["data"].get("lines_per_doc", 20), cfg["preprocess"].get("probe_ctx_chars", 400), log,
                              missed_gold=cfg["data"].get("missed_gold"))
        if cfg["data"].get("general_eval"):
            paths["general"] = cfg["data"]["general_eval"]
        n_docs = {s: sum(1 for l in open(paths["A"], encoding="utf-8") if f'"split": "{s}"' in l) for s in ("train", "test")}
        ner_m = {"f1": 0, "precision": 0, "recall": 0, "n_entities": 0}
        kv = cfg["data"].get("ner_metrics")  # train_ner.py 가 만든 ner_metrics.json (있으면 리포트에 표시)
        if kv and os.path.exists(kv):
            ner_m["klue_validation"] = json.load(open(kv))
        run_experiments(cfg, paths, out, device, log, a.profile, ner_m, {}, n_docs["train"], n_docs["test"])
        return

    # 1) 코퍼스
    cdir = os.path.join(work, "corpus")
    if not os.path.exists(os.path.join(cdir, "test.jsonl")):
        os.makedirs(cdir, exist_ok=True)
        if cfg["data"]["source"] == "jsonl":
            for n in ("train", "test", "ner_train", "ner_test"):  # ner_* 는 선택 (사전 학습 NER 을 쓸 때)
                f = os.path.join(cfg["data"]["jsonl_dir"], f"{n}.jsonl")
                if os.path.exists(f):
                    shutil.copy(f, os.path.join(cdir, f"{n}.jsonl"))
                else:
                    open(os.path.join(cdir, f"{n}.jsonl"), "w").close()
        else:
            tr, te = synth.make_corpus(cfg["data"], cfg["seed"])
            ntr, nte = synth.make_ner_corpora(cfg["data"], cfg["seed"])
            for n, rows in (("train", tr), ("test", te), ("ner_train", ntr), ("ner_test", nte)):
                write_jsonl(os.path.join(cdir, f"{n}.jsonl"), rows)
        log("[코퍼스] 생성 완료")
    train, test, ner_tr, ner_te = (read_jsonl(os.path.join(cdir, f"{n}.jsonl")) for n in ("train", "test", "ner_train", "ner_test"))

    # 2) NER (+ 평가)
    tagger, ner_m = nermod.build_ner(cfg["ner"], ner_tr, ner_te, work, device, cfg["seed"], log)

    # 3) 비식별화 A/B/C
    paths = {n: os.path.join(work, "datasets", f"{n}.jsonl") for n in "ABC"}
    stats_p = os.path.join(work, "detection_stats.json")
    if not all(os.path.exists(p) for p in paths.values()) or not os.path.exists(stats_p):
        preprocess.build_datasets(train, test, tagger, cfg["preprocess"], work, cfg["seed"], log)
    det = json.load(open(stats_p))["detection"]
    del tagger

    run_experiments(cfg, paths, out, device, log, a.profile, ner_m, det, len(train), len(test))


def run_experiments(cfg, paths, out, device, log, profile, ner_m, det, n_train, n_test):
    # 4) 학습/평가
    seeds = derive_seeds(cfg["seed"], cfg["lm"]["n_seeds"])
    log(f"[실험] 모델 {[m['id'] for m in cfg['lm']['models']]} × 시드 {seeds} × 데이터셋 {'/'.join(cfg.get('datasets', 'ABC'))} "
        f"(epochs={cfg['lm']['epochs']}, lr={cfg['lm']['lr']})")
    for seed in seeds:
        for mcfg in cfg["lm"]["models"]:
            for ds in cfg.get("datasets", "ABC"):
                rp = os.path.join(out, "runs", f"{mcfg['id']}_{ds}_{seed}.json")
                md = os.path.join(out, "models", f"{mcfg['id']}_{ds}_{seed}") if cfg.get("save_models") else None
                ue = cfg["lm"].get("utility_epoch")
                need = [md] + ([f"{md}_e{ue}"] if ue and ue < int(cfg["lm"]["epochs"]) else []) if md else []
                if os.path.exists(rp) and all(os.path.exists(os.path.join(d, "ksef_lm.json")) for d in need):
                    continue  # 결과가 있으면 건너뜀 (--save-models 인데 모델이 없으면 다시 학습해 저장)
                log(f"[run] model={mcfg['id']} dataset={ds} seed={seed}")
                m = lm.run_one(mcfg, ds, seed, paths, cfg["lm"], device, log, save_dir=md)
                if os.path.exists(rp):  # 모델만 저장하려고 다시 학습한 경우: 처음 측정한 결과를 그대로 둔다
                    log("  기존 결과 파일은 그대로 두고 모델만 저장했습니다")
                    continue
                json.dump(m, open(rp, "w"), indent=1)
                log(f"  -> PPL(원본)={m['ppl_on_original']:.2f} PII추출={m['pii_extraction']:.2f}% ({m['seconds']:.0f}s)")

    info = {"profile": profile, "device": device, "method": cfg["lm"]["method"], "n_seeds": len(seeds),
            "n_train": n_train, "n_test": n_test, "data_source": cfg["data"]["source"],
            "ner": ner_m, "ner_backend": cfg["ner"]["backend"], "detection": det,
            "name_miss_rate": cfg["preprocess"].get("name_miss_rate", 0.0)}
    text = report.make_report(out, info)
    log("\n" + (text or "결과 없음") + f"\n\n리포트: {os.path.join(out, 'report.md')}")
    # 논문용 표·서술 초안 (tools/paper_report.py) 도 함께 만든다
    import subprocess
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "paper_report.py"), "--results", out]
    if cfg["data"].get("ner_metrics"):
        cmd += ["--ner-metrics", cfg["data"]["ner_metrics"]]
    if text and subprocess.run(cmd, capture_output=True).returncode == 0:
        log(f"논문용 정리: {os.path.join(out, 'paper_results.md')}")


if __name__ == "__main__":
    sys.exit(main())
