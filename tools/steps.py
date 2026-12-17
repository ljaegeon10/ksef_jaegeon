#!/usr/bin/env python3
"""PC 실험 단계를 한 곳에서 실행한다 (윈도우 배치 파일은 이 파일을 부르기만 한다).

  python tools/steps.py v11 train
  python tools/steps.py room ner_v11_nikl

왜 파이썬으로: 한글이 든 배치 파일은 cmd 가 줄을 잘못 읽어 엉뚱한 명령('ain' 등)을 실행하거나, 괄호 블록 안의 %time% 이
블록을 읽을 때 한 번만 채워져 끝 시각이 시작 시각으로 찍혔다. 여기서는 명령과 시각을 파이썬이 직접 다룬다.
각 단계의 화면 출력은 repo 폴더의 <로그 이름>.log 에 저장되고, 학습 단계는 끝나면 요약 줄만 다시 보여 준다.
"""
import datetime
import filecmp
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
D = r"C:\ksef_data"
EX = D + r"\extra_ner"
CB, SM = D + r"\chat_corpora\ChatbotData.csv", D + r"\chat_corpora\smilestyle_dataset.tsv"
NIKL = D + r"\nikl_ne2020"
NAMES = D + r"\names\names_v3.json"
GOLD_DEV = ["--src", D + r"\ksef_clean", "--gold", D + r"\gold\gold.json", "--split", "all"]
TRAIN_BASE = ["train_ner.py", "--model", "klue/roberta-large", "--mode", "sentence", "--epochs", "5", "--grad-accum", "2",
              "--chat-aug", "6000", "--contrast", "3000"]
SUMMARY = re.compile("시작|끝|정밀도=|train_runtime|KLUE|PS|외부|Error|error|지웠|저장")


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _tolerant_stdout():
    """출력을 파일로 돌리면 Windows 는 cp949 로 잡는다. 진행 막대(█) 같은 글자에서 멈추지 않게 '?' 로 바꿔 쓴다."""
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


_tolerant_stdout()


def run(args, log, show=True):
    """명령 하나를 돌려 화면과 로그에 함께 남긴다. -> 종료 코드."""
    cmd = [PY] + args if args[0].endswith(".py") else args
    with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONUTF8="1"), text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line)
            if show:
                sys.stdout.write(line)
        return p.wait()


def train(out, extra, log, extra_max=None, more=None):
    path = os.path.join(ROOT, log + ".log")
    open(path, "w", encoding="utf-8").write(f"시작 {now()}\n")
    args = TRAIN_BASE + ["--extra-ner", ",".join(extra), "--output", "./" + out]
    if extra_max:
        args += ["--extra-max", str(extra_max)]
    if more:
        args += list(more)
    rc = run(args, log, show=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"끝 {now()} (종료 코드 {rc})\n")
    run(["tools/cleanup_models.py", "--checkpoints", "--yes"], log, show=False)
    text = open(path, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    for line in text.split("\n"):
        if SUMMARY.search(line) and "it/s]" not in line and "%|" not in line:
            print(line.rstrip())
    if rc:
        print(f"\n학습이 종료 코드 {rc} 로 끝났습니다. {log}.log 의 마지막 30줄:")
        print("\n".join(text.rstrip().split("\n")[-30:]))
    return rc


def eval_dev(models, log, extra=()):
    open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
    ner = ",".join(f"{k}=./{v}" for k, v in models)
    return run(["tools/eval_gold.py"] + GOLD_DEV + ["--ner", ner] + list(extra), log)


def need(path):
    if not os.path.exists(os.path.join(ROOT, path) if not os.path.isabs(path) else path):
        raise SystemExit(f"{path} 가 없습니다. 앞 단계(학습 등)가 끝났는지 확인하세요.")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    job, step = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    if job == "v10":  # r 과 같은 데이터, 성 없는 한국 이름의 절반만 무작위 2글자 이름
        if step == "prep":
            chk, real = EX + r"\chat_real_check.jsonl", EX + r"\chat_real.jsonl"
            run(["tools/chat_corpus_ner.py", "--chatbot", CB, "--smile", SM, "--ner", "./ner_v2_chat", "--inject", "legacy",
                 "--out", chk], "prep_v10")
            same = filecmp.cmp(chk, real, shallow=False)
            print("[확인] 처음 데이터와 똑같이 다시 만들어짐" if same else "[확인] 처음 데이터와 다름 - 여기서 멈추고 알려 줘")
            if same:
                run(["tools/chat_corpus_ner.py", "--chatbot", CB, "--smile", SM, "--ner", "./ner_v2_chat", "--inject", "legacy",
                     "--random-names", "0.5", "--out", EX + r"\chat_real_rand.jsonl"], "prep_v10")
        elif step == "train":
            need(EX + r"\chat_real_rand.jsonl")
            train("ner_v10_randname", [EX + r"\chat_real_rand.jsonl"], "train_v10")
        elif step == "eval":
            need("ner_v10_randname/config.json")
            eval_dev([("v2", "ner_v2_chat"), ("r", "ner_v7_chatreal"), ("n", "ner_v10_randname")], "eval_v10_dev",
                     ["--avg", "v2+n", "--avg-thresh", "0.4,0.5,0.6", "--breakdown", "--boundary"])
        else:
            raise SystemExit("사용법: steps.py v10 prep|train|eval")
    elif job == "v11":  # r 과 같은 설정 + 국립국어원 2020 말뭉치 10만 문장
        if step == "inspect":
            run(["tools/nikl_inspect.py", NIKL], "inspect_v11")
        elif step == "prep":
            run(["tools/ner_import.py", "--format", "nikl", "--src", NIKL, "--out", EX + r"\nikl2020.jsonl"], "prep_v11")
        elif step == "train":
            need(EX + r"\nikl2020.jsonl")
            train("ner_v11_nikl", [EX + r"\chat_real.jsonl", EX + r"\nikl2020.jsonl"], "train_v11", extra_max=100000)
        elif step == "eval":
            need("ner_v11_nikl/config.json")
            eval_dev([("v2", "ner_v2_chat"), ("r", "ner_v7_chatreal"), ("n", "ner_v11_nikl")], "eval_v11_dev",
                     ["--avg", "v2+n", "--avg-thresh", "0.4,0.5,0.6", "--breakdown", "--boundary"])
        else:
            raise SystemExit("사용법: steps.py v11 inspect|prep|train|eval")
    elif job == "v12":  # v11(국립국어원 10만 문장) + v10 의 무작위 이름 데이터: 재현율(2글자 이름)을 겨냥
        if step == "prep":
            sys.argv[1:3] = ["v10", "prep"]
            return main()
        elif step == "train":
            need(EX + r"\chat_real_rand.jsonl")
            need(EX + r"\nikl2020.jsonl")
            train("ner_v12_nikl_rand", [EX + r"\chat_real_rand.jsonl", EX + r"\nikl2020.jsonl"], "train_v12", extra_max=100000)
        elif step == "eval":
            need("ner_v12_nikl_rand/config.json")
            eval_dev([("r", "ner_v7_chatreal"), ("n11", "ner_v11_nikl"), ("n12", "ner_v12_nikl_rand")], "eval_v12_dev",
                     ["--trim", "A", "--breakdown", "--boundary", "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"])
        else:
            raise SystemExit("사용법: steps.py v12 prep|train|eval")
    elif job == "boost":  # v11 의 F1 을 더 올리는 시도들 (모두 우리 카톡 400줄, 끝말 정리 A, 사전 없음)
        ps50, given = EX + r"\nikl_ps50.jsonl", EX + r"\nikl_ps50_given.jsonl"
        if step == "quick":  # 학습 없이: 판단 기준 옮기기(bias), 모델 확률 평균
            need("ner_v11_nikl/config.json")
            eval_dev([("n11", "ner_v11_nikl")], "eval_boost_sweep",
                     ["--trim", "A", "--sweep", "--bootstrap", "2000", "--bootstrap-ref", "bias +0.0) NER + 필터"])
            models = [("r", "ner_v7_chatreal"), ("n11", "ner_v11_nikl")]
            pairs = ["r+n11"]
            if os.path.exists(os.path.join(ROOT, "ner_v12_nikl_rand", "config.json")):
                models.append(("n12", "ner_v12_nikl_rand"))
                pairs.append("n11+n12")
            eval_dev(models, "eval_boost_avg",
                     ["--trim", "A", "--avg", ",".join(pairs), "--avg-thresh", "0.3,0.4,0.5,0.6", "--breakdown",
                      "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"])
        elif step == "prep":  # 이름이 든 문장을 절반으로 늘린 10만 문장, 그리고 같은 문장에서 성을 절반 뗀 것
            need(EX + r"\nikl2020.jsonl")
            base = ["tools/ner_sample.py", "--src", EX + r"\nikl2020.jsonl", "--n-ps", "50000", "--n-neg", "50000"]
            run(base + ["--out", ps50], "prep_boost")
            run(base + ["--drop-surname", "0.5", "--out", given], "prep_boost")
        elif step == "train-a":
            need(ps50)
            train("ner_v13_ps", [EX + r"\chat_real.jsonl", ps50], "train_v13_ps")
        elif step == "train-b":
            need(given)
            train("ner_v13_given", [EX + r"\chat_real.jsonl", given], "train_v13_given")
        elif step == "eval":
            models = [("n11", "ner_v11_nikl")]
            for lab, folder in (("ps", "ner_v13_ps"), ("given", "ner_v13_given")):
                if os.path.exists(os.path.join(ROOT, folder, "config.json")):
                    models.append((lab, folder))
            if len(models) == 1:
                raise SystemExit("ner_v13_ps / ner_v13_given 이 없습니다. train-a, train-b 를 먼저 돌리세요.")
            eval_dev(models, "eval_boost_v13",
                     ["--trim", "A", "--breakdown", "--boundary", "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"])
        elif step == "avg":  # 정밀도가 높은 n11 과 재현율이 높은 v13 모델의 확률 평균
            need("ner_v13_ps/config.json")
            models = [("n11", "ner_v11_nikl"), ("ps", "ner_v13_ps")]
            pairs = ["n11+ps"]
            if os.path.exists(os.path.join(ROOT, "ner_v13_given", "config.json")):
                models.append(("given", "ner_v13_given"))
                pairs.append("n11+given")
            eval_dev(models, "eval_boost_avg2",
                     ["--trim", "A", "--avg", ",".join(pairs), "--avg-thresh", "0.4,0.5,0.6,0.7", "--breakdown",
                      "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"])
        else:
            raise SystemExit("사용법: steps.py boost quick|prep|train-a|train-b|eval|avg")
    elif job == "public":  # 공개된 한국어 이름·개인정보 탐지 모델과 비교 (우리 카톡 400줄, 끝말 정리 A, 사전 없음)
        hub = ("e5=Prakani-Harness/korean-pii-e5-base,vm=vmaca123/korean-pii-ner-v3,"
               "sk=seungkukim/korean-pii-masking,leo=Leo97/KoELECTRA-small-v3-modu-ner")
        if step == "eval":
            need("ner_v11_nikl/config.json")
            eval_dev([("n11", "ner_v11_nikl")], "eval_public_dev",
                     ["--trim", "A", "--hub-ner", hub, "--breakdown", "--bootstrap", "2000",
                      "--bootstrap-ref", "n11 (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화에서 한 번만 (설정을 고르지 않는 시험)
            need("ner_v11_nikl/config.json")
            log = "eval_public_ext"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all",
                 "--ner", "n11=./ner_v11_nikl", "--trim", "A", "--hub-ner", hub, "--breakdown", "--bootstrap", "2000",
                 "--bootstrap-ref", "n11 (sentence) NER + 필터"], log)
        elif step == "final":  # 최종 설정(M8 = v16 + 후처리 + 대화 안 전파)과 공개 모델 비교, M8 기준 신뢰구간 (공개 대화 P1, P2)
            need("ner_v16_distill/config.json")
            log = "eval_public_final"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            for title, g in (("공개 대화 P1", D + r"\ext_gold\gold.json"), ("공개 대화 P2", D + r"\ext_gold2\gold.json")):
                print(f"\n===== {title} =====", flush=True)
                with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                    f.write(f"\n===== {title} =====\n")
                run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", g, "--split", "all",
                     "--ner", "v16=./ner_v16_distill,n11=./ner_v11_nikl", "--trim", "A", "--join-space", "--hub-ner", hub,
                     "--propagate", "v16", "--prop-count", "3", "--prop-ratio", "0.5",
                     "--bootstrap", "2000", "--bootstrap-ref", "v16 (sentence) + 전파"], log)
        else:
            raise SystemExit("사용법: steps.py public eval|ext|final")
    elif job == "recall":  # 재현율을 더 올리는 시도 (우리 카톡 400줄, 끝말 정리 A, 사전 없음). 기준 모델은 재현율이 높은 ps
        need("ner_v13_ps/config.json")
        lex = D + r"\names\names_generic.json"
        if step == "sweep":  # ps 의 판단 기준을 낮춰 이름을 더 잡게 한다
            eval_dev([("ps", "ner_v13_ps")], "eval_recall_sweep",
                     ["--trim", "A", "--sweep", "--bootstrap", "2000", "--bootstrap-ref", "bias +0.0) NER + 필터"])
        elif step == "union":  # 여러 모델이 찾은 이름을 합친다 + 어느 모델도 못 찾는 이름 수(한계)
            models = [("ps", "ner_v13_ps"), ("n11", "ner_v11_nikl"), ("v2", "ner_v2_chat")]
            eval_dev(models, "eval_recall_union",
                     ["--trim", "A", "--hub-ner", "vm=vmaca123/korean-pii-ner-v3,e5=Prakani-Harness/korean-pii-e5-base",
                      "--union", "ps+n11,ps+v2,ps+vm,ps+e5,ps+n11+v2,ps+v2+vm,ps+n11+v2+vm+e5",
                      "--avg", "ps+v2", "--avg-thresh", "0.3,0.4,0.5", "--breakdown",
                      "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"])
        elif step == "lexicon":  # 공개 말뭉치로 만든 이름 목록으로 놓친 이름을 보탠다
            if not os.path.exists(lex):
                need(EX + r"\nikl2020.jsonl")
                run(["tools/make_generic_names.py", "--nikl", EX + r"\nikl2020.jsonl", "--klue", "--out", lex], "lexicon_build")
            eval_dev([("ps", "ner_v13_ps")], "eval_recall_lexicon",
                     ["--trim", "A", "--lexicon", lex, "--lexicon-model", "ps", "--lexicon-thresh", "0.01,0.02,0.05,0.1,0.2",
                      "--breakdown", "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"])
        elif step == "propagate":  # 대화 안 전파: 모델이 대화 전체에서 자주·일관되게 잡은 이름을 놓친 자리에도 적용
            for lab, folder in (("ps", "ner_v13_ps"), ("n11", "ner_v11_nikl")):
                need(folder + "/config.json")
                eval_dev([(lab, folder)], "eval_recall_propagate_" + lab,
                         ["--trim", "A", "--propagate", lab, "--prop-count", "2,3,5", "--prop-ratio", "0.3,0.5,0.7", "--breakdown",
                          "--bootstrap", "2000", "--bootstrap-ref", f"{lab} (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화에서 한 번만: 400줄에서 고른 전파 설정 (횟수 3+, 비율 0.3+)
            log = "eval_recall_propagate_ext"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            ext = ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"]
            for lab, folder in (("n11", "ner_v11_nikl"), ("ps", "ner_v13_ps")):
                need(folder + "/config.json")
                run(["tools/eval_gold.py"] + ext + ["--ner", f"{lab}=./{folder}", "--trim", "A", "--propagate", lab,
                     "--prop-count", "3", "--prop-ratio", "0.3", "--breakdown",
                     "--bootstrap", "2000", "--bootstrap-ref", f"{lab} (sentence) NER + 필터"], log)
        else:
            raise SystemExit("사용법: steps.py recall sweep|union|lexicon|propagate|ext")
    elif job == "general":  # 정돈된 글(뉴스·판결문·행정 문서·안내문)에서의 성능: 공개 자료 3종, 사전 없음
        pub = D + r"\public_eval"
        hub = ("e5=Prakani-Harness/korean-pii-e5-base,vm=vmaca123/korean-pii-ner-v3,"
               "sk=seungkukim/korean-pii-masking,leo=Leo97/KoELECTRA-small-v3-modu-ner")
        if step == "make":
            run(["tools/make_public_eval.py", "--out", pub], "general_make")
        elif step == "eval":
            need("ner_v11_nikl/config.json")
            models = [("n11", "ner_v11_nikl")] + ([("ps", "ner_v13_ps")] if os.path.exists(os.path.join(ROOT, "ner_v13_ps", "config.json")) else [])
            ner = ",".join(f"{k}=./{v}" for k, v in models)
            log = "eval_general_join"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            for name, title in (("klue", "KLUE 검증 (뉴스·위키 5,000문장)"), ("schift", "문서 벤치마크 (판결문·기사·행정·의료·녹취 473건)"),
                                ("townboy", "합성 문서 (안내문·설문·업무 메시지 995건)")):
                need(os.path.join(pub, name, "gold.json"))
                print(f"\n===== {title} =====", flush=True)
                with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                    f.write(f"\n===== {title} =====\n")
                run(["tools/eval_gold.py", "--src", os.path.join(pub, name), "--gold", os.path.join(pub, name, "gold.json"), "--split", "all",
                     "--ner", ner, "--hub-ner", hub, "--trim", "A", "--join-space", "--bootstrap", "1000", "--bootstrap-ref", "n11 (sentence) NER + 필터"], log)
        else:
            raise SystemExit("사용법: steps.py general make|eval")
    elif job == "nikl-test":  # 국립국어원 말뭉치에서 학습에 안 쓴 문장으로 출처별(SNS·블로그·기사) 평가 세트
        need(EX + r"\nikl2020.jsonl")
        excl = ",".join(x for x in (EX + r"\nikl_ps50.jsonl", EX + r"\nikl_ps50_given.jsonl") if os.path.exists(x))
        run(["tools/make_nikl_test.py", "--src", NIKL, "--jsonl", EX + r"\nikl2020.jsonl", "--exclude-files", excl,
             "--out", D + r"\public_eval"], "nikl_test_make")
    elif job == "final3":  # 최종 시험: 세 종류의 글에서 한 번만. 설정은 모두 미리 정한 것 (결과를 보고 바꾸지 않음)
        log = "eval_final3"
        path = os.path.join(ROOT, log + ".log")
        if os.path.exists(path) and os.path.getsize(path) > 0 and step != "force":
            raise SystemExit(f"{log}.log 가 이미 있습니다. 최종 시험은 한 번만 잽니다 (정말 다시 재려면: steps.py final3 force).")
        pub = D + r"\public_eval"
        gold3 = D + r"\gold3\gold.json"
        for p_ in (gold3, os.path.join(pub, "nikl_sns", "gold.json"), os.path.join(pub, "klue", "gold.json")):
            need(p_)
        for folder in ("ner_v11_nikl", "ner_v13_ps"):
            need(folder + "/config.json")
        hub = ("e5=Prakani-Harness/korean-pii-e5-base,vm=vmaca123/korean-pii-ner-v3,"
               "sk=seungkukim/korean-pii-masking,leo=Leo97/KoELECTRA-small-v3-modu-ner")
        open(path, "w", encoding="utf-8").close()
        jobs = [
            ("[1] 새 카카오톡 대화 (연구 대화방 gold3, 사전 없음)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test", "--ner", "n11=./ner_v11_nikl,ps=./ner_v13_ps",
              "--hub-ner", hub, "--trim", "A", "--breakdown", "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"]),
            ("[1-1] 새 카카오톡 대화 + 대화 안 전파 (n11: 횟수 3+, 비율 0.3+)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test", "--ner", "n11=./ner_v11_nikl", "--trim", "A",
              "--propagate", "n11", "--prop-count", "3", "--prop-ratio", "0.3", "--breakdown",
              "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"]),
            ("[1-2] 새 카카오톡 대화 + 대화 안 전파 (ps: 횟수 3+, 비율 0.5+)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test", "--ner", "ps=./ner_v13_ps", "--trim", "A",
              "--propagate", "ps", "--prop-count", "3", "--prop-ratio", "0.5", "--breakdown",
              "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"]),
            ("[1-4] 새 카카오톡 대화: 검토식 재현율 우선 (ps 제안 → n11 검토 0.02, ps 0.99 이상 통과, + n11)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test", "--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl",
              "--trim", "A", "--cascade", "ps+n11", "--cascade-thresh", "0.02", "--cascade-keep", "0.99",
              "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"]),
            ("[1-5] 새 카카오톡 대화: 검토식 F1 우선 (ps 제안 → n11 검토 0.50)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test", "--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl",
              "--trim", "A", "--cascade", "ps+n11", "--cascade-thresh", "0.5", "--cascade-keep", "off",
              "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"]),
            ("[1-3] 참고: 새 카카오톡 대화 + 연구 대화방 사전 (운영 시나리오, M4 와 사전은 이 줄들을 학습·검수에 썼으므로 부풀려진 값)",
             ["--src", D + r"\ksef_clean", "--gold", gold3, "--split", "test",
              "--ner", "v2=./ner_v2_chat,m4=./ner_v5_mix2,n11=./ner_v11_nikl", "--names", NAMES,
              "--avg", "v2+m4", "--avg-thresh", "0.6", "--trim", "A"]),
        ]
        for kind, title in (("nikl_sns", "[2] 국립국어원 말뭉치 SNS·커뮤니티 글 (학습에 안 쓴 문장)"),
                            ("nikl_blog", "[2-1] 국립국어원 말뭉치 블로그 글"), ("nikl_news", "[2-2] 국립국어원 말뭉치 기사 글")):
            if os.path.exists(os.path.join(pub, kind, "gold.json")):
                base_ = ["--src", os.path.join(pub, kind), "--gold", os.path.join(pub, kind, "gold.json"), "--split", "all",
                         "--ner", "n11=./ner_v11_nikl,ps=./ner_v13_ps", "--trim", "A", "--join-space"]
                jobs.append((title, base_ + ["--hub-ner", hub, "--breakdown", "--bootstrap", "2000", "--bootstrap-ref", "n11 (sentence) NER + 필터"]))
                jobs.append((title + " · 검토식 (0.02 + 통과 0.99 / 0.50)",
                             base_ + ["--cascade", "ps+n11", "--cascade-thresh", "0.02,0.5", "--cascade-keep", "off,0.99"]))
        for name, title in (("klue", "[3] 정돈된 글: KLUE 검증 (뉴스·위키)"), ("schift", "[3-1] 정돈된 글: 문서 벤치마크"),
                            ("townboy", "[3-2] 정돈된 글: 합성 안내문·설문")):
            if os.path.exists(os.path.join(pub, name, "gold.json")):
                jobs.append((title, ["--src", os.path.join(pub, name), "--gold", os.path.join(pub, name, "gold.json"), "--split", "all",
                                     "--ner", "n11=./ner_v11_nikl,ps=./ner_v13_ps", "--hub-ner", hub, "--trim", "A", "--join-space",
                                     "--bootstrap", "1000", "--bootstrap-ref", "n11 (sentence) NER + 필터"]))
        for title, args in jobs:
            print(f"\n===== {title} =====", flush=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py"] + args, log)
    elif job == "precision":  # ps(재현율 높음)가 제안하고 n11(정밀도 높음)이 검토하는 두 모델 검토식
        for folder in ("ner_v13_ps", "ner_v11_nikl"):
            need(folder + "/config.json")
        base = ["--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl", "--trim", "A", "--cascade", "ps+n11"]
        if step == "eval":
            eval_dev([("ps", "ner_v13_ps"), ("n11", "ner_v11_nikl")], "eval_precision_cascade",
                     ["--trim", "A", "--cascade", "ps+n11", "--cascade-thresh", "0.01,0.02,0.05,0.1,0.2,0.3,0.5",
                      "--cascade-keep", "off,0.99,0.95", "--breakdown", "--fp-breakdown",
                      "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화에서 한 번만: 400줄에서 고른 기준값 둘(검토 기준, 유지 기준)
            if len(sys.argv) < 5:
                raise SystemExit("사용법: steps.py precision ext <검토 기준> <유지 기준 또는 off>")
            log = "eval_precision_cascade_ext"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"] + base +
                ["--cascade-thresh", sys.argv[3], "--cascade-keep", sys.argv[4], "--breakdown",
                 "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"], log)
        else:
            raise SystemExit("사용법: steps.py precision eval | ext <검토 기준> <유지 기준>")
    elif job == "combo":  # 장점 합치기: ps 제안 → n11 검토 + 대화 안 전파(ps 목록, n11 목록, 둘 다)
        for folder in ("ner_v13_ps", "ner_v11_nikl"):
            need(folder + "/config.json")
        common = ["--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl", "--trim", "A", "--cascade", "ps+n11",
                  "--prop-spec", "ps:3:0.5,n11:3:0.3", "--prop-onto", "NER + 필터,→"]
        if step == "eval":  # 우리 카톡 400줄에서 고르기
            eval_dev([("ps", "ner_v13_ps"), ("n11", "ner_v11_nikl")], "eval_combo_dev",
                     ["--trim", "A", "--cascade", "ps+n11", "--cascade-thresh", "0.02,0.1,0.3,0.5", "--cascade-keep", "off,0.99",
                      "--prop-spec", "ps:3:0.5,n11:3:0.3", "--prop-onto", "NER + 필터,→", "--breakdown",
                      "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터 + 전파 ps(3+,0.5+)"])
        elif step == "gold3":  # 400줄에서 고른 조합 하나를 새 카톡(gold3)에서 한 번만 (gold3 의 두 번째 사용)
            if len(sys.argv) < 5:
                raise SystemExit("사용법: steps.py combo gold3 <검토 기준> <유지 기준 또는 off>")
            log = "eval_combo_gold3"
            path = os.path.join(ROOT, log + ".log")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(path, "w", encoding="utf-8").close()
            run(["tools/eval_gold.py", "--src", D + r"\ksef_clean", "--gold", D + r"\gold3\gold.json", "--split", "test"] + common +
                ["--cascade-thresh", sys.argv[3], "--cascade-keep", sys.argv[4], "--breakdown",
                 "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터 + 전파 ps(3+,0.5+)"], log)
        else:
            raise SystemExit("사용법: steps.py combo eval | gold3 <검토 기준> <유지 기준>")
    elif job == "baseline":  # '예전' 모델(v2 = M2: KLUE + 합성 채팅 문장)을 새 세트들에서 재어 예전과 지금을 같은 자로 비교
        need("ner_v2_chat/config.json")
        pub = D + r"\public_eval"
        log = "eval_baseline_v2"
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        sets = [("nikl_sns", "국립국어원 SNS"), ("nikl_blog", "국립국어원 블로그"), ("klue", "KLUE 검증"),
                ("schift", "문서 벤치마크"), ("townboy", "합성 안내문·설문")]
        for name, title in sets:
            if not os.path.exists(os.path.join(pub, name, "gold.json")):
                continue
            print(f"\n===== {title} =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py", "--src", os.path.join(pub, name), "--gold", os.path.join(pub, name, "gold.json"), "--split", "all",
                 "--ner", "v2=./ner_v2_chat", "--trim", "A", "--join-space"], log)
    elif job == "recallmax":  # 재현율 최대: ps + v2 합집합 (+ 대화 안 전파). 우리 카톡 400줄과 공개 대화에서
        for folder in ("ner_v13_ps", "ner_v2_chat"):
            need(folder + "/config.json")
        args = ["--ner", "ps=./ner_v13_ps,v2=./ner_v2_chat", "--trim", "A", "--union", "ps+v2",
                "--prop-spec", "ps:3:0.5", "--prop-onto", "ps (sentence) NER + 필터,합집합", "--breakdown",
                "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"]
        log = "eval_recallmax"
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        for title, src in (("우리 카톡 400줄", GOLD_DEV),
                           ("공개 대화 500줄", ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"])):
            print(f"\n===== {title} =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py"] + src + args, log)
    elif job == "finaldata":  # 재현율 우선 최종 설정으로 비식별화 데이터(원본·마스킹·가명 치환)를 만든다
        need("ner_v13_ps/config.json")
        out = D + (r"\ksef_final_max" if step == "max" else r"\ksef_final")
        if os.path.exists(out):
            raise SystemExit(f"{out} 가 이미 있습니다. 덮어쓰지 않습니다 (지우거나 이름을 바꾼 뒤 다시).")
        cmd = ["tools/make_abc.py", "--src", D + r"\ksef_clean", "--ner", "./ner_v13_ps", "--recall-mode", "--prop", "3:0.5", "--out", out]
        if step == "max":
            need("ner_v2_chat/config.json")
            cmd += ["--extra-ner", "./ner_v2_chat"]
        run(cmd, "finaldata" + ("_max" if step == "max" else ""))
    elif job == "unseenprec":  # 처음 보는 대화의 정밀도 올리기 (재현율 0.90 유지): 검토식 + 대화 안 걸러내기
        for folder in ("ner_v13_ps", "ner_v11_nikl"):
            need(folder + "/config.json")
        if step == "eval":  # 우리 카톡 400줄에서 고르기
            eval_dev([("ps", "ner_v13_ps"), ("n11", "ner_v11_nikl")], "eval_unseenprec_dev",
                     ["--trim", "A", "--cascade", "ps+n11", "--cascade-thresh", "0.02,0.1", "--cascade-keep", "0.99",
                      "--drop-spec", "ps:5:0.1,ps:5:0.2,ps:10:0.1,ps:10:0.2,ps:20:0.2", "--drop-onto", "ps (sentence) NER + 필터,→",
                      "--fp-breakdown", "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화에서 한 번만: 400줄에서 고른 설정 하나
            if len(sys.argv) < 5:
                raise SystemExit("사용법: steps.py unseenprec ext <검토 기준 또는 none> <걸러내기 ps:횟수:비율 또는 none>")
            th, dspec = sys.argv[3], sys.argv[4]
            log = "eval_unseenprec_ext"
            path = os.path.join(ROOT, log + ".log")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(path, "w", encoding="utf-8").close()
            args = ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all",
                    "--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl", "--trim", "A", "--fp-breakdown",
                    "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"]
            if th != "none":
                args += ["--cascade", "ps+n11", "--cascade-thresh", th, "--cascade-keep", "0.99"]
            if dspec != "none":
                args += ["--drop-spec", dspec, "--drop-onto", "ps (sentence) NER + 필터,→"]
            run(["tools/eval_gold.py"] + args, log)
        else:
            raise SystemExit("사용법: steps.py unseenprec eval | ext <검토 기준> <걸러내기>")
    elif job == "weighted":  # 정답 세트가 '이름 든 줄'을 일부러 많이 뽑아서 생기는 정밀도 차이를 되돌린 점수 (전체 대화 기준)
        need("ner_v13_ps/config.json")
        log = "eval_weighted"
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        base = ["--ner", "ps=./ner_v13_ps,n11=./ner_v11_nikl", "--trim", "A"]
        jobs = [("우리 카톡 새 400줄 (gold3)", ["--src", D + r"\ksef_clean", "--gold", D + r"\gold3\gold.json", "--split", "test",
                                               "--strata-abc", D + r"\ksef_v7"] + base +
                 ["--prop-spec", "ps:3:0.5", "--prop-onto", "ps (sentence) NER + 필터"])]
        if step:  # 공개 대화 정답을 만들 때 쓴 --abc 폴더를 알면 같이 보정
            jobs.append(("공개 대화 500줄", ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all",
                                          "--strata-abc", step] + base))
        for title, args in jobs:
            print(f"\n===== {title} =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py"] + args, log)
    elif job == "v14":  # 국립국어원 말뭉치 중 SNS(트위터·인스타그램·페이스북·카페·커뮤니티) 문장만으로 다시 학습 (평가 문장 제외)
        kinds = EX + r"\nikl2020_kinds.txt"
        sns = EX + r"\nikl_sns160.jsonl"
        pub = D + r"\public_eval"
        if step == "prep":
            need(EX + r"\nikl2020.jsonl")
            if not os.path.exists(kinds):
                run(["tools/make_nikl_test.py", "--src", NIKL, "--jsonl", EX + r"\nikl2020.jsonl", "--kinds-out", kinds, "--kinds-only"], "prep_v14")
            excl = ",".join(os.path.join(pub, k, "오리지널", "test.jsonl") for k in ("nikl_sns", "nikl_blog")
                            if os.path.exists(os.path.join(pub, k, "오리지널", "test.jsonl")))
            run(["tools/ner_sample.py", "--src", EX + r"\nikl2020.jsonl", "--kinds", kinds, "--only-kind", "sns",
                 "--exclude-texts", excl, "--n-ps", "80000", "--n-neg", "80000", "--out", sns], "prep_v14")
        elif step == "train":
            need(sns)
            train("ner_v14_sns", [EX + r"\chat_real.jsonl", sns], "train_v14")
        elif step == "eval":  # 우리 카톡 400줄: ps 와 비교, v14 가 제안하는 검토식도
            need("ner_v14_sns/config.json")
            eval_dev([("ps", "ner_v13_ps"), ("v14", "ner_v14_sns"), ("n11", "ner_v11_nikl")], "eval_v14_dev",
                     ["--trim", "A", "--cascade", "v14+n11", "--cascade-thresh", "0.02,0.1", "--cascade-keep", "0.99",
                      "--breakdown", "--fp-breakdown", "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화와 국립국어원 SNS·블로그 평가 세트에서 한 번
            need("ner_v14_sns/config.json")
            log = "eval_v14_ext"
            path = os.path.join(ROOT, log + ".log")
            if os.path.exists(path) and os.path.getsize(path) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(path, "w", encoding="utf-8").close()
            base = ["--ner", "ps=./ner_v13_ps,v14=./ner_v14_sns,n11=./ner_v11_nikl", "--trim", "A",
                    "--cascade", "v14+n11", "--cascade-thresh", "0.02", "--cascade-keep", "0.99", "--fp-breakdown",
                    "--bootstrap", "2000", "--bootstrap-ref", "ps (sentence) NER + 필터"]
            sets = [("공개 대화 500줄", ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"])]
            for k, title in (("nikl_sns", "국립국어원 SNS (평가 문장, 학습에서 뺌)"), ("nikl_blog", "국립국어원 블로그")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append((title, ["--src", os.path.join(pub, k), "--gold", os.path.join(pub, k, "gold.json"), "--split", "all"]))
            for title, src in sets:
                print(f"\n===== {title} =====", flush=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(f"\n===== {title} =====\n")
                run(["tools/eval_gold.py"] + src + base, log)
        else:
            raise SystemExit("사용법: steps.py v14 prep|train|eval|ext")
    elif job == "v15":  # 모든 출처(SNS+블로그)에서 이름 든 문장 8만 + 없는 문장 8만: 어떤 글에서든 쓰는 하나의 모델
        pub, fin = D + r"\public_eval", D + r"\public_eval_final"
        mix = EX + r"\nikl_mix160.jsonl"
        tests = [os.path.join(d_, k, "오리지널", "test.jsonl") for d_ in (pub, fin) for k in ("nikl_sns", "nikl_blog")]
        if step == "holdout":  # 최종 확인용 새 평가 세트: 지금까지의 모든 학습 문장과 기존 평가 문장을 빼고 뽑는다 (v15 학습 전에 만들 것)
            need(EX + r"\nikl2020.jsonl")
            excl = [x for x in (EX + r"\nikl_ps50.jsonl", EX + r"\nikl_ps50_given.jsonl", EX + r"\nikl_sns160.jsonl") if os.path.exists(x)]
            excl += [t for t in tests[:2] if os.path.exists(t)]
            run(["tools/make_nikl_test.py", "--src", NIKL, "--jsonl", EX + r"\nikl2020.jsonl", "--exclude-files", ",".join(excl),
                 "--seed", "8", "--out", fin], "holdout_v15")
        elif step == "prep":
            for t in tests:
                need(t)
            run(["tools/ner_sample.py", "--src", EX + r"\nikl2020.jsonl", "--exclude-texts", ",".join(tests),
                 "--n-ps", "80000", "--n-neg", "80000", "--seed", "1", "--out", mix], "prep_v15")
        elif step == "train":
            need(mix)
            train("ner_v15_mix", [EX + r"\chat_real.jsonl", mix], "train_v15")
        else:
            raise SystemExit("사용법: steps.py v15 holdout|prep|train")
    elif job == "unified":  # 통합 평가: 하나의 설정(끝말 정리 A + 공백 이름 묶기 + 필터)으로 모든 글 종류를 재고 한 표로 모은다
        pub = D + r"\public_eval"
        cands = [("n11", "ner_v11_nikl"), ("ps", "ner_v13_ps"), ("v14", "ner_v14_sns"), ("v15", "ner_v15_mix")]
        models = [(k, v) for k, v in cands if os.path.exists(os.path.join(ROOT, v, "config.json"))]
        ner = ",".join(f"{k}=./{v}" for k, v in models)
        if step == "final":  # 최종 확인: 새로 뽑은 국립국어원 세트 (한 번만)
            base_dir, sets = D + r"\public_eval_final", [("nikl_sns", "국립국어원 SNS (새 세트)"), ("nikl_blog", "국립국어원 블로그 (새 세트)")]
            log = "eval_unified_final"
            if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            srcs = [(t, ["--src", os.path.join(base_dir, k), "--gold", os.path.join(base_dir, k, "gold.json"), "--split", "all"]) for k, t in sets]
        else:
            log = "eval_unified" + ("_cascade" if "cascade" in sys.argv[2:] else "")
            srcs = [("우리 카톡 400줄", GOLD_DEV),
                    ("공개 대화", ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"])]
            for k, t in (("nikl_sns", "국립국어원 SNS"), ("nikl_blog", "국립국어원 블로그"), ("klue", "KLUE 뉴스·위키"),
                         ("schift", "문서 벤치마크"), ("townboy", "합성 안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    srcs.append((t, ["--src", os.path.join(pub, k), "--gold", os.path.join(pub, k, "gold.json"), "--split", "all"]))
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        import json as _j
        table = {}
        for title, src in srcs:
            out_json = os.path.join(ROOT, f"{log}_{len(table)}.json")
            extra = []
            if "cascade" in sys.argv[2:] and "n11" in dict(models):  # 검토식: 재현율 높은 모델이 제안, n11 이 검토
                prop_ = "v15" if "v15" in dict(models) and "ps" not in dict(models) else "ps"
                extra = ["--cascade", f"{prop_}+n11", "--cascade-thresh", "0.02,0.5", "--cascade-keep", "off,0.99"]
            rc = run(["tools/eval_gold.py"] + src + ["--ner", ner, "--trim", "A", "--join-space", "--out", out_json] + extra, log, show=False)
            if rc == 0 and os.path.exists(out_json):
                table[title] = _j.load(open(out_json, encoding="utf-8"))["results"]
                os.remove(out_json)
            else:
                print(f"{title}: 실패 (종료 코드 {rc}), {log}.log 를 확인")
        casc = sorted({k for t in table for k in table[t] if "제안 → 검토" in k}, key=lambda z: (len(z), z))
        if casc:
            print("\n[통합 평가: 검토식] (제안 모델의 결과는 필터 적용 후 검토, 칸 = 정확 P / R / F1)")
            print(f"{'':<44}" + "".join(f"{t[:14]:>22}" for t in table) + f"{'평균 R':>9}{'평균 F1':>9}")
            for key in casc:
                cells, rs, fs = [], [], []
                for t in table:
                    v = table[t].get(key)
                    if v is None:
                        cells.append(f"{'-':>22}")
                        continue
                    cells.append(f"{v['P']:>10.3f}/{v['R']:.3f}/{v['F1']:.3f}")
                    rs.append(v["R"]), fs.append(v["F1"])
                print(f"{key[:44]:<44}" + "".join(cells) + (f"{sum(rs) / len(rs):>9.3f}{sum(fs) / len(fs):>9.3f}" if rs else ""))
        for suffix in ("NER + 필터", "NER 단독"):
            print(f"\n[통합 평가: {suffix}] 설정 = 끝말 정리 A + 공백 이름 묶기" + (" + 필터" if "필터" in suffix else "") + "   (칸 = 정확 P / R / F1)")
            print(f"{'':<8}" + "".join(f"{t[:14]:>22}" for t in table) + f"{'평균 R':>9}{'평균 F1':>9}")
            for lab, _ in models:
                cells, rs, fs = [], [], []
                for t in table:
                    v = next((x for k, x in table[t].items() if k.startswith(f"{lab} (") and k.endswith(suffix)), None)
                    if v is None:
                        cells.append(f"{'-':>22}")
                        continue
                    cells.append(f"{v['P']:>10.3f}/{v['R']:.3f}/{v['F1']:.3f}")
                    rs.append(v["R"]), fs.append(v["F1"])
                print(f"{lab:<8}" + "".join(cells) + (f"{sum(rs) / len(rs):>9.3f}{sum(fs) / len(fs):>9.3f}" if rs else ""))
        print(f"\n전체 표는 {log}.log 에 있음")
    elif job == "search":  # 모델 조합 × 합치는 방식을 모두 시험 (7가지 글), 규칙으로 하나 고르기
        cands = [("n11", "ner_v11_nikl"), ("ps", "ner_v13_ps"), ("v14", "ner_v14_sns"), ("v15", "ner_v15_mix")]
        models = ",".join(f"{k}=./{v}" for k, v in cands if os.path.exists(os.path.join(ROOT, v, "config.json")))
        pub, fin = D + r"\public_eval", D + r"\public_eval_final"
        if step == "final":  # 고른 조합 하나를 새 확인용 세트에서 한 번만
            if len(sys.argv) < 4:
                raise SystemExit('사용법: steps.py search final "<조합 이름>"')
            log = "eval_search_final"
            if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            sets = [f"{t}={os.path.join(fin, k)}|{os.path.join(fin, k, 'gold.json')}|all" for k, t in (("nikl_sns", "SNS새세트"), ("nikl_blog", "블로그새세트"))]
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            # 고른 조합과 함께 비교용(단독 모델 기본값, F1 최고 검토식)도 같은 세트에서 한 번에 잰다 (결과를 보고 바꾸지 않음)
            compare = ["단독 n11 @0.5", "단독 ps @0.5", "검토 ps→n11 @0.5 통과0.99"]
            only = ";".join([sys.argv[3]] + [c for c in compare if c != sys.argv[3]])
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--only", only, "--goal", "0.9,0.7"], log)
        elif step == "chat":  # 처음 본 대화 위주: 증류 모델(v16)까지 다섯 모델로 조합을 다시 찾고, 공개 대화 F1 순으로 고른다
            if os.path.exists(os.path.join(ROOT, "ner_v16_distill", "config.json")):
                models += ",v16=./ner_v16_distill"
            sets = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all"]
            js = os.path.join(ROOT, "eval_search_chat.json")
            open(os.path.join(ROOT, "eval_search_chat.log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--goal", "0.9,0.7", "--top", "10", "--out", js],
                "eval_search_chat", show=False)
            # 미리 정한 규칙: 두 대화 모두 R>=0.9, P>=0.7 인 조합 중 공개 대화 F1 최고 (같으면 모델 수가 적은 것)
            run(["tools/combo_query.py", "--json", js, "--sets", "공개대화,카톡400", "--min-r", "0.9", "--min-p", "0.7",
                 "--rank", "공개대화:F1", "--top", "20"], "eval_search_chat")
            # 참고: 재현율 조건 없이 공개 대화 F1 만 본 순서
            run(["tools/combo_query.py", "--json", js, "--sets", "공개대화", "--min-r", "0", "--min-p", "0",
                 "--rank", "공개대화:F1", "--top", "10"], "eval_search_chat")
        elif step == "ext2":  # 새 공개 대화 정답(ext_gold2)에서 chat 으로 고른 조합을 한 번만
            if len(sys.argv) < 4:
                raise SystemExit('사용법: steps.py search ext2 "<조합 이름>"')
            if os.path.exists(os.path.join(ROOT, "ner_v16_distill", "config.json")):
                models += ",v16=./ner_v16_distill"
            log = "eval_search_ext2"
            g = D + r"\ext_gold2\gold.json"
            need(g)
            if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            # 비교: 증류 모델, 지금까지의 주 조합, 단독 모델, 재현율 조건 없이 공개 대화 F1 최고였던 검토식 (ext_gold2 를 보기 전에 정함)
            compare = ["단독 v16 @0.5", "평균 n11+ps+v14 @0.5", "단독 n11 @0.5", "단독 ps @0.5", "검토 ps→n11 @0.02"]
            only = ";".join([sys.argv[3]] + [c for c in compare if c != sys.argv[3]])
            run(["tools/combo_search.py", "--models", models, "--sets", f"새공개대화={D}\\ext_kakao|{g}|all",
                 "--only", only, "--goal", "0.9,0.7"], log)
        elif step == "recall":  # 재현율 우선 설정을 미리 정한다 (ext_gold3 를 보기 전에, 저장된 search chat 결과로만)
            # 규칙: 두 대화(공개대화, 카톡400) 모두 P >= 0.7 인 조합 중 두 대화 평균 재현율 최고 (같으면 모델 수 적은 것, 그다음 평균 F1)
            js = os.path.join(ROOT, "eval_search_chat.json")
            need("eval_search_chat.json")
            pick = os.path.join(ROOT, "pick_recall.txt")
            open(os.path.join(ROOT, "eval_search_recall.log"), "w", encoding="utf-8").close()
            run(["tools/combo_query.py", "--json", js, "--sets", "공개대화,카톡400", "--min-r", "0", "--min-p", "0.7",
                 "--rank", "평균:R", "--top", "15", "--pick-out", pick], "eval_search_recall")
            print("\n참고: 정밀도 조건 없이 재현율만 본 순서 (재현율의 끝이 어디인지)", flush=True)
            run(["tools/combo_query.py", "--json", js, "--sets", "공개대화,카톡400", "--min-r", "0", "--min-p", "0",
                 "--rank", "평균:R", "--top", "8"], "eval_search_recall")
        elif step == "ext3":  # 새 공개 대화 정답 ext_gold3 (v17 학습 뒤에 단 세트)에서 한 번만: 미리 정한 비교 + 신뢰구간·놓친 종류
            log = "eval_search_ext3"
            g = D + r"\ext_gold3\gold.json"
            need(g)
            need("ner_v17_names/config.json")
            if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            models = "n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns,v15=./ner_v15_mix,v16=./ner_v16_distill,v17=./ner_v17_names"
            only = ["단독 v20 @0.5", "단독 v16 @0.5", "단독 v17 @0.5", "검토 ps→v14 @0.3", "평균 n11+ps+v14 @0.5", "단독 n11 @0.5"]  # 첫 줄(v20, 메신저 판정 통과)이 비교 기준
            if os.path.exists(os.path.join(ROOT, "ner_v20_msgreal", "config.json")):
                models += ",v20=./ner_v20_msgreal"
            else:
                only = only[1:]
            pick = os.path.join(ROOT, "pick_recall.txt")  # search recall 이 미리 정한 재현율 우선 설정 (있으면)
            if os.path.exists(pick):
                only.append(open(pick, encoding="utf-8").read().strip())
            only.append("합집합 ps+v16")  # 참고: 재현율의 끝 (정밀도는 보지 않음)
            only = list(dict.fromkeys(only))
            run(["tools/combo_search.py", "--models", models, "--sets", f"새공개대화3={D}\\ext_kakao|{g}|all",
                 "--only", ";".join(only), "--analyze", "2000", "--goal", "0.9,0.7"], log)
            if os.path.exists(os.path.join(ROOT, "ner_v20_msgreal", "config.json")):  # v20 + 같은 후처리 + 전파 (미리 정함)
                print("\n===== v20 + 대화 안 전파 (3, 0.5) =====", flush=True)
                with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                    f.write("\n===== v20 + 대화 안 전파 (3, 0.5) =====\n")
                run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", g, "--split", "all",
                     "--ner", "v20=./ner_v20_msgreal,v16=./ner_v16_distill", "--trim", "A", "--join-space", "--propagate", "v20",
                     "--prop-count", "3", "--prop-ratio", "0.5", "--bootstrap", "2000", "--bootstrap-ref", "v20 (sentence) + 전파"], log)
            # 최종 통합 설정 (v16 + 끝말 정리 A + 공백 묶기 + 필터 + 대화 안 전파 3회·0.5, 늘 같은 설정): 미리 정한 주 결과
            print("\n===== 최종 통합 설정: v16 + 대화 안 전파 (3, 0.5) =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write("\n===== 최종 통합 설정: v16 + 대화 안 전파 (3, 0.5) =====\n")
            run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", g, "--split", "all", "--ner", "v16=./ner_v16_distill",
                 "--trim", "A", "--join-space", "--propagate", "v16", "--prop-count", "3", "--prop-ratio", "0.5", "--breakdown",
                 "--bootstrap", "2000", "--bootstrap-ref", "v16 (sentence) NER + 필터"], log)
            # 최종 구성 (v16 @0.8 + 전파 + 걸러내기)과 v20 의 같은 구성을 낱개 공개 대화 묶음에서 (room 과 같은 방식)
            print("\n===== 최종 구성: 모델 하나 + 대화 단위 판단 =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write("\n===== 최종 구성: 모델 하나 + 대화 단위 판단 =====\n")
            p3 = f"P3={D}\\ext_kakao|{g}|all"
            for base, folder in (("v16", "ner_v16_distill"), ("v20", "ner_v20_msgreal")):
                if os.path.exists(os.path.join(ROOT, folder, "config.json")):
                    run(["tools/room_lab.py", "--models", f"{base}=./{folder},n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns",
                         "--base", base, "--sets", p3, "--pick", "P3", "--check", "P3", "--top", "3",
                         "--show", f"{base} @0.8 + 전파+걸러내기;{base} @0.5 + 전파;{base} @0.5 + 없음"], log)
            # 자동 + 애매한 줄만 사람 확인 (미리 정함: '모델 의견 다름' 과 '확률 애매(v16 하나)' 로 10% 를 볼 때의 P/R)
            print("\n===== 애매한 줄만 사람이 확인 (흉내) =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write("\n===== 애매한 줄만 사람이 확인 (흉내) =====\n")
            run(["tools/review_sim.py", "--models", "v16=./ner_v16_distill,ps=./ner_v13_ps,n11=./ner_v11_nikl,v14=./ner_v14_sns",
                 "--main", "v16", "--sets", f"새공개대화3={D}\\ext_kakao|{g}|all"], log)
        elif step == "gold4":  # 새 카톡 정답(gold4)에서 미리 정한 조합을 한 번만 (gold4 를 보기 전에 정함)
            pick = "평균 n11+ps+v14 @0.5"  # query 의 [조건 2] (채팅 2종 + 정형 3종 모두 R>=0.9, P>=0.7) 에서 평균 F1 최고
            log = "eval_search_gold4"
            g4 = D + r"\gold4\gold.json"
            need(g4)
            if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            compare = ["단독 n11 @0.5", "단독 ps @0.5", "평균 n11+ps+v15 @0.5", "검토 ps→n11 @0.5 통과0.99"]
            if os.path.exists(os.path.join(ROOT, "ner_v16_distill", "config.json")):  # 지식 증류 학생 (미리 정한 기준값 0.5)
                models += ",v16=./ner_v16_distill"
                compare += ["단독 v16 @0.5", "단독 v16 @0.7"]  # 0.7 = 7가지 글에서 v16 의 평균 F1 이 가장 높았던 기준값 (gold4 를 보기 전에 정함)
            run(["tools/combo_search.py", "--models", models, "--sets", f"새카톡400={D}\\ksef_clean|{g4}|all",
                 "--only", ";".join([pick] + compare), "--goal", "0.9,0.7"], log)
        else:
            sets = [f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all"]
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
            lg = "eval_search_goal" if step == "goal" else "eval_search"  # goal: 재현율 0.9 / 정밀도 0.7 목표
            open(os.path.join(ROOT, lg + ".log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--top", "30",
                 "--out", os.path.join(ROOT, lg + ".json")] + (["--goal", "0.9,0.7"] if step == "goal" else []), lg)
    elif job == "query":  # 저장된 조합 찾기 결과에서 조건(글마다 R>=0.9, P>=0.7)으로 다시 고르기 (새로 재지 않음)
        js = os.path.join(ROOT, "eval_search_goal.json")
        need("eval_search_goal.json")
        open(os.path.join(ROOT, "eval_query.log"), "w", encoding="utf-8").close()
        for grp in ("카톡400,공개대화", "카톡400,공개대화,KLUE,문서,안내문"):
            run(["tools/combo_query.py", "--json", js, "--sets", grp, "--min-r", "0.9", "--min-p", "0.7"], "eval_query")
    elif job == "distill":  # 지식 증류: 세 모델 평균(n11+ps+v14 @0.5)의 답을 모델 하나(v16)에게 가르쳐 속도를 1/3 로
        teach = "n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns"
        out = EX + r"\distill_v16.jsonl"
        pub, fin = D + r"\public_eval", D + r"\public_eval_final"
        if step == "prep":
            for m in ("ner_v11_nikl", "ner_v13_ps", "ner_v14_sns"):
                need(m + "/config.json")
            files = [x for x in (EX + r"\chat_real.jsonl", EX + r"\nikl_mix160.jsonl", EX + r"\nikl_ps50.jsonl") if os.path.exists(x)]
            seen = [x for x in (EX + r"\nikl_sns160.jsonl", EX + r"\nikl_ps50_given.jsonl") if os.path.exists(x)]
            tests = [os.path.join(d_, k, "오리지널", "test.jsonl") for d_ in (pub, fin)
                     for k in ("nikl_sns", "nikl_blog", "klue", "schift", "townboy")]
            tests = [t for t in tests if os.path.exists(t)]
            run(["tools/distill_data.py", "--models", teach, "--files", ",".join(files),
                 "--unused", EX + r"\nikl2020.jsonl", "--n-unused", "50000", "--not-seen", ",".join(seen),
                 "--seen-sample", EX + r"\nikl2020.jsonl:100000:42",  # n11 이 학습에서 뽑은 10만 문장
                 "--exclude-texts", ",".join(tests), "--out", out], "prep_v16")
        elif step == "train":
            need(out)
            train("ner_v16_distill", [out], "train_v16")
        elif step == "eval":  # 조합 찾기와 같은 7가지 글: 학생(v16) 하나 vs 선생님(세 모델 평균). 미리 정한 비교 = 단독 v16 @0.5
            need("ner_v16_distill/config.json")
            models = teach + ",v16=./ner_v16_distill"
            sets = [f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all"]
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
            only = ["평균 n11+ps+v14 @0.5", "단독 n11 @0.5"] + [f"단독 v16 @{th}" for th in (0.3, 0.4, 0.5, 0.6, 0.7)]
            open(os.path.join(ROOT, "eval_v16.log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--only", ";".join(only)], "eval_v16")
        elif step == "speed":  # 속도: 모델 하나 vs 세 모델 평균 vs 학생 (GPU 2000줄, CPU 200줄)
            models = teach + (",v16=./ner_v16_distill" if os.path.exists(os.path.join(ROOT, "ner_v16_distill", "config.json")) else "")
            groups = "n11;n11+ps+v14" + (";v16" if "v16" in models else "")
            open(os.path.join(ROOT, "eval_speed.log"), "w", encoding="utf-8").close()
            run(["tools/speed_test.py", "--models", models, "--src", os.path.join(pub, "klue"), "--n", "2000", "--cpu-n", "200",
                 "--groups", groups, "--out", os.path.join(ROOT, "eval_speed.json")], "eval_speed")
        else:
            raise SystemExit("사용법: steps.py distill prep|train|eval|speed")
    elif job == "pair":  # 저장된 search chat 결과에서 두 모델로만 만든 조합 보기 (새로 재지 않음). 예: steps.py pair ps,v16
        need("eval_search_chat.json")
        js = os.path.join(ROOT, "eval_search_chat.json")
        pair = step or "ps,v16"
        open(os.path.join(ROOT, "eval_pair.log"), "w", encoding="utf-8").close()
        run(["tools/combo_query.py", "--json", js, "--sets", "공개대화,카톡400", "--min-r", "0", "--min-p", "0",
             "--rank", "공개대화:F1", "--models-only", pair, "--top", "40"], "eval_pair")
    elif job == "show":  # 저장된 조합 찾기 결과들에서 조합 몇 개의 글마다 점수 보기 (새로 재지 않음). 예: steps.py show "검토 ps→v14 @0.3"
        if not step:
            raise SystemExit('사용법: steps.py show "<조합 이름>[;<조합 이름>...]"')
        open(os.path.join(ROOT, "eval_show.log"), "w", encoding="utf-8").close()
        for js, title in (("eval_search_goal.json", "7가지 글 (search goal)"), ("eval_search_chat.json", "처음 본 대화 위주 (search chat)")):
            if os.path.exists(os.path.join(ROOT, js)):
                print(f"\n===== {title} =====", flush=True)
                run(["tools/combo_query.py", "--json", os.path.join(ROOT, js), "--sets", "all", "--names", step], "eval_show")
    elif job == "errors":  # 놓친 이름·헛잡음 종류 세기 + 부트스트랩 95% 구간 (조합은 이미 정한 것만, 고르기에 쓰지 않음)
        models = "n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns"
        combos = ["검토 ps→v14 @0.3", "평균 n11+ps+v14 @0.5", "단독 n11 @0.5"]
        if os.path.exists(os.path.join(ROOT, "ner_v16_distill", "config.json")):
            models += ",v16=./ner_v16_distill"
            combos.insert(2, "단독 v16 @0.5")
        if os.path.exists(os.path.join(ROOT, "ner_v17_names", "config.json")):  # 외국 이름·예명을 더 배운 모델
            models += ",v17=./ner_v17_names"
            combos.insert(3, "단독 v17 @0.5")
        log = "eval_errors"
        if step == "ext2":  # 새 공개 대화(ext_gold2, 이미 한 번 잰 세트): 무엇을 놓쳤는지 분석만, 결과로 고르지 않음
            need(D + r"\ext_gold2\gold.json")
            combos.append("단독 ps @0.5")
            sets = [f"새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all"]
            log = "eval_errors_ext2"
        else:
            sets = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all"]
            for k, t in (("gold3", "새카톡gold3"), ("gold4", "새카톡gold4")):  # gold4 는 분석만 (이미 한 번 쓴 세트, 결과로 고르지 않음)
                if os.path.exists(os.path.join(D, k, "gold.json")):
                    sets.append(f"{t}={D}\\ksef_clean|{D}\\{k}\\gold.json|all")
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--only", ";".join(combos), "--analyze", "2000"], log)
    elif job == "v17":  # 외국 이름·예명(아이돌 등)·영문 이름·유명인·조사가 바로 붙은 이름을 더 배운 모델 (v16 의 학습 데이터 + 새 채팅 문장)
        pub, fin = D + r"\public_eval", D + r"\public_eval_final"
        pool = D + r"\names\name_pool.json"
        celeb = EX + r"\celeb_chat.jsonl"
        if step == "pool":
            need(EX + r"\nikl2020.jsonl")
            tests = [os.path.join(d_, k, "오리지널", "test.jsonl") for d_ in (pub, fin)
                     for k in ("nikl_sns", "nikl_blog", "klue", "schift", "townboy")]
            run(["tools/make_name_pool.py", "--nikl", EX + r"\nikl2020.jsonl",
                 "--exclude-texts", ",".join(t for t in tests if os.path.exists(t)), "--out", pool], "prep_v17")
        elif step == "data":
            need(pool)
            run(["tools/celeb_chat_ner.py", "--base", EX + r"\chat_real.jsonl", "--pool", pool, "--n", "30000", "--out", celeb], "prep_v17")
        elif step == "train":
            need(celeb)
            need(EX + r"\distill_v16.jsonl")
            train("ner_v17_names", [EX + r"\distill_v16.jsonl", celeb], "train_v17")
        elif step == "eval":  # 조합 찾기와 같은 7가지 글. 미리 정한 비교: 단독 v17 @0.5 vs 단독 v16 @0.5
            need("ner_v17_names/config.json")
            models = "n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns,v16=./ner_v16_distill,v17=./ner_v17_names"
            sets = [f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all"]
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
            only = ["단독 v17 @0.5", "단독 v16 @0.5", "검토 ps→v14 @0.3", "평균 n11+ps+v14 @0.5"]
            open(os.path.join(ROOT, "eval_v17.log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--only", ";".join(only)], "eval_v17")
        else:
            raise SystemExit("사용법: steps.py v17 pool|data|train|eval")
    elif job == "prop":  # 최종 후보 v16 에 대화 안 전파를 얹으면 우리 대화방 재현율이 얼마나 오르나 (기준은 예전에 정한 3회·0.5, 고르지 않음)
        need("ner_v16_distill/config.json")
        pub = D + r"\public_eval"
        jobs = [("카톡400", D + r"\ksef_clean", os.path.join(D, "gold", "gold.json")),
                ("새카톡gold3", D + r"\ksef_clean", os.path.join(D, "gold3", "gold.json")),
                ("새카톡gold4 (이미 한 번 쓴 세트, 분석만)", D + r"\ksef_clean", os.path.join(D, "gold4", "gold.json"))]
        log = "eval_prop_v16"
        if step == "all":  # 같은 설정(전파 늘 켬)을 모든 글 종류에: 전파의 바탕 = 그 세트의 원문 전체 (공개 대화 1만 줄, 말뭉치 평가 문장 등)
            log = "eval_prop_v16_all"
            jobs = [("공개대화", D + r"\ext_kakao", D + r"\ext_gold\gold.json"),
                    ("새공개대화 (이미 한 번 쓴 세트, 분석만)", D + r"\ext_kakao", D + r"\ext_gold2\gold.json")]
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                jobs.append((t, os.path.join(pub, k), os.path.join(pub, k, "gold.json")))
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        for title, src, g in jobs:
            if not os.path.exists(g):
                continue
            print(f"\n===== {title} =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py", "--src", src, "--gold", g, "--split", "all", "--ner", "v16=./ner_v16_distill",
                 "--trim", "A", "--join-space", "--propagate", "v16", "--prop-count", "3", "--prop-ratio", "0.5", "--breakdown",
                 "--bootstrap", "2000", "--bootstrap-ref", "v16 (sentence) NER + 필터"], log)
    elif job == "sub":  # 이름의 세부 종류(실제 사람 PS / 가상 인물 PC / 반려동물 PP)를 따로 배운 모델 v18: 모델 하나로 '어디까지 이름으로 볼지' 고름
        pub, fin = D + r"\public_eval", D + r"\public_eval_final"
        subf = EX + r"\nikl2020_sub.jsonl"
        out = EX + r"\distill_v18.jsonl"
        chat = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all"]
        if step == "import":  # 말뭉치를 세부 종류 표지로 다시 읽기 (문장 집합은 nikl2020.jsonl 과 같음)
            run(["tools/ner_import.py", "--format", "nikl", "--src", NIKL, "--subtypes", "--out", subf], "prep_v18", show=False)
            text = open(os.path.join(ROOT, "prep_v18.log"), encoding="utf-8", errors="replace").read().split("\n")
            print("\n".join(x for x in text if x.startswith(("문장", "위치"))))
        elif step == "check":  # 놓친 이름·헛잡음이 사람/가상 인물/반려동물 중 무엇인지 (말뭉치 표지 기준, 숫자만)
            need(subf)
            need("ner_v16_distill/config.json")
            open(os.path.join(ROOT, "eval_kind_check.log"), "w", encoding="utf-8").close()
            run(["tools/kind_check.py", "--nikl-sub", subf, "--model", "./ner_v16_distill", "--sets", ",".join(chat)], "eval_kind_check")
        elif step == "data":
            need(subf)
            need(EX + r"\distill_v16.jsonl")
            tests = [os.path.join(d_, k, "오리지널", "test.jsonl") for d_ in (pub, fin)
                     for k in ("nikl_sns", "nikl_blog", "klue", "schift", "townboy")]
            run(["tools/subtype_relabel.py", "--base", EX + r"\distill_v16.jsonl", "--nikl-sub", subf,
                 "--exclude-texts", ",".join(t for t in tests if os.path.exists(t)), "--out", out], "prep_v18")
        elif step == "train":
            need(out)
            train("ner_v18_sub", [out], "train_v18", more=["--extra-labels", "PC,PP"])
        elif step == "eval":  # 같은 모델 v18 을 네 가지 기준으로: 사람만 / +가상 인물(지금까지의 기준) / +반려동물 / 모두. v16 과 비교
            need("ner_v18_sub/config.json")
            models = ("v16=./ner_v16_distill,사람만=./ner_v18_sub,사람과캐릭터=./ner_v18_sub#PS+PC,"
                      "사람과반려동물=./ner_v18_sub#PS+PP,모두=./ner_v18_sub#PS+PC+PP")
            sets = list(chat)
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
            only = [f"단독 {m} @0.5" for m in ("v16", "사람만", "사람과캐릭터", "사람과반려동물", "모두")]
            open(os.path.join(ROOT, "eval_v18.log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--only", ";".join(only)], "eval_v18")
        else:
            raise SystemExit("사용법: steps.py sub import|check|data|train|eval")
    elif job == "lab":  # 학습 없이 재현율을 올리는 방법들 시험 (가까운 줄 전파, 전체 전파, 조사 떼어 보기, 틀에 넣어 보기), 규칙으로 채택
        model = sys.argv[3] if len(sys.argv) > 3 else "./ner_v16_distill"
        sets = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all"]
        if step == "run":
            open(os.path.join(ROOT, "eval_boost_lab.log"), "w", encoding="utf-8").close()
            run(["tools/boost_lab.py", "--model", model, "--sets", ",".join(sets), "--pool", "공개대화,새공개대화", "--guard", "카톡400",
                 "--dataset", "didi0di/Kakao_ChatData", "--ordered-for", "공개대화,새공개대화", "--global-full",
                 "--pick-out", os.path.join(ROOT, "pick_boost.txt")], "eval_boost_lab")
        elif step == "llm":  # 로컬 LLM 에게 '아직 안 잡힌 낱말이 이름인가' 묻기 (되찾기). 다른 방법은 다시 재지 않음
            open(os.path.join(ROOT, "eval_boost_llm.log"), "w", encoding="utf-8").close()
            run(["tools/boost_lab.py", "--model", model, "--sets", ",".join(sets), "--pool", "공개대화,새공개대화", "--guard", "카톡400",
                 "--windows", "", "--probe", "", "--llm", "Qwen/Qwen2.5-7B-Instruct", "--llm-4bit",
                 "--pick-out", os.path.join(ROOT, "pick_llm.txt")], "eval_boost_llm")
        else:
            raise SystemExit("사용법: steps.py lab run|llm [모델 폴더]")
    elif job == "review":  # 자동 + 애매한 줄만 사람이 확인: 몇 % 의 줄만 보면 재현율 0.9 에 닿나 (정답 세트로 흉내, 분석만)
        need("ner_v16_distill/config.json")
        sets = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"새카톡gold3={D}\\ksef_clean|{D}\\gold3\\gold.json|all"]
        open(os.path.join(ROOT, "eval_review_sim.log"), "w", encoding="utf-8").close()
        run(["tools/review_sim.py", "--models", "v16=./ner_v16_distill,ps=./ner_v13_ps,n11=./ner_v11_nikl,v14=./ner_v14_sns",
             "--main", "v16", "--sets", ",".join(sets)], "eval_review_sim")
    elif job == "ft":  # 사람이 단 정답으로 미세 조정 + 이름 바꿔 끼우기 (실제 대화 문맥과 판단 기준을 직접 가르침)
        need("ner_v16_distill/config.json")
        pub_d = D + r"\public_eval"
        room = ",".join(f"{t}={D}\\ksef_clean|{D}\\{k}\\gold.json|all" for k, t in
                        (("gold", "카톡400"), ("gold2", "카톡gold2"), ("gold3", "카톡gold3"), ("gold4", "카톡gold4"))
                        if os.path.exists(os.path.join(D, k, "gold.json")))
        pub = f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all,새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all"
        guard = ",".join(f"{t}={os.path.join(pub_d, k)}|{os.path.join(pub_d, k, 'gold.json')}|all" for k, t in
                         (("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문"), ("nikl_sns", "SNS"), ("nikl_blog", "블로그"))
                         if os.path.exists(os.path.join(pub_d, k, "gold.json")))
        common = ["tools/finetune_gold.py", "--base", "./ner_v16_distill", "--room", room, "--pub", pub, "--guard", guard,
                  "--replay", EX + r"\distill_v16.jsonl", "--pool", D + r"\names\name_pool.json"]
        pick_f = os.path.join(ROOT, "pick_ft.txt")
        if step == "run":  # 세 설정(plain, swap, swaponly)을 A/B/C 로 재고 규칙으로 하나 고름 (ext_gold3 는 쓰지 않음)
            open(os.path.join(ROOT, "eval_ft.log"), "w", encoding="utf-8").close()
            run(common + ["--pick-out", pick_f], "eval_ft")
        elif step in ("curve", "final"):
            pick = open(pick_f, encoding="utf-8").read().strip() if os.path.exists(pick_f) else ""
            if not pick:
                raise SystemExit("고른 설정이 없습니다 (ft run 에서 채택 없음이거나 아직 안 돌림)")
            if step == "curve":  # 정답을 몇 줄 달아야 하는지
                open(os.path.join(ROOT, "eval_ft_curve.log"), "w", encoding="utf-8").close()
                run(common + ["--curve", pick], "eval_ft_curve")
            else:  # 새 공개 대화 정답 ext_gold3 에서 한 번만, 모델 저장
                log = "eval_ft_final"
                g = D + r"\ext_gold3\gold.json"
                need(g)
                if os.path.exists(os.path.join(ROOT, log + ".log")) and os.path.getsize(os.path.join(ROOT, log + ".log")) > 0:
                    raise SystemExit(f"{log}.log 가 이미 있습니다. 한 번만 잽니다.")
                open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
                run(common + ["--final", pick, "--test", f"새공개대화3={D}\\ext_kakao|{g}|all", "--save", "./ner_v19_ft"], log)
        else:
            raise SystemExit("사용법: steps.py ft run|curve|final")
    elif job == "fpkind":  # 헛잡음이 어떤 말인지 (말뭉치 사람이름 / 일반 낱말 / 채팅 낱말 / 드문 말), 최종 설정 기준, 숫자만
        need("ner_v16_distill/config.json")
        pub = D + r"\public_eval"
        sets = [f"공개대화={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"새공개대화={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"카톡400={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"카톡gold3={D}\\ksef_clean|{D}\\gold3\\gold.json|all"]
        for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그")):
            if os.path.exists(os.path.join(pub, k, "gold.json")):
                sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
        open(os.path.join(ROOT, "eval_fpkind.log"), "w", encoding="utf-8").close()
        run(["tools/fp_kinds.py", "--model", "./ner_v16_distill", "--nikl", EX + r"\nikl2020.jsonl", "--dataset", "didi0di/Kakao_ChatData",
             "--sets", ",".join(sets)], "eval_fpkind")
    elif job == "llm8":  # 최종 설정(M8 = v16 + 후처리 + 대화 안 전파)으로 비식별화 데이터를 다시 만들고 LLM 실험을 다시 한다
        out = D + r"\ksef_m8"
        models = ["qwen2.5-0.5b", "polyglot-ko-1.3b", "qwen2.5-1.5b"]
        if step == "data":
            need("ner_v16_distill/config.json")
            if os.path.exists(out):
                raise SystemExit(f"{out} 가 이미 있습니다. 덮어쓰지 않습니다 (지우거나 이름을 바꾼 뒤 다시).")
            # 최종 구성: v16 @0.8 + 전파(3, 0.5) + 걸러내기(5, 0.3), 모델 하나 (room 에서 미리 정한 규칙으로 고름)
            cmd = ["tools/make_abc.py", "--src", D + r"\ksef_clean", "--ner", "./ner_v16_distill", "--recall-mode", "--prop", "3:0.5",
                   "--thresh", "0.8", "--drop", "5:0.3", "--join-space", "--out", out]
            if os.path.exists(D + r"\ksef_v7"):
                cmd += ["--compare-with", D + r"\ksef_v7"]  # 예전 LLM 실험 데이터와 제거 위치가 얼마나 같은지 (숫자만)
            run(cmd, "llm8_data")
        elif step == "run":  # 모델 하나씩 (끊기면 같은 명령으로 이어서). 인자 없으면 세 모델을 차례로
            need(os.path.join(out, "stats.json"))
            todo = [sys.argv[3]] if len(sys.argv) > 3 else models
            for m in todo:
                run(["run_all.py", "--profile", "kakao", "--abc-dir", out, "--models", m,
                     "--ner-metrics", "./ner_v16_distill/ner_metrics.json", "--micro-batch", "2"], "llm8_run_" + m.replace(".", ""))
        else:
            raise SystemExit("사용법: steps.py llm8 data | run [모델]  (모델: " + ", ".join(models) + ")")
    elif job == "msg":  # 이름이 기호로 가려진 실제 메신저 대화로 학습 (AI Hub 한국어 SNS, 국립국어원 메신저 말뭉치 등)
        # 변형 real: 기호 자리에 실제 한국 이름만 (무작위 음절 이름·외국 이름 없이), 이름 없는 줄을 2배로 -> v20
        real = len(sys.argv) > 3 and sys.argv[-1] == "real"
        if real:
            sys.argv = sys.argv[:-1]
        out = EX + (r"\messenger_real.jsonl" if real else r"\messenger.jsonl")
        mname, mlog = ("ner_v20_msgreal", "v20") if real else ("ner_v19_msg", "v19")
        pub = D + r"\public_eval"
        if step == "inspect":  # steps.py msg inspect <폴더>
            if len(sys.argv) < 4:
                raise SystemExit("사용법: steps.py msg inspect <받은 데이터 폴더>")
            run(["tools/messenger_ner.py", "inspect", "--src", sys.argv[3]], "msg_inspect")
        elif step == "build":  # steps.py msg build <폴더> "<이름 표시 정규식>" ["<다른 개인정보 표시 정규식>"]
            if len(sys.argv) < 5:
                raise SystemExit('사용법: steps.py msg build <폴더> aihub   또는   steps.py msg build <폴더> "<이름 표시>" ["<다른 표시>"]')
            need("ner_v16_distill/config.json")
            texts = [os.path.join(D, "ext_kakao", "오리지널", f"{x}.jsonl") for x in ("train", "test")]
            golds = [f"{t}={D}\\{src}|{D}\\{k}\\gold.json|all" for k, src, t in
                     (("ext_gold", "ext_kakao", "P1"), ("ext_gold2", "ext_kakao", "P2"), ("ext_gold3", "ext_kakao", "P3"),
                      ("gold", "ksef_clean", "R1"), ("gold3", "ksef_clean", "R2"), ("gold4", "ksef_clean", "R3"))
                     if os.path.exists(os.path.join(D, k, "gold.json"))]
            name_tags, other_tags = sys.argv[4], (sys.argv[5] if len(sys.argv) > 5 else "")
            if name_tags == "aihub":  # AI Hub 한국어 SNS: 이름은 #@이름#, 그 밖의 #@...# 표시(소속·주소·번호·계정·금융·전번·신원·URL·시스템·이모티콘·기타)가 든 줄은 뺀다
                name_tags, other_tags = "#@이름#", r"#@(?!이름#)[^#\s]{1,8}#"
            cmd = ["tools/messenger_ner.py", "build", "--src", sys.argv[3], "--name-tags", name_tags,
                   "--teacher", "./ner_v16_distill", "--pool", D + r"\names\name_pool.json",
                   "--exclude-texts", ",".join(t for t in texts if os.path.exists(t)), "--exclude-gold", ",".join(golds),
                   "--max-pos", "80000", "--max-neg", "160000" if real else "80000", "--out", out]
            if real:
                cmd += ["--kinds", "한국 이름:0.7,성+이름:0.3"]
            if other_tags.strip():
                cmd += ["--other-tags", other_tags]
            run(cmd, "msg_build" + ("_real" if real else ""))
        elif step == "train":
            need(out)
            train(mname, [EX + r"\distill_v16.jsonl", out], "train_" + mlog)
        elif step == "eval":  # 미리 정한 기준: (1) 공개 대화 P1·P2 평균 F1 이 v16 보다 0.01 이상 높고 (2) 나머지 글의 평균 F1 이 0.01 넘게 낮지 않을 것
            need(mname + "/config.json")
            sets = [f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                    f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all"]
            for k, t in (("nikl_sns", "SNS"), ("nikl_blog", "블로그"), ("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문")):
                if os.path.exists(os.path.join(pub, k, "gold.json")):
                    sets.append(f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all")
            js = os.path.join(ROOT, f"eval_{mlog}.json")
            open(os.path.join(ROOT, f"eval_{mlog}.log"), "w", encoding="utf-8").close()
            run(["tools/combo_search.py", "--models", f"v16=./ner_v16_distill,{mlog}=./{mname}", "--sets", ",".join(sets),
                 "--only", f"단독 v16 @0.5;단독 {mlog} @0.5;단독 {mlog} @0.7", "--out", js], f"eval_{mlog}")
            import json
            r = json.load(open(js, encoding="utf-8"))["results"]
            f1 = lambda m, ss: sum(r[m][x]["F1"] for x in ss) / len(ss)
            chat = ["P1", "P2"]
            rest = [x for x in r["단독 v16 @0.5"] if x not in chat]
            d_chat = f1(f"단독 {mlog} @0.5", chat) - f1("단독 v16 @0.5", chat)
            d_rest = f1(f"단독 {mlog} @0.5", rest) - f1("단독 v16 @0.5", rest)
            ok = d_chat >= 0.01 and d_rest >= -0.01
            msg = (f"\n[판정] 공개 대화 P1·P2 평균 F1 차이 {d_chat:+.3f} (기준 +0.010 이상), 나머지 {len(rest)}개 글 평균 F1 차이 {d_rest:+.3f} "
                   f"(기준 −0.010 이상) -> {'통과: ext_gold3 에서 한 번 확인' if ok else '통과하지 못함'}")
            print(msg)
            with open(os.path.join(ROOT, f"eval_{mlog}.log"), "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        else:
            raise SystemExit("사용법: steps.py msg inspect|build|train|eval  (맨 끝에 real 을 붙이면 실제 한국 이름만 넣는 변형 v20)")
    elif job == "room":  # 대화방 단위 처리: 정밀도 0.8·재현율 0.9 를 함께 넘는 구성 찾기 (줄 단위 × 대화 단위 판단)
        for m in ("ner_v16_distill", "ner_v11_nikl", "ner_v13_ps", "ner_v14_sns"):
            need(m + "/config.json")
        sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                f"R3={D}\\ksef_clean|{D}\\gold4\\gold.json|all",
                f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all"]
        if step == "formal":  # 최종 구성을 정형 문장·SNS·블로그에도 (논문 표용, 고르지 않음)
            pub = D + r"\public_eval"
            fs = [f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all" for k, t in
                  (("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문"), ("nikl_sns", "SNS"), ("nikl_blog", "블로그"))
                  if os.path.exists(os.path.join(pub, k, "gold.json"))]
            open(os.path.join(ROOT, "eval_room_formal.log"), "w", encoding="utf-8").close()
            run(["tools/room_lab.py", "--models", "v16=./ner_v16_distill,n11=./ner_v11_nikl", "--base", "v16", "--sets", ",".join(fs),
                 "--pick", fs[0].split("=")[0], "--top", "1", "--show", "v16 @0.8 + 전파+걸러내기;v16 @0.5 + 전파;v16 @0.5 + 없음"],
                "eval_room_formal")
            return
        base = step or "v16"  # steps.py room v20 = 메신저 학습 모델을 바탕으로
        folder = {"v16": "ner_v16_distill", "v20": "ner_v20_msgreal"}[base]
        need(folder + "/config.json")
        log = "eval_room_lab" + ("" if base == "v16" else "_" + base)
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        show = ";".join(f"{base} @{th} + {m}" for th in (0.6, 0.7, 0.8) for m in ("전파", "전파+걸러내기", "투표 0.5/0.0"))
        run(["tools/room_lab.py", "--models", f"{base}=./{folder},n11=./ner_v11_nikl,ps=./ner_v13_ps,v14=./ner_v14_sns", "--base", base,
             "--sets", ",".join(sets), "--pick", "R1,R2", "--check", "R3,P1,P2", "--top", "20", "--show", show,
             "--out", os.path.join(ROOT, log + ".json")], log)
    elif job == "bench":  # 작은 기기와 같은 방법(합성 채팅 줄)으로 이 PC 의 CPU 속도·메모리 (GPU 안 씀, 표 6 용)
        need("ner_v16_distill/config.json")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        open(os.path.join(ROOT, "eval_bench_pc.log"), "w", encoding="utf-8").close()
        for q in ("fp32", "int8"):
            run(["tools/pi_bench.py", "--model", "./ner_v16_distill", "--only", q,
                 "--out", os.path.join(ROOT, "results", f"pc_cpu_{q}.json")], "eval_bench_pc")
    elif job == "fcompare":  # 모든 비교를 최종 구성(v16 @0.8 + 전파 + 걸러내기)으로: 공개 모델·메신저 모델·M5, 놓친 이름 분석 (고르지 않음)
        need("ner_v16_distill/config.json")
        hub = ("sk=seungkukim/korean-pii-masking,vm=vmaca123/korean-pii-ner-v3,"
               "leo=Leo97/KoELECTRA-small-v3-modu-ner,e5=Prakani-Harness/korean-pii-e5-base")
        sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                f"R3={D}\\ksef_clean|{D}\\gold4\\gold.json|all",
                f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"P3={D}\\ext_kakao|{D}\\ext_gold3\\gold.json|all"]
        sets = [x for x in sets if os.path.exists(x.split("|")[1])]
        ours = "v16=./ner_v16_distill,n11=./ner_v11_nikl,v20=./ner_v20_msgreal"
        cmd = ["tools/final_compare.py", "--ours", ours, "--hub", hub, "--sets", ",".join(sets), "--bootstrap", "2000",
               "--out", os.path.join(ROOT, "eval_final_compare.json")]
        if os.path.exists(EX + r"\nikl2020_sub.jsonl"):
            cmd += ["--nikl-sub", EX + r"\nikl2020_sub.jsonl"]
        open(os.path.join(ROOT, "eval_final_compare.log"), "w", encoding="utf-8").close()
        run(cmd, "eval_final_compare")
    elif job == "allpub":  # 공개된 한국어 개인정보(인명) 탐지 모델 '전부'를 최종 구성(M8)과 같은 처리로 비교. 측정만, 고르지 않음
        # 모델 목록·커밋은 tools/hub_models.py 에 고정. 불러오지 못한 모델은 건너뛰고 이유를 남긴다. 출력은 숫자뿐.
        if step == "check":  # 버전과 등록된 모델 수만 본다 (받지 않음)
            import importlib
            for m in ("torch", "transformers", "huggingface_hub", "onnxruntime", "gliner", "gliner2", "sentencepiece"):
                try:
                    print(f"{m:<16} {importlib.import_module(m).__version__}")
                except Exception as e:  # noqa: BLE001
                    print(f"{m:<16} 없음 ({type(e).__name__})")
            run(["tools/hub_models.py", "--list"], "allpub_check")
        elif step == "run":  # 11개 세트 (연구 대화방 R1~R3, 공개 대화 P1~P3, KLUE, 문서, 안내문, SNS, 블로그)
            need("ner_v16_distill/config.json")
            pub = D + r"\public_eval"
            sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                    f"R3={D}\\ksef_clean|{D}\\gold4\\gold.json|all",
                    f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                    f"P3={D}\\ext_kakao|{D}\\ext_gold3\\gold.json|all"]
            sets += [f"{t}={os.path.join(pub, k)}|{os.path.join(pub, k, 'gold.json')}|all"
                     for k, t in (("klue", "KLUE"), ("schift", "문서"), ("townboy", "안내문"), ("nikl_sns", "SNS"), ("nikl_blog", "블로그"))]
            sets = [x for x in sets if os.path.exists(x.split("|")[1])]
            keys_ = sys.argv[3] if len(sys.argv) > 3 else "all"
            os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
            base = ["tools/final_compare.py", "--ours", "v16=./ner_v16_distill", "--sets", ",".join(sets),
                    "--bootstrap", "2000", "--boot-room", "--boot-max-lines", "1000", "--purge"]  # --purge: 잰 모델 캐시는 지움
            if keys_ == "all":  # 전체 측정: 결과와 로그를 새로 쓴다
                log = "eval_allpub"
                open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
                rc = run(base + ["--hub-reg", keys_, "--out", os.path.join(ROOT, "results", "allpub_compare.json")], log)
            else:  # 일부만 다시 잼: 모델마다 따로 실행해 하나가 비정상 종료해도 나머지는 잰다. 전체 결과는 덮지 않는다
                sys.path.insert(0, os.path.join(ROOT, "tools"))
                import hub_models as HM
                import json as _json
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                log, rc = "eval_allpub_more", 0
                cache = os.path.join(ROOT, "results", "allpub_ours_cache.json")  # M8 예측(글자 위치만), 한 번만 계산
                for k in HM.keys(keys_):
                    out = os.path.join(ROOT, "results", f"allpub_compare_{stamp}_{k}.json")
                    rk = run(base + ["--hub-reg", k, "--ours-cache", cache, "--out", out], log)
                    if rk != 0 and not os.path.exists(out):
                        msg = f"측정 프로세스가 비정상 종료 (종료 코드 {rk}, 자세한 내용은 {log}.log)"
                        _json.dump({"_hub_meta": {k: {"repo": HM.REGISTRY[k]["repo"], "error": msg}}},
                                  open(out, "w", encoding="utf-8"), ensure_ascii=False)
                        print(f"실패: {k} {msg}", flush=True)
            if rc == 0:
                run(["tools/allpub_table.py"], log)
        elif step == "speed":  # CPU 만으로 속도 (합성 채팅 문장 1,000개, 양자화 없음). 다 재면 받은 모델 캐시를 지운다
            need("ner_v16_distill/config.json")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            keys_ = sys.argv[3] if len(sys.argv) > 3 else "all"
            open(os.path.join(ROOT, "eval_allpub_speed.log"), "w", encoding="utf-8").close()
            run(["tools/speed_hub.py", "--ours", "m8=./ner_v16_distill", "--hub-reg", keys_, "--threads", "4", "--purge",
                 "--out", os.path.join(ROOT, "results", "allpub_speed.json")], "eval_allpub_speed")
        elif step == "clean":  # 받은 공개 모델 캐시만 지운다 (우리 모델·데이터는 건드리지 않음)
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            import hub_models as HM
            for k in HM.REGISTRY:
                HM.purge(k)
            print("공개 모델 캐시를 지웠습니다.")
        else:
            raise SystemExit("사용법: steps.py allpub check | run [키,키,...] | speed [키,...] | clean")
    elif job == "missedllm":  # 놓친 이름이 B·C 학습 모델에서 나오는지 (최종 구성 데이터 ksef_m8, Qwen2.5-0.5B). 측정만
        out, gold = D + r"\ksef_m8", D + r"\gold_missed\gold_train.json"
        if step == "gold":  # 1) 학습 구간에서 사람이 확인한 정답(R2, R3, 놓친 이름 정답)을 한 파일로
            need(os.path.join(out, "stats.json"))
            golds = [D + r"\gold3\gold.json", D + r"\gold4\gold.json", D + r"\gold_train\gold_train.json"]
            run(["tools/missed_gold_merge.py", "--src", out, "--golds", ",".join(golds), "--out", gold], "missedllm_gold")
        elif step == "run":  # 2) B·C 는 시드 3개, A 는 비교용으로 시드 1개. 끊기면 같은 명령으로 이어서 (끝난 것은 건너뜀)
            need(gold)
            base = ["run_all.py", "--profile", "kakao", "--abc-dir", out, "--models", "qwen2.5-0.5b", "--missed-gold", gold,
                    "--ner-metrics", "./ner_v16_distill/ner_metrics.json", "--micro-batch", "2"]
            rc = run(base + ["--datasets", "BC"], "missedllm_run")
            if rc == 0:
                run(base + ["--datasets", "A", "--seeds", "1"], "missedllm_run")
        else:
            raise SystemExit("사용법: steps.py missedllm gold | run")
    elif job == "llm3b":  # 더 큰 언어 모델(Qwen2.5-3B)에서도 같은 결과인지: A·B·C 각 시드 1개, 놓친 이름 공격 포함. 측정만
        out, gold = D + r"\ksef_m8", D + r"\gold_missed\gold_train.json"
        need(os.path.join(out, "stats.json"))
        need(gold)  # steps.py missedllm gold 로 만든 것
        run(["run_all.py", "--profile", "kakao", "--abc-dir", out, "--models", "qwen2.5-3b", "--seeds", "1", "--missed-gold", gold,
             "--ner-metrics", "./ner_v16_distill/ner_metrics.json", "--micro-batch", "1"], "llm3b_run")
    elif job == "paperfix":  # 논문 보강용 숫자를 한 번에 (재기만 하고 고르지 않음, 숫자만 출력). 자세한 항목은 tools/paper_fix.py
        if step not in ("numbers", "names", "int8", "curve", "factor", "facts", "forms", "basectl", "particle", "batchim", "residual"):
            raise SystemExit("사용법: steps.py paperfix numbers | names [카카오톡 내보내기 파일·폴더] | int8 | curve | factor | facts | forms | "
                             "basectl [train] | particle [all] | batchim [data] [all] [extract] | residual [train]")
        log = "eval_paperfix_" + step
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        if step == "basectl":  # 추출 공격의 대조군: 미세 조정하지 않은 기반 모델에 같은 표적·같은 문맥 (+ train: 원본으로 한 번 학습해 같은 표)
            out, gold = D + r"\ksef_m8", D + r"\gold_missed\gold_train.json"
            need(os.path.join(out, "stats.json"))
            cmd = ["tools/base_control.py", "--abc-dir", out, "--micro-batch", "2"]
            if os.path.exists(gold):
                cmd += ["--missed-gold", gold]
            if len(sys.argv) > 3 and sys.argv[3] == "train":
                cmd += ["--train", "qwen2.5-0.5b"]
            if len(sys.argv) > 4:  # 직접 넣은 연락처 목록 파일 (PC 안): 연락처 추출률을 넣은 값과 그 밖으로 나눔, 연락처는 전부 잰다
                cmd += ["--split", sys.argv[4], "--probe-n", "1000"]
            run(cmd, log)
            return
        if step == "batchim":  # 가명의 받침 맞춤 효과: C 받침 맞춤 / C0 받침 무시 / CX 받침 반대 (3에폭 PPL, 모델은 저장 안 함)
            out, gold = D + r"\ksef_m8", D + r"\gold_missed\gold_train.json"  # data = 데이터 통계만, all = 세 모델, extract = 20에폭 추출도
            need(os.path.join(out, "stats.json"))
            cmd = ["tools/batchim_ablation.py", "--abc-dir", out, "--micro-batch", "2"]
            opts = sys.argv[3:]
            if "data" in opts:
                cmd += ["--data-only"]
            if "all" in opts:
                cmd += ["--models", "all"]
            if "extract" in opts:
                cmd += ["--extract"] + (["--missed-gold", gold] if os.path.exists(gold) else [])
            run(cmd, log)
            return
        if step == "residual":  # 인명 추출 위치 100곳을 '같은 이름이 B·C 학습 데이터에 남은 횟수'와 '정답 대조'로 나눠 센다 (train: 0.5B 로 A·B·C 학습해 층별 추출률)
            out, gold = D + r"\ksef_m8", D + r"\gold_missed\gold_train.json"
            need(os.path.join(out, "stats.json"))
            cmd = ["tools/residual_probe.py", "--abc-dir", out, "--micro-batch", "2"]
            if os.path.exists(gold):
                cmd += ["--missed-gold", gold]
            if len(sys.argv) > 3 and sys.argv[3] == "train":
                cmd += ["--train", "qwen2.5-0.5b"]
            run(cmd, log)
            return
        if step == "particle":  # 인명 바로 뒤 조사 위치의 PPL: 논문 설정으로 3에폭까지만 다시 학습해 잰다 (모델은 저장하지 않음). all = 세 모델
            out = D + r"\ksef_m8"
            need(os.path.join(out, "stats.json"))
            cmd = ["tools/particle_ppl.py", "--abc-dir", out, "--micro-batch", "2"]
            if len(sys.argv) > 3 and sys.argv[3] == "all":
                cmd += ["--models", "all"]
            run(cmd, log)
            return
        cmd = ["tools/paper_fix.py", step]
        if step not in ("numbers", "facts"):
            need("ner_v16_distill/config.json")
        if step == "names" and len(sys.argv) > 3:  # 보낸 사람 이름 기준선 (이름은 어디에도 남기지 않고 수만 센다)
            if not os.path.exists(sys.argv[3]):
                raise SystemExit(f"{sys.argv[3]} 가 없습니다. 내보내기 파일이나 폴더의 경로를 확인하세요.")
            cmd += ["--speakers", sys.argv[3]]
        if step == "int8":  # CPU 만으로
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        run(cmd, log)
    elif job == "strata":  # 정답 세트의 층별 가중 보정 (이름 든 줄을 많이 뽑은 영향을 되돌림). 측정만, 고르지 않음
        sets6 = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json",
                 f"R3={D}\\ksef_clean|{D}\\gold4\\gold.json", f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json",
                 f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json", f"P3={D}\\ext_kakao|{D}\\ext_gold3\\gold.json"]
        if step == "find":  # 1) 정답 줄을 뽑을 때 쓴 --abc 폴더를 seed 로 재현해 찾는다
            run(["tools/strata_find.py", "--sets", ",".join(sets6), "--root", D,
                 "--out", os.path.join(ROOT, "results", "strata_find.json")], "strata_find")
        elif step == "final":  # 2) 최종 구성(M8)을 찾은 폴더로 보정해 잰다: steps.py strata final R1=ksef_v5,R2=ksef_v7,...
            need("ner_v16_distill/config.json")
            if len(sys.argv) < 4:
                raise SystemExit("사용법: steps.py strata final R1=폴더,R2=폴더,... (strata find 에서 재현된 폴더만)")
            pick = dict(x.split("=", 1) for x in sys.argv[3].split(","))
            strata = ",".join(f"{k}={D}\\{v}" for k, v in pick.items())
            sets = [x + "|all" for x in sets6 if x.split("=", 1)[0] in pick]
            run(["tools/final_compare.py", "--ours", "v16=./ner_v16_distill", "--sets", ",".join(sets), "--strata", strata,
                 "--bootstrap", "0", "--out", os.path.join(ROOT, "results", "final_strata.json")], "eval_final_strata")
        elif step == "blind":  # 3) 칠하지 않은 화면으로 정답 달기: 연구 대화방에서 '이름이 안 잡힌 줄'만 새로 300줄 (기존 정답 줄 제외)
            golds = [g for g in sorted(glob.glob(D + r"\gold*\gold.json")) if "gold_blind" not in g]
            run(["tools/gold_label.py", "--src", D + r"\ksef_clean", "--abc", D + r"\ksef_v7", "--from-split", "train",
                 "--n", "300", "--name-ratio", "0", "--all-test", "--blank", "--seed", "11",
                 "--exclude", ",".join(golds), "--out", D + r"\gold_blind"], "strata_blind")
            print("C:\\ksef_data\\gold_blind\\gold_label.html 을 열어, 칠해진 것 없이 줄마다 이름을 직접 표시하고 저장 (gold.json 을 같은 폴더에)")
        elif step == "blindeval":  # 4) 칠하지 않고 단 정답에서 최종 구성(M8)을 한 번 잰다 (측정만)
            need("ner_v16_distill/config.json")
            need(D + r"\gold_blind\gold.json")
            run(["tools/final_compare.py", "--ours", "v16=./ner_v16_distill",
                 "--sets", f"B={D}\\ksef_clean|{D}\\gold_blind\\gold.json|all", "--strata", f"B={D}\\ksef_v7",
                 "--bootstrap", "0", "--out", os.path.join(ROOT, "results", "final_blind.json")], "eval_final_blind")
        else:
            raise SystemExit("사용법: steps.py strata find | final R1=폴더,... | blind | blindeval")
    elif job == "missprobe":  # 최종 구성이 놓친 이름을 종류별로 세고, 참여자 이름 씨앗·앞 발화 문맥을 미리 재 본다 (개발용 세트만)
        need("ner_v16_distill/config.json")
        sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all"]  # 확인용 R3·P2·P3 는 넣지 않는다
        sets = [x for x in sets if os.path.exists(x.split("|")[1])]
        cmd = ["tools/miss_probe.py", "--model", "./ner_v16_distill", "--sets", ",".join(sets), "--ctx-sets", "R1,R2",
               "--out", os.path.join(ROOT, "eval_miss_probe.json")]
        if step:  # 보낸 사람 이름이 든 카카오톡 내보내기 파일·폴더 (없으면 참여자 이름 부분만 건너뜀)
            if not os.path.exists(step):
                raise SystemExit(f"{step} 가 없습니다. 내보내기 파일이나 폴더의 경로를 확인하세요.")
            cmd += ["--speakers", step]
        open(os.path.join(ROOT, "eval_miss_probe.log"), "w", encoding="utf-8").close()
        run(cmd, "eval_miss_probe")
    elif job == "lexprobe":  # 이름 목록(공개 말뭉치에서 만든 6천여 개)을 최종 구성에 더하면 재현율이 오르는지 (개발용 세트만, 학습 없음)
        # 고르는 규칙 (결과를 보기 전에 정함): 13가지 구성 중 R1·R2·P1 모두에서 재현율이 최종 구성보다 낮지 않고 정밀도 하락이 0.03 이내인 것
        #   가운데 세 세트 평균 재현율이 가장 높은 것 (같으면 평균 F1, 그래도 같으면 확률 기준이 높은 것).
        # 진행 조건: 고른 구성의 P1 재현율이 0.02 이상 오르고 세 세트 평균 F1 이 최종 구성 이상. 아니면 이름 목록은 쓰지 않는다.
        # 확인용 세트(R3·P2·P3)는 여기서 재지 않는다.
        lex = D + r"\names\names_generic.json"
        need("ner_v16_distill/config.json")
        need(lex)
        sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all"]
        for x in sets:
            need(x.split("|")[1])
        open(os.path.join(ROOT, "eval_lex_probe.log"), "w", encoding="utf-8").close()
        run(["tools/miss_probe.py", "--model", "./ner_v16_distill", "--sets", ",".join(sets), "--lexicon", lex, "--lexicon-only",
             "--out", os.path.join(ROOT, "eval_lex_probe.json")], "eval_lex_probe")
    elif job == "pack":  # 최종 모델(M8)을 설정·확인값·설명서와 함께 파일 하나로 묶는다 (PC 안 C:\ksef_data\release, 저장소 밖)
        # 사용법: steps.py pack [fp16] [public]
        #   기본은 local-only (본인 기기 전용). 국립국어원 모두의 말뭉치로 학습한 모델이라, 말뭉치 누리집에서 결과물 공개
        #   승인을 받은 뒤에만 public 을 붙여 공개 배포용으로 다시 묶는다. 학습 자료는 어느 쪽에도 들어가지 않는다 (가중치·토크나이저만).
        #   이용 조건 CC BY-NC-SA 4.0: 바탕 모델·KLUE 가 동일조건(SA), 학습에 쓴 SmileStyle 이 비영리(NC) 조건이라 가장 좁은 쪽을 따름.
        #   fp16: 가중치 16비트(크기 절반).
        need("ner_v16_distill/config.json")
        opts = sys.argv[2:]
        fp16, public = "fp16" in opts, "public" in opts
        out = D + r"\release\m8" + ("-fp16" if fp16 else "") + ".kodeid"
        open(os.path.join(ROOT, "pack_m8.log"), "w", encoding="utf-8").close()
        run(["tools/pack_model.py", "--model", "./ner_v16_distill", "--name", "m8", "--card", "tools/model_cards/m8.md",
             "--out", out, "--device", "cuda", "--check", "2000"]
            + (["--public", "--license", "CC BY-NC-SA 4.0",
                "--note", "국립국어원의 결과물 공개 승인을 받아 배포한다. 학습 자료는 포함하지 않으며 재배포하지 않는다."] if public else
               ["--note", "국립국어원 모두의 말뭉치로 학습한 모델: 결과물 공개 승인 전에는 본인 기기에서만 쓴다."])
            + (["--fp16"] if fp16 else []), "pack_m8")
    elif job == "backup":  # 숫자만 든 결과 파일을 iCloud Drive(또는 지정한 폴더)로 복사. 원본은 그대로 둔다
        run(["tools/backup_results.py", "--src", D] + sys.argv[2:], "backup")
    elif job == "publish":  # 묶은 모델 파일을 Hugging Face 모델 저장소에 올린다. 먼저 터미널에서 직접 hf auth login (키는 채팅에 붙이지 않는다)
        # 사용법: steps.py publish <저장소 이름, 예: 계정/kodeid-m8> [fp16] [private]   'pack public' 으로 묶은 파일만 올라간다 (승인 뒤).
        if not step or "/" not in step:
            raise SystemExit("사용법: steps.py publish <계정/저장소 이름> [fp16] [private]")
        rest = sys.argv[3:]
        out = D + r"\release\m8" + ("-fp16" if "fp16" in rest else "") + ".kodeid"
        need(out)
        open(os.path.join(ROOT, "publish_m8.log"), "w", encoding="utf-8").close()
        run(["tools/publish_model.py", "--file", out, "--repo", step] + (["--private"] if "private" in rest else []), "publish_m8")
    elif job == "regexcheck":  # 정규표현식(전화번호·이메일·주민번호)이 연구 대화방에서 찾는 개수: 처음 규칙과 넓힌 규칙 (개수만, 모델 불필요)
        # 넓힌 규칙(유선 전화 포함)으로 바꿔도 대화방의 탐지 수가 같으면, 언어 모델 실험에 쓴 비식별화 데이터는 그대로다.
        need(D + r"\ksef_clean")
        open(os.path.join(ROOT, "eval_regex.log"), "w", encoding="utf-8").close()
        run(["tools/regex_eval.py", "--chat", D + r"\ksef_clean", "--pseudo"], "eval_regex")
    elif job == "cover":  # 비식별화 기준 재현율(이름의 모든 글자가 가려진 비율): 최종 구성 그대로, 여섯 세트 (지표만 더 냄, 고르지 않음)
        need("ner_v16_distill/config.json")
        sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                f"R3={D}\\ksef_clean|{D}\\gold4\\gold.json|all",
                f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all",
                f"P3={D}\\ext_kakao|{D}\\ext_gold3\\gold.json|all"]
        sets = [x for x in sets if os.path.exists(x.split("|")[1])]
        open(os.path.join(ROOT, "eval_cover.log"), "w", encoding="utf-8").close()
        run(["tools/miss_probe.py", "--model", "./ner_v16_distill", "--sets", ",".join(sets), "--cover-only",
             "--out", os.path.join(ROOT, "eval_cover.json")], "eval_cover")
    elif job == "pubrecall":  # 공개 대화 재현율 확보: 개발용 P1 에서 미리 정한 규칙으로 고른 결합을 최종 구성과 같은 처리로 잰다
        # 고른 규칙 (P1 만 보고 정함): 저장된 3,779가지 결합 중 P1 재현율 0.92 이상에서 정밀도가 가장 높은 것 (같으면 모델 수가 적은 것)
        #   -> 평균 ps+v14+v20 @0.7. 기준값·전파·걸러내기는 더 조정하지 않는다.
        # 진행 조건 (결과를 보기 전에 정함): (1) R1·R2 에서 P >= 0.8, R >= 0.9 유지
        #   (2) P1·P2 모두에서 '+ 대화 단위 판단' 행의 재현율이 v16 최종 구성보다 0.03 이상 높고 정밀도 하락은 0.05 이내
        # P2 는 진행 여부만 정하는 데 쓴다 (고르기에 쓰지 않음). P3·R3 는 여기서 재지 않고 마지막 확인에 한 번만 쓴다.
        pool = "ps=./ner_v13_ps,v14=./ner_v14_sns,v20=./ner_v20_msgreal"
        if step == "check":
            for m in ("ner_v16_distill", "ner_v13_ps", "ner_v14_sns", "ner_v20_msgreal"):
                need(m + "/config.json")
            sets = [f"R1={D}\\ksef_clean|{D}\\gold\\gold.json|all", f"R2={D}\\ksef_clean|{D}\\gold3\\gold.json|all",
                    f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all"]
            for x in sets:
                need(x.split("|")[1])
            open(os.path.join(ROOT, "eval_pubrecall_check.log"), "w", encoding="utf-8").close()
            run(["tools/final_compare.py", "--ours", "v16=./ner_v16_distill", "--avg", "T=ps+v14+v20", "--pool", pool,
                 "--avg-thresh", "0.7", "--sets", ",".join(sets), "--bootstrap", "2000",
                 "--out", os.path.join(ROOT, "eval_pubrecall_check.json")], "eval_pubrecall_check")
        else:
            raise SystemExit("사용법: steps.py pubrecall check")
    elif job == "ceiling":  # 공개 대화에서 재현율 0.9 가 '어떤 조합으로든' 가능한지 (모든 모델·낮은 기준값·합집합까지, 분석만)
        cands = [("n11", "ner_v11_nikl"), ("ps", "ner_v13_ps"), ("v14", "ner_v14_sns"), ("v15", "ner_v15_mix"),
                 ("v16", "ner_v16_distill"), ("v17", "ner_v17_names"), ("v19", "ner_v19_msg"), ("v20", "ner_v20_msgreal")]
        models = ",".join(f"{k}=./{v}" for k, v in cands if os.path.exists(os.path.join(ROOT, v, "config.json")))
        sets = [f"P1={D}\\ext_kakao|{D}\\ext_gold\\gold.json|all", f"P2={D}\\ext_kakao|{D}\\ext_gold2\\gold.json|all"]
        js = os.path.join(ROOT, "eval_ceiling.json")
        open(os.path.join(ROOT, "eval_ceiling.log"), "w", encoding="utf-8").close()
        run(["tools/combo_search.py", "--models", models, "--sets", ",".join(sets), "--goal", "0.9,0.7", "--top", "5", "--out", js],
            "eval_ceiling", show=False)
        for st in ("P2", "P1"):
            print(f"\n===== {st}: 재현율 0.9 이상인 조합을 정밀도 순으로 (없으면 가장 가까운 것) =====", flush=True)
            run(["tools/combo_query.py", "--json", js, "--sets", st, "--min-r", "0.9", "--min-p", "0", "--rank", f"{st}:P", "--top", "8"],
                "eval_ceiling")
            print(f"--- {st}: 재현율 순 (재현율의 끝) ---", flush=True)
            run(["tools/combo_query.py", "--json", js, "--sets", st, "--min-r", "0", "--min-p", "0", "--rank", f"{st}:R", "--top", "5"],
                "eval_ceiling")
    elif job == "lexicon":  # 대화방과 상관없는 이름 목록(공개 말뭉치)으로 재현율 보강
        lex = D + r"\names\names_generic.json"
        if step == "build":
            need(EX + r"\nikl2020.jsonl")
            run(["tools/make_generic_names.py", "--nikl", EX + r"\nikl2020.jsonl", "--klue", "--out", lex], "lexicon_build")
        elif step == "eval":
            need(lex)
            need("ner_v11_nikl/config.json")
            eval_dev([("r", "ner_v7_chatreal"), ("n", "ner_v11_nikl")], "eval_lexicon_dev",
                     ["--trim", "A", "--lexicon", lex, "--lexicon-model", "n", "--lexicon-thresh", "0.05,0.1,0.2,0.3,0.5",
                      "--breakdown", "--bootstrap", "2000", "--bootstrap-ref", "n (sentence) NER + 필터"])
        elif step == "ext":  # 공개 대화에서 한 번만 (기준값은 eval 에서 규칙으로 고른 하나)
            if len(sys.argv) < 4:
                raise SystemExit("사용법: steps.py lexicon ext <기준값>")
            log = "eval_lexicon_ext"
            open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
            run(["tools/eval_gold.py", "--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all",
                 "--ner", "r=./ner_v7_chatreal,n=./ner_v11_nikl", "--trim", "A", "--lexicon", lex, "--lexicon-model", "n",
                 "--lexicon-thresh", sys.argv[3]], log)
        else:
            raise SystemExit("사용법: steps.py lexicon build|eval|ext <기준값>")
    elif job == "room":  # 새 모델을 우리 채팅방 정답에서 이름 사전 있음/없음으로 비교
        if not step:
            raise SystemExit("사용법: steps.py room <모델 폴더 이름> [끝말 정리 A|B|C]   예: steps.py room ner_v11_nikl A")
        need(step + "/config.json")
        trim = sys.argv[3] if len(sys.argv) > 3 else None
        eval_dev([("v2", "ner_v2_chat"), ("m4", "ner_v5_mix2"), ("n", step)], "eval_room_" + step + ("_trim" + trim if trim else ""),
                 ["--names", NAMES, "--avg", "v2+m4,v2+n", "--avg-thresh", "0.6"] + (["--trim", trim] if trim else []))
    elif job == "final":  # 고른 설정을 새 평가 세트(gold2)와 공개 대화에서 한 번만 잰다. 끝말 정리 없이 한 번, 있게 한 번.
        if len(sys.argv) < 4:
            raise SystemExit("사용법: steps.py final <모델 폴더 이름> <끝말 정리 A|B|C>")
        model, trim = step, sys.argv[3]
        need(model + "/config.json")
        log = "eval_final_" + model
        open(os.path.join(ROOT, log + ".log"), "w", encoding="utf-8").close()
        test = ["--src", D + r"\ksef_clean", "--gold", D + r"\gold2\gold.json", "--split", "test"]
        ext = ["--src", D + r"\ext_kakao", "--gold", D + r"\ext_gold\gold.json", "--split", "all"]
        room = ["--ner", f"v2=./ner_v2_chat,m4=./ner_v5_mix2,n=./{model}", "--names", NAMES, "--avg", "v2+m4,v2+n", "--avg-thresh", "0.6"]
        unseen = ["--ner", f"r=./ner_v7_chatreal,n=./{model}"]
        for title, args in (("[우리 채팅방 새 평가 세트] 끝말 정리 없음", test + room),
                            (f"[우리 채팅방 새 평가 세트] 끝말 정리 {trim}", test + room + ["--trim", trim]),
                            ("[공개 대화, 사전 없음] 끝말 정리 없음", ext + unseen),
                            (f"[공개 대화, 사전 없음] 끝말 정리 {trim}", ext + unseen + ["--trim", trim])):
            print(f"\n===== {title} =====", flush=True)
            with open(os.path.join(ROOT, log + ".log"), "a", encoding="utf-8") as f:
                f.write(f"\n===== {title} =====\n")
            run(["tools/eval_gold.py"] + args, log)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
