#!/usr/bin/env python3
"""모델 폴더를 배포용 파일 하나(.kodeid)로 묶고, 묶은 파일이 원래 폴더와 같은 결과를 내는지 확인한다. 숫자만 출력.

  python tools/pack_model.py --model ./ner_v16_distill --name m8 --card tools/model_cards/m8.md --out C:\\ksef_data\\release\\m8.kodeid
  python tools/pack_model.py ... --fp16         # 가중치를 16비트로 (파일 크기 절반, 결과 일치율을 함께 확인)
  python tools/pack_model.py ... --public --license "CC BY-NC-SA 4.0"   # 공개 배포가 허용된 모델일 때만

기본은 '이 기기 밖으로 배포하지 않음'(local-only)으로 적힌다. 공개 배포용으로 적으려면 --public 과 --license 를 함께 준다.
학습 자료는 파일에 들어가지 않는다 (가중치·토크나이저만). 실제 이름을 학습한 모델은 --public 으로 묶지 말 것.
확인(--check N): 채팅 말투 합성 문장 N 줄(가상 이름, 실제 대화 아님)을 원래 폴더의 모델과 파일에서 불러온 모델에 넣어
  줄 단위로 탐지 결과가 같은 비율을 낸다. 파일은 임시 폴더에 풀어 확인하고 지운다.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from pipeline import bundle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="모델 폴더 (config.json, model.safetensors, 토크나이저)")
    ap.add_argument("--name", required=True, help="모델 이름 (영문·숫자)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", required=True, help="모델 설명서(.md)")
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--prop", default="3,0.5", help="전파: 횟수,비율 (끄려면 off)")
    ap.add_argument("--drop", default="5,0.3", help="배제: 횟수,비율 (끄려면 off)")
    ap.add_argument("--base-model", default="klue/roberta-large")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--public", action="store_true", help="공개 배포가 허용된 모델")
    ap.add_argument("--license", default="")
    ap.add_argument("--note", default="", help="배포 조건 설명 (학습 자료의 이용 조건 등)")
    ap.add_argument("--check", type=int, default=500, help="결과 일치 확인에 쓸 합성 문장 수 (0 이면 확인 안 함)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    pair = lambda s: None if s == "off" else [int(s.split(",")[0]), float(s.split(",")[1])]
    man = bundle.pack(a.model, a.out, a.name, open(a.card, encoding="utf-8").read(),
                      settings={"thresh": a.thresh, "prop": pair(a.prop), "drop": pair(a.drop)},
                      public=a.public, license=a.license, note=a.note, base_model=a.base_model, fp16=a.fp16,
                      version=a.version)
    digest = bundle.sha256_file(a.out)
    open(a.out + ".sha256", "w", encoding="utf-8").write(f"{digest}  {os.path.basename(a.out)}\n")
    res = {"file": os.path.basename(a.out), "size_mb": round(os.path.getsize(a.out) / 2 ** 20, 1), "sha256": digest,
           "files": len(man["files"]), "parameters": man["weights"]["parameters"], "dtype": man["weights"]["dtype"],
           "settings": man["settings"], "public": man["distribution"]["public"]}
    print(f"묶음 완료: {res['file']}  {res['size_mb']} MB  파일 {res['files']}개  매개변수 {res['parameters']:,}  "
          f"가중치 {res['dtype']}")
    print(f"SHA-256 {digest}")
    print("배포: " + ("공개 가능 (" + a.license + ")" if a.public else "이 기기 밖으로 배포하지 않음 (local-only)"))

    if a.check:
        from pi_bench import synth_with_gold
        from pipeline.deid_api import Deidentifier
        lines = [t for t, _ in synth_with_gold(a.check, seed=7)]
        lines += ["연락은 010-1234-5678 로", "메일 주소는 test.user@example.com", "번호 02-123-4567 / 900101-1234567"]
        tmp = tempfile.mkdtemp(prefix="kodeid_check_")
        try:
            A = Deidentifier(a.model, thresh=a.thresh, prop=pair(a.prop), drop=pair(a.drop), device=a.device).find(lines)
            d = Deidentifier.from_file(a.out, cache_dir=tmp, device=a.device)
            B = d.find(lines)
            same = sum(x == y for x, y in zip(A, B))
            na, nb = sum(len(x) for x in A), sum(len(x) for x in B)
            res.update(check_lines=len(lines), same_lines=same, spans_folder=na, spans_file=nb)
            print(f"결과 일치: {same} / {len(lines)} 줄 (탐지 구간 수: 폴더 {na}, 파일 {nb})")
            del d
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
