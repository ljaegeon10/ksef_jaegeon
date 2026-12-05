# -*- coding: utf-8 -*-
"""모델 파일(.kodeid) 만들기·읽기. 모델 폴더 하나를 설정·확인값·설명서와 함께 파일 하나로 묶는다.

파일 안 (zip 형식)
  manifest.json   이름, 최종 구성의 설정(기준값·전파·배제), 배포 가능 여부와 조건, 파일별 크기·SHA-256
  MODEL_CARD.md   모델 설명서
  model/...       가중치(safetensors)와 토크나이저

담는 파일은 아래 ALLOW 의 것뿐이다. 학습 기록·중간 저장·평가 결과는 담지 않는다.
config.json 등에 남은 학습 PC 의 폴더 경로(사용자 이름이 들어갈 수 있음)는 지우고 담는다.
가중치는 safetensors 만 받는다 (pickle 형식은 불러올 때 코드가 실행될 수 있어 배포에 쓰지 않는다).
"""
import datetime
import hashlib
import json
import os
import shutil
import tempfile
import zipfile

FORMAT, VERSION = "kodeid-model", 1
WEIGHTS = "model.safetensors"
ALLOW = ("config.json", WEIGHTS, "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
         "added_tokens.json", "ksef_ner.json")
DEFAULT_SETTINGS = {"thresh": 0.8, "prop": [3, 0.5], "drop": [5, 0.3], "max_len": 256}
_PATH_KEYS = ("_name_or_path", "name_or_path", "tokenizer_file")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _clean_json(name, raw, base_model):
    """작은 설정 파일에서 학습 PC 의 경로를 지운다."""
    d = json.loads(raw.decode("utf-8"))
    if name == "ksef_ner.json":
        d = {"input_mode": d.get("input_mode", "char")}
    else:
        for k in _PATH_KEYS:
            d.pop(k, None)
        if name == "config.json" and base_model:
            d["_name_or_path"] = base_model
    return json.dumps(d, ensure_ascii=False, indent=1).encode("utf-8")


def _half_weights(src, dst):
    """실수 가중치를 16비트로 줄여 저장한다 (파일 크기 절반). -> 매개변수 수."""
    from safetensors.torch import load_file, save_file
    sd = load_file(src)
    n = sum(v.numel() for v in sd.values())
    save_file({k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}, dst, metadata={"format": "pt"})
    return n


def _count_params(path):
    from safetensors import safe_open
    n = 0
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            c = 1
            for x in f.get_slice(k).get_shape():
                c *= x
            n += c
    return n


def pack(model_dir, out, name, card, settings=None, public=False, license="", note="", base_model="klue/roberta-large",
         fp16=False, version="1.0"):
    """모델 폴더 -> 파일 하나. -> manifest (dict)."""
    if not os.path.exists(os.path.join(model_dir, WEIGHTS)):
        raise SystemExit(f"{model_dir} 에 {WEIGHTS} 가 없습니다 (pickle 형식 pytorch_model.bin 은 받지 않습니다).")
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        raise SystemExit(f"{model_dir} 에 config.json 이 없습니다.")
    if public and not license:
        raise SystemExit("공개 배포용(public)으로 묶으려면 이용 조건(license)을 적어야 합니다.")
    tmp = tempfile.mkdtemp(prefix="kodeid_pack_")
    try:
        files, src = {}, {}
        for fn in ALLOW:
            p = os.path.join(model_dir, fn)
            if not os.path.exists(p):
                continue
            q = os.path.join(tmp, fn)
            if fn == WEIGHTS:
                if fp16:
                    params = _half_weights(p, q)
                else:
                    q, params = p, _count_params(p)
            else:
                raw = open(p, "rb").read()
                open(q, "wb").write(_clean_json(fn, raw, base_model) if fn.endswith(".json") and fn != "tokenizer.json"
                                    else raw)
            src[fn] = q
            files[fn] = {"size": os.path.getsize(q), "sha256": sha256_file(q)}
        man = {"format": FORMAT, "format_version": VERSION, "name": name, "version": version,
               "created": datetime.date.today().isoformat(), "base_model": base_model,
               "settings": dict(DEFAULT_SETTINGS, **(settings or {})),
               "distribution": {"public": bool(public), "license": license, "note": note},
               "weights": {"dtype": "float16" if fp16 else "float32", "parameters": params},
               "files": files}
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(man, ensure_ascii=False, indent=1), zipfile.ZIP_DEFLATED)
            z.writestr("MODEL_CARD.md", card, zipfile.ZIP_DEFLATED)
            for fn, q in src.items():
                z.write(q, "model/" + fn, zipfile.ZIP_STORED if fn == WEIGHTS else zipfile.ZIP_DEFLATED)
        return man
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def read_manifest(path):
    with zipfile.ZipFile(path) as z:
        man = json.loads(z.read("manifest.json").decode("utf-8"))
    if man.get("format") != FORMAT:
        raise ValueError(f"{path}: 비식별화 모델 파일이 아닙니다.")
    if man.get("format_version", 0) > VERSION:
        raise ValueError(f"{path}: 더 새로운 형식의 모델 파일입니다. 라이브러리를 새 버전으로 바꾸세요.")
    return man


def read_card(path):
    with zipfile.ZipFile(path) as z:
        return z.read("MODEL_CARD.md").decode("utf-8")


def extract(path, cache_dir=None):
    """모델 파일 -> (풀어 놓은 모델 폴더, manifest). 처음 한 번만 풀고 SHA-256 을 확인한다.
    풀어 놓는 곳: cache_dir 또는 ~/.cache/kodeid/<이름>-<확인값 앞 12자리>."""
    man = read_manifest(path)
    key = hashlib.sha256(json.dumps(man["files"], sort_keys=True).encode()).hexdigest()[:12]
    root = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "kodeid")
    d = os.path.join(root, f"{man['name']}-{key}")
    if os.path.exists(os.path.join(d, ".ok")):
        return d, man
    os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for fn, info in man["files"].items():
            if fn not in ALLOW:  # 목록에 없는 이름(경로 조작 포함)은 풀지 않는다
                raise ValueError(f"{path}: 허용되지 않은 파일 {fn!r}")
            q = os.path.join(d, fn)
            with z.open("model/" + fn) as s, open(q, "wb") as t:
                shutil.copyfileobj(s, t, 1 << 20)
            if os.path.getsize(q) != info["size"] or sha256_file(q) != info["sha256"]:
                os.remove(q)
                raise ValueError(f"{path}: {fn} 의 확인값(SHA-256)이 다릅니다. 파일이 손상되었거나 바뀌었습니다.")
    open(os.path.join(d, ".ok"), "w").close()
    return d, man
