#!/usr/bin/env python3
"""Hugging Face에 공개된 한국어 개인정보(인명) 탐지 모델을 모두 같은 방식으로 불러 '사람 이름 구간'만 뽑는다 (비교용).

  python tools/hub_models.py --list                 # 등록된 모델과 제외한 모델(이유) 목록
  python tools/hub_models.py --smoke sk,vm          # 짧은 합성 문장으로 불러지는지만 확인 (이름·대화 출력 없음)

- 모든 모델은 커밋(revision)을 고정해 받는다. 같은 명령이면 PC와 다른 컴퓨터에서 같은 가중치를 쓴다.
- 표지 꼴이 달라도 된다: B-/I-/E-/S-(BIOES), L-/U-(BILOU), 접미사형(PER-B), 접두사 없는 꼴.
- 성(SURNAME·LASTNAME)과 이름(GIVENNAME·FIRSTNAME)을 따로 내는 모델은 붙어 있는 두 구간을 한 이름으로 합친다
  (정답이 '김민수' 하나이므로). 별명 표지가 따로 있으면 이름에 포함한다 (정답 기준이 별명을 이름으로 셈).
- 입력은 최대 256토큰에서 자른다 (우리 모델 평가와 같은 조건).
- 원격 코드(trust_remote_code)가 필요한 모델은 고정한 커밋의 코드만 실행한다 (코드는 미리 읽어 확인함, REGISTRY 의 note).
"""
import argparse
import os
import sys

# 키 -> 설정. group: ko-pii(한국어 개인정보 전용) / multi-pii(다국어 개인정보) / ko-ner(일반 한국어 개체명) / paper(논문 표 5의 4종)
# kind: tc(토큰 분류) / onnx / gliner / gliner2
REGISTRY = {
    # --- 논문 표 5 의 4종 (eval_gold.HubTagger 와 같은 결과가 나와야 함) ---
    "sk": dict(repo="seungkukim/korean-pii-masking", rev="4986cd9e9201cf16723e2a541b33b5d33bfd68f1", kind="tc",
               person=["PS_NAME"], group="paper"),
    "vm": dict(repo="vmaca123/korean-pii-ner-v3", rev="ebee0847b166f16041bffc9e1521d895d360d02e", kind="tc",
               person=["NAME"], group="paper"),
    "leo": dict(repo="Leo97/KoELECTRA-small-v3-modu-ner", rev="bb9d562674e260712d9779f140ff5564a9e44d36", kind="tc",
                person=["PS"], group="paper"),
    "e5": dict(repo="Prakani-Harness/korean-pii-e5-base", rev="a308c54b4407819624a5661e31e162a269f39818", kind="tc",
               person=["private_person"], group="paper"),
    # --- 한국어 개인정보 전용 ---
    "sk2": dict(repo="seungkukim/korean-pii-masking-v2", rev="34f24094c01dd06fb17c62575a92bee58522b9ab", kind="tc",
                person=["PS_NAME"], group="ko-pii"),
    "veil": dict(repo="1T/veil-pii-ko-lite", rev="a8343030ef774ad78d6f0481a6877a971cef759d", kind="tc",
                 person=["PERSON"], group="ko-pii"),
    "veil3": dict(repo="kakao1513/veil-pii-ko-small-3", rev="262f0b3bdc1d5d2fed0e171ec26a6e985a034870", kind="tc",
                  person=["PERSON"], group="ko-pii"),
    "omed": dict(repo="OpenMed/OpenMed-PII-Korean-NomicMed-Large-395M-v1", rev="3fc3670a8d8a3cbd6690f1e8b38d601040bab113",
                 kind="tc", person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, group="ko-pii"),
    "omedq": dict(repo="OpenMed/OpenMed-PII-Korean-QwenMed-XLarge-600M-v1", rev="7195b82fbf766f417e21d61db6157ad61385f9de",
                  kind="tc", person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, group="ko-pii"),
    "pfk": dict(repo="Prakani-Harness/privacy-filter-korean", rev="e3706081aa61d8e49db75cd3f733bfa1ea074eb3", kind="tc",
                person=["private_person"], group="ko-pii"),
    "thaki": dict(repo="ThakiCloud/Thaki-KoPII-Guard-v1", rev="bbcb56c2919efc91c67cd89bfcff389beaa12f08", kind="tc",
                  person=["PERSON"], group="ko-pii"),
    "thaki2": dict(repo="ThakiCloud/Thaki-PII-NER-KoEn-v2-Preview", rev="9b4162364498a1f49bd94b3d442fc61c4dcd4f07", kind="tc",
                   person=["PERSON"], group="ko-pii"),
    "amoeba": dict(repo="amoeba04/koelectra-small-v3-privacy-ner", rev="9f4e2fd9e35b12bcdb5fc334ac31be4399cb4281", kind="tc",
                   person=["PER"], group="ko-pii"),
    "aton": dict(repo="atonlee/koelectra-ko-pii-ner", rev="1e75c01e707232401883cf364151bbe2e560c708", kind="tc",
                 person=["NAME"], group="ko-pii"),
    "komask": dict(repo="chungryeung/korean-pii-koelectra-small-ner-komask", rev="710c14544f44c5dfefbd056289f690c014c03c1a",
                   kind="tc", person=["PERSON"], group="ko-pii"),
    "ehd": dict(repo="ehd0309/ko-pii-public-v1", rev="2b975fbafafc3d6936a5ac62f6ae57137681e4c8", kind="tc",
                person=["person_name"], group="ko-pii"),
    "id4t": dict(repo="id4thomas/ko-pii-detector-ax-tokenclf", rev="dbadb1726c9bf99e80c8eff042b69c06e81c2142", kind="tc",
                 person=["PERSON"], group="ko-pii"),
    "kiyu": dict(repo="kiyuyeon/pii-ner-kcelectra", rev="cf4b4d54fe0c4168c2796a186ea4cb238b6557ca", kind="tc",
                 person=["NAME"], group="ko-pii"),
    "mrya": dict(repo="mryaryyev/xlm-roberta-base-pii-en-ko", rev="cd953f56fc291cd2fb6273721b31c8a729f5bfd6", kind="tc",
                 person=["PERSON"], group="ko-pii"),
    "nocz": dict(repo="noczero/pii-xlmr-bilingual", rev="3843a350c1a559db7e9b3131f1e7adfc8b0c26e0", kind="tc",
                 person=["PER"], group="ko-pii"),
    "sch4": dict(repo="schift-io/schift-ko-pii-v4", rev="733372320fd5fd855e0c18bac07d237095d2ecc6", kind="tc",
                 person=["private_person"], group="ko-pii"),
    "seong": dict(repo="seongyeon1/ko-pii-ner-roberta-base", rev="6d4685be52c021db6955483fc99329819f5affad", kind="tc",
                  person=["PERSON_NAME"], group="ko-pii"),
    "seong2": dict(repo="seongyeon1/ko-pii-ner-roberta-base-v2", rev="3659f8445df0a0686df313959109c36a9d0af18f", kind="tc",
                   person=["PERSON_NAME"], group="ko-pii"),
    "tbkd": dict(repo="townboy/kpfbert-kdpii", rev="21ebf057890808caa074c85af46088114391a344", kind="tc",
                 person=["PS_NAME", "PS_NICKNAME"], group="ko-pii"),
    "tbner": dict(repo="townboy/kpfbert-ner", rev="cd757b09b27e5ae64a95c66dd55882004526110c", kind="tc",
                  person=["NAME", "NICKNAME"], group="ko-pii"),
    "bcc": dict(repo="BCCard/MoAI-Privacy-Filter", rev="cbe1ba28aa96a0020611c4604d806edc45455654", kind="tc",
                person=["PERSON"], group="ko-pii"),
    "piilot": dict(repo="ParkJunSeong/PIILOT_NER_Model", rev="8bcef3f322c2c8974b35774a1f4ab358ddc071c1", kind="tc",
                   person=["p_nm"], group="ko-pii"),
    "yeah": dict(repo="yeah95/koelectra-pii-onnx", rev="5bc66299a328678ba04ed3996efce51959db5542", kind="onnx",
                 file="model.onnx", person=["PS"], group="ko-pii"),
    "cjk": dict(repo="CheezOne/pii-detector-chinese-japanese-korean-english-small",
                rev="333854f6b01cbf265590c5f34ddf7b97f8d6365f", kind="tc", person=["GIVENNAME", "SURNAME"], merge=True,
                group="multi-pii"),
    # --- 다국어 개인정보 ---
    "oai": dict(repo="openai/privacy-filter", rev="7ffa9a043d54d1be65afb281eddf0ffbe629385b", kind="tc",
                person=["private_person"], group="multi-pii"),
    "omml": dict(repo="OpenMed/privacy-filter-multilingual-v2", rev="0d0c0430fa386435ace1d9f842f0f966903a9ac8", kind="tc",
                 person=["FIRSTNAME", "LASTNAME", "MIDDLENAME"], merge=True, group="multi-pii"),
    "omnem": dict(repo="OpenMed/privacy-filter-nemotron-v2", rev="a04eea90487c9fedccc6eb6ec3ad98daf480e13a", kind="tc",
                  person=["first_name", "last_name"], merge=True, group="multi-pii"),
    "a4p": dict(repo="ai4privacy/llama-ai4privacy-multilingual-categorical-anonymiser-openpii",
                rev="83ef30d5e7c9d113ad80ce745b564cdd2320c5d5", kind="tc", person=["GIVENNAME", "SURNAME"], merge=True,
                group="multi-pii"),
    "nym": dict(repo="Wismut/nym-pii-multilingual", rev="0ed0242d67a30ca6a83e5f118506ff1e1daf83ca", kind="tc",
                person=["GIVEN_NAME", "SURNAME"], merge=True, group="multi-pii"),
    "glm": dict(repo="urchade/gliner_multi_pii-v1", rev="1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d", kind="gliner",
                person=["person"], group="multi-pii"),
    "glk": dict(repo="knowledgator/gliner-pii-large-v1.0", rev="f847f54fbc97ad6e78bfa20ed9c5e5d5c43327b9", kind="gliner",
                person=["person"], group="multi-pii"),
    "gln": dict(repo="nvidia/gliner-PII", rev="bd23e8ef4425fd04e34c5204ab49ffaa706eae79", kind="gliner",
                person=["person"], group="multi-pii"),
    "gl2": dict(repo="fastino/gliner2-privacy-filter-PII-multi", rev="bb79244e189b0b5ae62b0abe00922b5931800864",
                kind="gliner2", person=["person"], group="multi-pii"),
    # --- 일반 한국어 개체명 (참고) ---
    "jiyo": dict(repo="jiyobang/kor-naver-ner-name", rev="090abf8b67f3cb60c1343163c8d82e6fabae34a6", kind="tc",
                 person=["PER"], group="ko-ner"),
}

# 비교하지 않은 공개 모델과 이유 (--list 에 함께 보인다)
EXCLUDED = {}

ALIAS = {"B": "B", "I": "I", "E": "E", "S": "S", "L": "E", "U": "S", "M": "I"}


def parse_label(name):
    """'B-PER' / 'PER-B' / 'PER' -> (접두, 종류)."""
    if len(name) > 2 and name[1] == "-" and name[0] in ALIAS:
        return ALIAS[name[0]], name[2:]
    if len(name) > 2 and name[-2] == "-" and name[-1] in ALIAS:
        return ALIAS[name[-1]], name[:-2]
    return "", name


def spans_from_labels(text, offs, labels, person, merge=False):
    """토큰마다 표지 이름 -> 사람 이름 글자 구간. eval_gold.HubTagger 와 같은 규칙에 '성+이름 합치기'만 더함."""
    spans, cur = [], None
    for (s0, e0), lab in zip(offs, labels):
        if e0 <= s0:
            continue
        pre, kind = parse_label(lab)
        if kind in person:
            if cur is None or pre in ("B", "S") or s0 - cur[1] > 1 or kind != cur[2]:
                if cur:
                    spans.append(cur)
                cur = [s0, e0, kind]
            else:
                cur[1] = e0
            if pre in ("E", "S"):
                spans.append(cur)
                cur = None
        elif cur:
            spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    out = []
    for s, e, k in spans:
        if merge and out and k != out[-1][2] and s - out[-1][1] <= 1 and not text[out[-1][1]:s].strip():
            out[-1] = [out[-1][0], e, k]
        else:
            out.append([s, e, k])
    return [(s, e) for s, e, _ in out]


class _Base:
    max_len = 256
    batch = 32

    def predict(self, lines):
        out = []
        for i in range(0, len(lines), self.batch):
            b = [t if t.strip() else " " for t in lines[i:i + self.batch]]
            res = self._batch(b)
            out.extend(sp if t.strip() else [] for t, sp in zip(lines[i:i + self.batch], res))
        return out


class TokenClf(_Base):
    def __init__(self, cfg, device):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch, self.cfg, self.device = torch, cfg, device
        kw = dict(revision=cfg["rev"], trust_remote_code=bool(cfg.get("remote")))
        if cfg.get("subfolder"):
            kw["subfolder"] = cfg["subfolder"]
        self.tok = AutoTokenizer.from_pretrained(cfg.get("tok_repo", cfg["repo"]), **kw)
        if not self.tok.is_fast:
            raise RuntimeError("빠른 토크나이저(offset 지원)가 없습니다")
        self.model = AutoModelForTokenClassification.from_pretrained(cfg["repo"], **kw).to(device).eval()
        self.id2 = {int(k): v for k, v in self.model.config.id2label.items()}
        self.id2.update({int(k): v for k, v in (cfg.get("id2label") or {}).items()})
        kinds = {parse_label(v)[1] for v in self.id2.values()}
        miss = [p for p in cfg["person"] if p not in kinds]
        if miss:
            raise RuntimeError(f"사람 이름 표지 {miss} 가 모델에 없습니다: {sorted(kinds)[:30]}")

    def _batch(self, b):
        with self.torch.inference_mode():
            enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True, return_offsets_mapping=True,
                           return_tensors="pt")
            offs = enc.pop("offset_mapping").tolist()
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            ids = self.model(**enc).logits.argmax(-1).tolist()
        return [spans_from_labels(t, offs[j], [self.id2[x] for x in ids[j]], set(self.cfg["person"]), self.cfg.get("merge"))
                for j, t in enumerate(b)]


class Onnx(_Base):
    def __init__(self, cfg, device):
        import json
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["rev"])
        path = hf_hub_download(cfg["repo"], cfg["file"], revision=cfg["rev"])
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if str(device).startswith("cuda") else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, providers=[p for p in prov if p in ort.get_available_providers()])
        self.inputs = [x.name for x in self.sess.get_inputs()]
        if cfg.get("id2label"):
            self.id2 = {int(k): v for k, v in cfg["id2label"].items()}
        else:
            c = json.load(open(hf_hub_download(cfg["repo"], "config.json", revision=cfg["rev"]), encoding="utf-8"))
            self.id2 = {int(k): v for k, v in c["id2label"].items()}

    def _batch(self, b):
        enc = self.tok(b, truncation=True, max_length=self.max_len, padding=True, return_offsets_mapping=True,
                       return_tensors="np")
        offs = enc.pop("offset_mapping").tolist()
        feed = {k: enc[k].astype("int64") for k in self.inputs if k in enc}
        if "token_type_ids" in self.inputs and "token_type_ids" not in feed:
            feed["token_type_ids"] = (enc["input_ids"] * 0).astype("int64")
        ids = self.sess.run(None, feed)[0].argmax(-1).tolist()
        return [spans_from_labels(t, offs[j], [self.id2[x] for x in ids[j]], set(self.cfg["person"]), self.cfg.get("merge"))
                for j, t in enumerate(b)]


class Gliner(_Base):
    batch = 16

    def __init__(self, cfg, device):
        from gliner import GLiNER
        self.cfg = cfg
        self.model = GLiNER.from_pretrained(cfg["repo"], revision=cfg["rev"]).to(device).eval()
        self.th = cfg.get("threshold", 0.5)

    def _batch(self, b):
        res = self.model.inference(b, self.cfg["person"], threshold=self.th, flat_ner=True, batch_size=len(b))
        return [[(e["start"], e["end"]) for e in r] for r in res]


class Gliner2(_Base):
    batch = 16

    def __init__(self, cfg, device):
        from gliner2 import GLiNER2
        self.cfg = cfg
        self.model = GLiNER2.from_pretrained(cfg["repo"], revision=cfg["rev"])
        try:
            self.model = self.model.to(device)
        except Exception:
            pass
        self.th = cfg.get("threshold", 0.5)

    def _batch(self, b):
        out = []
        for t in b:
            r = self.model.extract_entities(t, self.cfg["person"], include_spans=True, threshold=self.th)
            ents = r.get("entities", {}) if isinstance(r, dict) else {}
            sp = []
            for lab in self.cfg["person"]:
                for e in ents.get(lab, []) or []:
                    if isinstance(e, dict) and "start" in e:
                        sp.append((e["start"], e["end"]))
            out.append(sorted(set(sp)))
        return out


KINDS = {"tc": TokenClf, "onnx": Onnx, "gliner": Gliner, "gliner2": Gliner2}


def load(key, device="cpu"):
    cfg = REGISTRY[key]
    return KINDS[cfg["kind"]](cfg, device)


def purge(key):
    """이 모델의 허깅페이스 캐시를 지운다 (PC 디스크 절약용, --purge 일 때만)."""
    from huggingface_hub import scan_cache_dir
    try:
        info = scan_cache_dir()
        revs = [r.commit_hash for repo in info.repos if repo.repo_id == REGISTRY[key]["repo"] for r in repo.revisions]
        if revs:
            info.delete_revisions(*revs).execute()  # 공유 blobs 까지 지움 (폴더만 지우면 가중치가 남음)
    except Exception as e:  # noqa: BLE001
        print(f"(캐시 지우기 실패: {key} {type(e).__name__})", flush=True)


def keys(spec):
    if spec in ("all", "", None):
        return list(REGISTRY)
    if spec.startswith("group:"):
        gs = spec[6:].split("+")
        return [k for k, v in REGISTRY.items() if v["group"] in gs]
    return [k for k in spec.split(",") if k]


SMOKE = ["어제 김민수랑 영화 봤어", "지수야 내일 몇 시에 만나?", "박서준 선생님께 연락드렸습니다", "ㅋㅋㅋ 오늘 날씨 좋다"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", default=None, help="키들 (쉼표) 또는 all: 합성 문장 4개로 불러지는지와 찾은 구간 수만 본다")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.list:
        for k, v in REGISTRY.items():
            print(f"{k:<8} {v['group']:<9} {v['kind']:<7} {v['repo']}")
        for r, why in EXCLUDED.items():
            print(f"(제외) {r}: {why}")
    if a.smoke:
        for k in keys(a.smoke):
            try:
                m = load(k, a.device)
                print(k, [len(x) for x in m.predict(SMOKE)], flush=True)
                del m
            except Exception as e:  # noqa: BLE001
                print(k, "실패:", type(e).__name__, str(e)[:200], flush=True)


if __name__ == "__main__":
    sys.exit(main())
