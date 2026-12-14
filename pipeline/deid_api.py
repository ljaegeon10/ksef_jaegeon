# -*- coding: utf-8 -*-
"""오프라인 비식별화 라이브러리 (최종 구성을 함수 몇 개로). 인터넷 연결 없이 CPU 만으로 동작한다.

    from pipeline.deid_api import Deidentifier
    d = Deidentifier("./ner_v16_distill")             # CPU, 기본값 = 논문의 최종 구성
    spans = d.find(["민수야 내일 와", "번호 010-1234-5678"])  # 줄마다 [(시작, 끝, 종류)]  종류: PER / PHONE / EMAIL / RRN
    d.mask(lines)                                   # ["[NAME]야 내일 와", "번호 [PHONE]"]
    d.pseudonymize(lines, secret=b"...")            # 같은 사람은 늘 같은 가명, 받침을 맞춰 조사 유지

    d = Deidentifier.from_file("m8.kodeid")           # 모델 파일 하나(tools/pack_model.py 로 묶은 것)에서: 설정도 파일에서 읽는다

최종 구성: 인명 탐지 모델 하나(인명 확률 B+I 가 기준값 0.8 이상) -> 끝말 정리 -> 공백으로 끊긴 이름 묶기 -> 채팅 낱말 거르기
          -> 대화 안 전파(3번 이상, 절반 이상 이름으로 잡힌 말을 놓친 자리에) -> 대화 안 걸러내기(5번 이상 나왔는데 이름으로 잡힌
          비율이 0.3 미만인 말은 버림). 전화번호·이메일·주민등록번호는 정규표현식.
대화 단위 판단은 find() 에 함께 넘긴 줄 묶음 안에서 한다: 대화방 하나를 통째로 넘기면 가장 잘 동작한다.
quantize=True: 선형 층을 8비트 정수로 바꿔(동적 양자화) 메모리와 계산을 줄인다 (라즈베리 파이 같은 작은 기기용).
"""
import os
import platform

import torch

from . import ner as N
from .name_filter import is_not_name
from .pii import Pseudonymizer, regex_spans
from .recall import apply_name_list, auto_name_list, drop_names, rare_name_list, trim_suffix

TAGS = {"PER": "[NAME]", "PHONE": "[PHONE]", "EMAIL": "[EMAIL]", "RRN": "[RRN]"}


def _strip(t, s, e):
    x = t[s:e]
    if not x.strip():
        return None
    s += len(x) - len(x.lstrip())
    return s, s + len(x.strip())


class Deidentifier:
    def __init__(self, model_dir, thresh=0.8, prop=(3, 0.5), drop=(5, 0.3), device="cpu", quantize=False, threads=None,
                 batch_size=32, max_len=256):
        if threads:
            torch.set_num_threads(threads)
        N.JOIN_SPACE = True
        self.thresh, self.prop, self.drop = thresh, prop, drop
        self.tg = N.HFTagger({"person_labels": ["PS", "PER"], "max_len": max_len}, device)
        self.tg.load(model_dir)
        self.tg.model.float().eval()  # 16비트로 저장한 가중치도 CPU 에서 돌도록 32비트로
        if quantize:
            if "qnnpack" in torch.backends.quantized.supported_engines and platform.machine().lower() in ("aarch64", "arm64"):
                torch.backends.quantized.engine = "qnnpack"
            self.tg.model = torch.quantization.quantize_dynamic(self.tg.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.batch_size = batch_size
        self.manifest = None

    @classmethod
    def from_file(cls, path, cache_dir=None, **kw):
        """모델 파일(.kodeid) 하나에서 불러온다. 기준값·전파·배제 설정은 파일에 적힌 값을 쓰고, 인자로 준 값이 있으면 그것을 쓴다.
        처음 한 번만 cache_dir(기본 ~/.cache/kodeid)에 풀고 확인값(SHA-256)을 검사한다."""
        from .bundle import extract
        d, man = extract(path, cache_dir)
        st = man.get("settings", {})
        args = {"thresh": st.get("thresh", 0.8), "max_len": st.get("max_len", 256),
                "prop": tuple(st["prop"]) if st.get("prop") else None, "drop": tuple(st["drop"]) if st.get("drop") else None}
        args.update(kw)
        self = cls(d, **args)
        self.manifest = man
        return self

    def _names(self, lines):
        """줄 단위 판단 + 후처리 -> 줄마다 [(시작, 끝)]."""
        out = []
        with torch.inference_mode():
            probs = self.tg.token_probs(lines)
        for t, (offs, pr) in zip(lines, probs):
            if not t.strip():
                out.append([])
                continue
            tags = [(1 if pb >= pi else 2) if pb + pi >= self.thresh else 0 for _, pb, pi in pr]
            sp = [z for z in (_strip(t, s, e) for s, e in N.spans_from_tokens(t, offs, tags)) if z]
            sp = trim_suffix(t, sp, "A")
            out.append([(s, e) for s, e in sp if not is_not_name(t[s:e])])
        return out

    def find(self, lines):
        """줄 묶음(대화 하나) -> 줄마다 [(시작, 끝, 종류)]."""
        lines = list(lines)
        P = self._names(lines)
        base = P
        if self.prop:
            P = apply_name_list(lines, P, auto_name_list(lines, base, self.prop[0], self.prop[1]))[0]
        if self.drop:
            P = drop_names(lines, P, rare_name_list(lines, base, self.drop[0], self.drop[1]))[0]
        out = []
        for t, sp in zip(lines, P):
            reg = regex_spans(t)
            names = [(s, e, "PER") for s, e in sp if not any(s < y and x < e for x, y, _ in reg)]
            out.append(sorted(names + reg))
        return out

    def mask(self, lines):
        res = []
        for t, sp in zip(lines, self.find(lines)):
            o, last = [], 0
            for s, e, lab in sp:
                o += [t[last:s], TAGS.get(lab, f"[{lab}]")]
                last = e
            res.append("".join(o + [t[last:]]))
        return res

    def pseudonymize(self, lines, secret):
        lines = list(lines)
        found = self.find(lines)
        names = {t[s:e] for t, sp in zip(lines, found) for s, e, lab in sp if lab == "PER"}
        ps = Pseudonymizer(secret, names, "v3")  # v3: 받침 종류(없음/ㄹ/그 밖)까지 맞춰 '(으)로'도 자연스럽게
        res = []
        for t, sp in zip(lines, found):
            o, last = [], 0
            for s, e, lab in sp:
                o += [t[last:s], ps.replace(lab, t[s:e])]
                last = e
            res.append("".join(o + [t[last:]]))
        return res
