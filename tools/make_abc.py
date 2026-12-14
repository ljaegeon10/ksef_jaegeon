#!/usr/bin/env python3
"""원본(A) 카카오톡 데이터 + NER 모델 -> 오리지널 / 제거 / 치환 데이터셋 (입력과 같은 형식).

  python tools/make_abc.py --src <ksef 폴더> --ner ./ner_large_sentence --out ./ksef_v2

입력: <src>/오리지널/{train,test}.jsonl  (줄마다 {"text": ...})
출력: <out>/오리지널, <out>/제거, <out>/치환 각각 {train,test}.jsonl  + <out>/stats.json
  제거: 탐지된 개인정보를 [NAME] / [EMAIL] / [PHONE] / [RRN] 태그로 바꾼다 (기존 제거 데이터와 같은 태그)
  치환: HMAC-SHA256(비밀키, 유형||값) 결정적 가명화. 같은 이름은 train/test 전체에서 항상 같은 가명.
        전화·이메일은 해시에서 만든 가짜 값, 주민번호는 [RRN].
        --pseudo-style v2(기본): 자연스러운 이름 음절 + 끝 글자 받침 유무 유지(조사 일치) + '김민수'/'민수' 이름 공유.
        --pseudo-style v1: 예전 방식(합성 실명 음절을 뺀 음절, 이름 통째로 매핑).
        --pseudo-style v3: v2 + 받침 종류(없음/ㄹ/그 밖)까지 맞춤('하늘로' 같은 '(으)로' 조사 유지).
--names <names.json>: tools/name_candidates.py 로 검수한 이름 사전. 사전의 이름은 데이터 어디에 나오든 지우고(NER 이 놓쳐도),
        '아님'은 NER 이 잡아도 버리고, '애매'는 NER 이 이름이라고 할 때만 지운다. stats.json 에 NER 단독 대비 통계가 남는다.
--reuse <기존 출력 폴더>: NER 을 다시 돌리지 않고 그 폴더의 오리지널·제거를 그대로 복사하고 치환만 새로 만든다.
        탐지 위치가 완전히 같으므로 기존 A·B 학습 결과를 그대로 쓰고 C 만 다시 학습하면 된다.
탐지: 정규식(이메일·전화·주민번호) + NER(인명). 같은 탐지 결과로 제거·치환을 만들므로 둘의 차이는 '처리 방식'뿐이다.
비밀키: 환경변수 KSEF_SECRET 또는 <out>/secret.key (없으면 새로 생성). 키와 출력 데이터는 커밋/공유 금지.
--compare-with <기존 ksef 폴더> 를 주면 기존 제거 데이터의 [NAME] 위치와 새 탐지 결과의 일치율도 기록한다.
"""
import argparse
import json
import os
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline.pii import Detector, Pseudonymizer, apply, load_names, load_or_create_secret, promote_ambiguous  # noqa: E402

TAGS = {"PER": "[NAME]", "EMAIL": "[EMAIL]", "PHONE": "[PHONE]", "RRN": "[RRN]"}


def find_dir(src, name):
    for n in os.listdir(src):  # macOS 압축은 한글 폴더 이름이 NFD
        if unicodedata.normalize("NFC", n) == name:
            return os.path.join(src, n)
    raise FileNotFoundError(f"{src} 에 '{name}' 폴더가 없습니다")


def read(path):
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()]


def write(path, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def tag_replace(text, spans):
    out, last = [], 0
    for s, e, lab in spans:
        out += [text[last:s], TAGS.get(lab, f"[{lab}]")]
        last = e
    return "".join(out + [text[last:]])


def pseudonymize(texts, spans, pseudo, stats):
    """치환 텍스트 + 가명 품질 통계(받침 유무 일치율 = 조사가 그대로 맞는 비율)."""
    from pipeline.pii import has_final
    out = []
    q = stats.setdefault("pseudo_quality", {"names": 0, "final_match": 0})
    for t, sp in zip(texts, spans):
        new, reps = apply(t, sp, "pseudo", pseudo)
        for (s0, e0, lab), (_, _, s1, e1) in zip(sp, reps):
            if lab == "PER":
                q["names"] += 1
                q["final_match"] += has_final(t[e0 - 1]) == has_final(new[e1 - 1])
        out.append(new)
    q["final_match_ratio"] = q["final_match"] / max(1, q["names"])
    return out


def reuse(a):
    """기존 출력의 오리지널·제거를 그대로 복사하고, 제거의 태그 위치로 치환만 새로 만든다."""
    import shutil
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from kakao_convert import align
    stats = {"reuse": os.path.abspath(a.reuse), "pseudo_style": a.pseudo_style, "lines": {}, "detected": {}}
    splits, spans = {}, {}
    for s in ("train", "test"):
        A = read(os.path.join(find_dir(a.reuse, "오리지널"), f"{s}.jsonl"))
        B = read(os.path.join(find_dir(a.reuse, "제거"), f"{s}.jsonl"))
        assert len(A) == len(B), f"{s}: 오리지널 {len(A)}줄, 제거 {len(B)}줄"
        sp = [align(x, y) for x, y in zip(A, B)]
        bad = sum(x is None for x in sp)
        if bad:
            raise SystemExit(f"{s}: 제거 데이터와 맞지 않는 줄 {bad}개. --reuse 대신 NER 로 다시 만드세요.")
        assert all(tag_replace(x, y) == z for x, y, z in zip(A, sp, B)), "제거 데이터 재현 실패"
        splits[s], spans[s] = A, sp
    names = {t[x:y] for s in splits for t, sp in zip(splits[s], spans[s]) for x, y, lab in sp if lab == "PER"}
    old_key = os.path.join(a.reuse, "secret.key")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(old_key) and not os.path.exists(os.path.join(a.out, "secret.key")):
        shutil.copyfile(old_key, os.path.join(a.out, "secret.key"))  # 전화·이메일 가짜 값은 예전과 같게
    pseudo = Pseudonymizer(load_or_create_secret(os.path.join(a.out, "secret.key")), names, a.pseudo_style)
    for s in ("train", "test"):
        for sub in ("오리지널", "제거"):
            os.makedirs(os.path.join(a.out, sub), exist_ok=True)
            shutil.copyfile(os.path.join(find_dir(a.reuse, sub), f"{s}.jsonl"), os.path.join(a.out, sub, f"{s}.jsonl"))
        write(os.path.join(a.out, "치환", f"{s}.jsonl"), pseudonymize(splits[s], spans[s], pseudo, stats))
        stats["lines"][s] = len(splits[s])
        for x in spans[s]:
            for *_, lab in x:
                stats["detected"].setdefault(s, {}).setdefault(lab, 0)
                stats["detected"][s][lab] += 1
    stats["unique_names"] = len(names)
    pseudo.save(os.path.join(a.out, "pseudonym_map.json"))
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"완료: {a.out} (오리지널·제거는 {a.reuse} 와 같은 파일, 치환만 새로 만듦. 데이터·secret.key 는 커밋/공유 금지)")


def recall_mode_spans(a, ner, splits, device):
    """재현율 우선 설정: (NER -> 끝말 정리 A -> 채팅 필터) 를 모델마다 하고 합친 뒤 대화 안 전파. 정규식 개인정보는 Detector 로 더한다.
    -> ({split: [(시작, 끝, 유형)]}, 통계)"""
    from pipeline.ner import HFTagger
    from pipeline.name_filter import is_not_name
    from pipeline.recall import apply_name_list, auto_name_list, trim_suffix, union
    order = ("train", "test")
    corpus = [t for s in order for t in splits[s]]
    taggers = [ner]
    for path in [x.strip() for x in a.extra_ner.split(",") if x.strip()]:
        t = HFTagger({"person_labels": ["PS", "PER"], "max_len": 256}, device)
        t.load(path)
        taggers.append(t)
        print(f"합칠 NER: {path} (입력 방식 {t.mode})")
    filtered = 0
    per_model = []
    for t in taggers:
        if a.thresh is not None:  # 인명 확률(B+I) 기준값으로 판단 (평가의 최종 설정과 같은 방식)
            from combo_search import decode
            raw = decode(corpus, t.token_probs(corpus), a.thresh, lambda line, sp: sp)
        else:
            raw = t.predict(corpus)
        out = []
        for line, sp in zip(corpus, raw):
            sp = trim_suffix(line, [(x, y) for x, y in sp if line[x:y].strip()], "A")
            keep = [(x, y) for x, y in sp if not is_not_name(line[x:y])]
            filtered += len(sp) - len(keep)
            out.append(keep)
        per_model.append(out)
    names_ = union(*per_model)
    added, n_list = 0, 0
    if a.prop != "off":
        k_min, r_min = a.prop.split(":")
        # 전파 목록은 첫 모델(--ner)의 결과로 만든다 (평가에서 고른 설정: ps 목록, 횟수 3+, 비율 0.5+)
        lst = auto_name_list(corpus, per_model[0], int(k_min), float(r_min))
        n_list = len(lst)
        names_, added = apply_name_list(corpus, names_, lst)
    dropped = 0
    if a.drop != "off":  # 대화 안 걸러내기: 대화에서 여러 번 나왔는데 이름으로 잡힌 비율이 낮은 말은 버림 (목록은 전파 전 결과로)
        from pipeline.recall import drop_names, rare_name_list
        m_seen, m_ratio = a.drop.split(":")
        names_, dropped = drop_names(corpus, names_, rare_name_list(corpus, per_model[0], int(m_seen), float(m_ratio)))
    regex = Detector(None, name_filter=False)
    res, k = {}, 0
    for s in order:
        rows = []
        for line in splits[s]:
            sp = [(x, y, "PER") for x, y in names_[k]]
            reg = [z for z in regex.detect_many([line])[0] if z[2] != "PER"]
            rows.append(sorted([z for z in sp if not any(z[0] < e and b < z[1] for b, e, _ in reg)] + reg))
            k += 1
        res[s] = rows
    print(f"재현율 우선 설정: NER {len(taggers)}개 합침, 채팅 필터로 거른 것 {filtered}, 대화 안 전파 목록 {n_list}개 · 더한 자리 {added}, "
          f"걸러낸 자리 {dropped}")
    return res, {"filtered": filtered, "prop_list": n_list, "prop_added": added, "dropped": dropped, "thresh": a.thresh}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="오리지널 폴더가 들어 있는 상위 폴더 (--reuse 면 불필요)")
    ap.add_argument("--ner", help="NER 모델 폴더 또는 HF 허브 id. 'none' 이면 정규식만 (--reuse 면 불필요)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps-bias", type=float, default=0.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--compare-with", default=None, help="기존 ksef 폴더 (제거 데이터와 일치율 비교)")
    ap.add_argument("--no-name-filter", action="store_true", help="채팅체 오탐 제거 규칙(ㅇㅃㄴ, 야야야 등)을 끈다")
    ap.add_argument("--pseudo-style", default="v2", choices=["v1", "v2", "v3"])
    ap.add_argument("--names", default=None, help="검수한 이름 사전 names.json (tools/name_candidates.py)")
    ap.add_argument("--strict-names", action="store_true", help="--names 와 함께: 사전에 없는 NER 판단은 버린다 (정밀도 우선)")
    ap.add_argument("--cands", default=None, help="name_candidates.py 의 candidates.json (--auto-amb 용)")
    ap.add_argument("--auto-amb", type=float, default=None,
                    help="사전 이름 중 NER 이 이름이라고 본 비율이 이 값 미만이면 '애매'로 옮긴다 (eval_gold.py 로 dev 에서 고른 값)")
    ap.add_argument("--ner2", default=None, help="두 번째 NER (--names 와 함께). 애매한 단어는 둘 중 하나만 찾아도 지운다")
    ap.add_argument("--ps-bias2", type=float, default=0.0)
    ap.add_argument("--amb-by", default="either", choices=["either", "both", "first", "second"],
                    help="--ner2 와 함께: '애매' 단어를 지우는 조건 (둘 중 하나 / 둘 다 / 첫 NER / 두 번째 NER)")
    ap.add_argument("--unreviewed", default=None, choices=["keep", "drop", "agree"],
                    help="사전에 없는 NER 판단: keep 그대로 씀(--ner2 가 있으면 합집합) / drop 버림 / agree 두 NER 이 모두 찾은 것만")
    ap.add_argument("--avg-thresh", type=float, default=None,
                    help="--ner2 와 함께: 두 NER 의 인명 확률을 평균 내어 하나의 NER 처럼 쓴다 (이 값 이상이면 이름, eval_gold --avg 로 고른 값). "
                         "--unreviewed·--amb-by 는 무시된다")
    ap.add_argument("--reuse", default=None, help="기존 make_abc 출력 폴더: 오리지널·제거를 그대로 쓰고 치환만 새로 만든다")
    ap.add_argument("--recall-mode", action="store_true",
                    help="재현율 우선 최종 설정 (사전 없이): --ner 결과에 끝말 정리 A 와 채팅 필터를 적용하고, --extra-ner 모델들의 결과를 "
                         "합친 뒤, 대화 전체(train+test)로 '대화 안 전파'를 한다. 정규식(전화번호·이메일 등)은 그대로 쓴다")
    ap.add_argument("--extra-ner", default="", help="--recall-mode 에서 합칠 다른 NER 폴더, 쉼표로 (예: ./ner_v2_chat)")
    ap.add_argument("--thresh", type=float, default=None, help="--recall-mode: 인명 확률 기준값 (없으면 가장 큰 확률의 태그)")
    ap.add_argument("--drop", default="off", help="--recall-mode: 대화 안 걸러내기 최소횟수:최대비율 (예: 5:0.3)")
    ap.add_argument("--join-space", action="store_true", help="공백으로 끊긴 이름 조각을 한 이름으로 묶는다 (평가의 최종 설정과 같게)")
    ap.add_argument("--prop", default="3:0.5", help="--recall-mode 의 대화 안 전파 기준 횟수:비율 (off 면 쓰지 않음)")
    a = ap.parse_args()
    if a.join_space:
        import pipeline.ner as _N
        _N.JOIN_SPACE = True
    if not a.reuse and not (a.src and a.ner):
        ap.error("--src 와 --ner, 또는 --reuse 가 필요합니다")
    if a.reuse and os.path.abspath(a.reuse) == os.path.abspath(a.out):
        ap.error("--reuse 와 --out 은 다른 폴더여야 합니다 (기존 데이터를 덮어쓰지 않도록)")

    if a.reuse:
        return reuse(a)
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ner = None
    if a.ner != "none":
        from pipeline.ner import HFTagger
        ner = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias, "max_len": 256}, device)
        ner.load(a.ner)
        print(f"NER: {a.ner} (입력 방식 {ner.mode}, ps_bias {a.ps_bias}, {device})")

    src_dir = find_dir(a.src, "오리지널")
    splits = {s: read(os.path.join(src_dir, f"{s}.jsonl")) for s in ("train", "test")}
    name_dict = load_names(a.names) if a.names else None
    auto_moved = None
    if name_dict and a.auto_amb is not None:
        if not a.cands:
            ap.error("--auto-amb 에는 --cands 가 필요합니다")
        name_dict, auto_moved = promote_ambiguous(name_dict, a.cands, a.auto_amb)
        print(f"자동 애매: 사전 이름 {auto_moved}개를 '애매'로 옮김 (기준 {a.auto_amb})")
    ner2 = None
    if a.ner2:
        ner2 = HFTagger({"person_labels": ["PS", "PER"], "ps_bias": a.ps_bias2, "max_len": 256}, device)
        ner2.load(a.ner2)
        print(f"NER2: {a.ner2} (입력 방식 {ner2.mode}, ps_bias {a.ps_bias2})")
    if a.avg_thresh is not None:
        if not (ner and ner2):
            ap.error("--avg-thresh 에는 --ner 와 --ner2 가 필요합니다")
        from pipeline.ner import AvgTagger
        ner, ner2 = AvgTagger([ner, ner2], a.avg_thresh), None
        a.unreviewed, a.amb_by = None, "either"
        print(f"두 NER 확률 평균 (기준 {a.avg_thresh}) 을 하나의 NER 로 사용")
    if a.recall_mode:
        if name_dict or ner2 or a.avg_thresh is not None:
            ap.error("--recall-mode 는 사전(--names)·--ner2·--avg-thresh 없이 씁니다 (대화방 사전 없이 동작하는 설정)")
        spans, rstats = recall_mode_spans(a, ner, splits, device)
        det = Detector(None, name_filter=False)
        det.filtered = rstats["filtered"]
    else:
        det = Detector(ner, name_filter=not a.no_name_filter, names=name_dict, strict=a.strict_names, ner2=ner2,
                       unreviewed=a.unreviewed, ambiguous_by=a.amb_by)
        spans = {s: det.detect_many(t) for s, t in splits.items()}

    names = {t[x:y] for s in splits for t, sp in zip(splits[s], spans[s]) for x, y, lab in sp if lab == "PER"}
    pseudo = Pseudonymizer(load_or_create_secret(os.path.join(a.out, "secret.key")), names, a.pseudo_style)

    stats = {"ner": a.ner, "ps_bias": a.ps_bias, "ner2": a.ner2, "ps_bias2": a.ps_bias2 if a.ner2 else None,
             "unreviewed": det.unrev, "amb_by": det.amb_by, "avg_thresh": a.avg_thresh, "auto_amb": a.auto_amb, "auto_amb_moved": auto_moved,
             "pseudo_style": a.pseudo_style, "lines": {}, "detected": {}}
    if a.recall_mode:  # 재현율 우선 설정의 값도 남긴다 (기준값, 전파·걸러내기 수)
        stats["recall_mode"] = dict(rstats, prop=a.prop, drop=a.drop, join_space=a.join_space)
    for s in ("train", "test"):  # train 부터 처리 -> 가명 배정 순서 고정
        texts, sp = splits[s], spans[s]
        write(os.path.join(a.out, "오리지널", f"{s}.jsonl"), texts)
        write(os.path.join(a.out, "제거", f"{s}.jsonl"), [tag_replace(t, x) for t, x in zip(texts, sp)])
        write(os.path.join(a.out, "치환", f"{s}.jsonl"), pseudonymize(texts, sp, pseudo, stats))
        stats["lines"][s] = len(texts)
        for x in sp:
            for *_, lab in x:
                stats["detected"].setdefault(s, {}).setdefault(lab, 0)
                stats["detected"][s][lab] += 1
    stats["unique_names"] = len(names)
    stats["filtered_non_names"] = det.filtered  # 이름이 아니라고 걸러낸 NER 결과 수
    if name_dict:
        ds = det.stats
        stats["name_dict"] = {k: len(v) for k, v in name_dict.items()}
        stats["detector"] = dict(ds)
        # 검수한 사전을 정답으로 볼 때, NER 단독이 사전 이름 등장 위치 중 몇 %를 잡았나 (NER 의 실제 데이터 재현율 근사)
        stats["ner_recall_on_dict_names"] = ds["dict_spans_found_by_ner"] / max(1, ds["dict_spans"])
        stats["unreviewed_unique"] = len(det.unreviewed)
        stats["unreviewed_seen_once"] = sum(v == 1 for v in det.unreviewed.values())
    pseudo.save(os.path.join(a.out, "pseudonym_map.json"))

    if a.compare_with:  # 기존 제거 데이터의 [NAME] 위치와 비교
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from kakao_convert import align
        old_dir = find_dir(a.compare_with, "제거")
        agree = {"old_names": 0, "found_by_new": 0, "new_names": 0}
        for s in ("train", "test"):
            for t, old, new in zip(splits[s], read(os.path.join(old_dir, f"{s}.jsonl")), spans[s]):
                o = {(x, y) for x, y, lab in (align(t, old) or []) if lab == "PER"}
                n = {(x, y) for x, y, lab in new if lab == "PER"}
                agree["old_names"] += len(o)
                agree["new_names"] += len(n)
                agree["found_by_new"] += len(o & n)
        agree["old_found_ratio"] = agree["found_by_new"] / max(1, agree["old_names"])
        stats["compare_with_old_removed"] = agree

    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"완료: {a.out}/{{오리지널,제거,치환}}/{{train,test}}.jsonl  (데이터·secret.key 는 커밋/공유 금지)")


if __name__ == "__main__":
    main()
