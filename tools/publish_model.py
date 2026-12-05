#!/usr/bin/env python3
"""묶은 모델 파일(.kodeid)을 Hugging Face 모델 저장소에 올린다. 모델 파일, 확인값(.sha256), 설명서(README.md) 세 개만 올린다.

  hf auth login                                          # 먼저 터미널에서 직접 (키를 인자·채팅·파일로 넘기지 않는다)
  python tools/publish_model.py --file C:\\ksef_data\\release\\m8.kodeid --repo <계정/저장소 이름> [--private]

공개 배포용(public)으로 묶은 파일만 올린다. local-only 로 묶은 파일은 거부한다.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pipeline import bundle  # noqa: E402

HF_LICENSE = {"CC BY-NC-SA 4.0": "cc-by-nc-sa-4.0", "CC BY-SA 4.0": "cc-by-sa-4.0", "CC BY-NC 4.0": "cc-by-nc-4.0",
              "CC BY 4.0": "cc-by-4.0", "MIT": "mit", "Apache-2.0": "apache-2.0"}


def readme(man, card, fname):
    lic = man["distribution"]["license"]
    head = ["---", f"license: {HF_LICENSE.get(lic, 'other')}", "language:", "- ko", f"base_model: {man['base_model']}",
            "pipeline_tag: token-classification", "tags:", "- pii", "- de-identification", "- korean", "---", ""]
    tail = ["", "## 파일", "", f"- `{fname}`: 모델 파일 (가중치 {man['weights']['dtype']}, 매개변수 {man['weights']['parameters']:,}개)",
            f"- `{fname}.sha256`: 모델 파일의 SHA-256", "",
            "내려받은 뒤에는 인터넷 연결 없이 쓸 수 있다: `Deidentifier.from_file(\"" + fname + "\")`", ""]
    return "\n".join(head) + card.rstrip() + "\n" + "\n".join(tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--repo", required=True, help="계정/저장소 이름")
    ap.add_argument("--private", action="store_true", help="비공개 저장소로 만든다 (나중에 허브 설정에서 공개로 바꿀 수 있다)")
    ap.add_argument("--dry-run", action="store_true", help="올리지 않고 README 만 만들어 본다")
    a = ap.parse_args()

    man = bundle.read_manifest(a.file)
    if not man["distribution"]["public"]:
        raise SystemExit("이 파일은 local-only 로 묶여 있어 올리지 않습니다. 공개가 허용된 모델이면 --public --license 로 다시 묶으세요.")
    fname = os.path.basename(a.file)
    text = readme(man, bundle.read_card(a.file), fname)
    if a.dry_run:
        print(text)
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
    api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md", repo_id=a.repo)
    if os.path.exists(a.file + ".sha256"):
        api.upload_file(path_or_fileobj=a.file + ".sha256", path_in_repo=fname + ".sha256", repo_id=a.repo)
    api.upload_file(path_or_fileobj=a.file, path_in_repo=fname, repo_id=a.repo)
    print(f"올림 완료: {a.repo} ({'비공개' if a.private else '공개'})  {fname}  {round(os.path.getsize(a.file) / 2 ** 20, 1)} MB")


if __name__ == "__main__":
    main()
