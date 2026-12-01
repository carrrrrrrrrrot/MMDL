#!/usr/bin/env python
"""최종 DPO 학습 쌍(training/data/dpo_pairs_trunc.jsonl)이 쓰는 이미지 137장을 원본 묶음에서 꺼내고 해시를 확인한다.

  python prepare_dpo_images.py --mammoth_tar <shard_1.tar.gz> --ecd_tar <images.tar>
  python prepare_dpo_images.py --check          # 꺼내지 않고 이미 있는 파일의 해시만 확인

이미지는 repo 에 넣지 않았다 (일부 출처의 재배포 조건이 분명하지 않음). 출력은 $MMDL_DATA 아래이고,
목록과 SHA256 은 training/data/dpo_images.sha256 에 있다. 압축 파일 전체를 풀지 않고 필요한 이미지만 읽는다.
"""
import argparse, hashlib, os, sys, tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import DATA, REPO  # noqa: E402

MAMMOTH, ECD = "mammoth_shard1/ok/images/", "ecd/images/"
ap = argparse.ArgumentParser()
ap.add_argument("--mammoth_tar"); ap.add_argument("--ecd_tar"); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
want = {}
for line in open(os.path.join(REPO, "training/data/dpo_images.sha256")):
    sha, rel = line.rstrip("\n").split("  ", 1)
    want[rel] = sha


def ok(rel):
    p = os.path.join(DATA, rel)
    return os.path.isfile(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == want[rel]


def extract(tar, mode, prefix, member_of):
    need = {member_of(r): r for r in want if r.startswith(prefix) and not ok(r)}
    if not need:
        return
    if not tar:
        sys.exit(f"{prefix} 이미지 {len(need)}장이 없습니다. 원본 묶음 경로를 지정하세요")
    with tarfile.open(tar, mode) as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and name in need:
                dst = os.path.join(DATA, need.pop(name))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as fo:
                    fo.write(tf.extractfile(m).read())
                if not need:
                    break


if not a.check:
    extract(a.ecd_tar, "r", ECD, lambda r: "images/" + r[len(ECD):])
    extract(a.mammoth_tar, "r|gz", MAMMOTH, lambda r: r[len(MAMMOTH):])
bad = [r for r in want if not ok(r)]
print(f"이미지 {len(want) - len(bad)}/{len(want)}장 확인 (SHA256), 위치 {DATA}")
for r in bad[:10]:
    print("  없거나 다름:", r)
sys.exit(bool(bad))
