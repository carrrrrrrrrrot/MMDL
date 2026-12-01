#!/usr/bin/env python
"""convert_v12.py 출력에서 원하는 status 의 레코드만 골라, 필요한 이미지를 tar.gz 에서 풀고
이미지 경로를 절대 경로로 바꾼 학습용 jsonl 을 만든다.

  python build_subset.py <converted.jsonl> <shard.tar.gz> <out_dir> [--status ok] [--limit N]
  → <out_dir>/images/<tar 안 경로>, <out_dir>/train.jsonl
"""
import argparse, json, os, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("converted"); ap.add_argument("tar"); ap.add_argument("out_dir")
ap.add_argument("--status", default="ok"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
img_root = os.path.join(a.out_dir, "images")
recs = [r for r in map(json.loads, open(a.converted)) if r["status"] == a.status]
if a.limit:
    recs = recs[: a.limit]
need = {p for r in recs for p in r["images"]}
got = set()
try:
    with tarfile.open(a.tar, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and name in need:
                dst = os.path.join(img_root, name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with tf.extractfile(m) as fi, open(dst, "wb") as fo:
                    fo.write(fi.read())
                got.add(name)
                if got == need:
                    break
except (EOFError, tarfile.ReadError) as e:
    print(f"[경고] tar 끝까지 못 읽음: {e}")
n = 0
with open(os.path.join(a.out_dir, "train.jsonl"), "w") as fo:
    for r in recs:
        if not all(p in got for p in r["images"]):
            continue
        r["images"] = [os.path.join(img_root, p) for p in r["images"]]
        for m in r["messages"]:
            for c in m["content"]:
                if c.get("type") == "image":
                    c["image"] = os.path.join(img_root, c["image"])
        fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
print(f"레코드 {len(recs)} 중 이미지 확보 {n}, 이미지 {len(got)}/{len(need)}")
