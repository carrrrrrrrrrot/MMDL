#!/usr/bin/env python
"""VWI images.zip 에서 필요한 이미지만 꺼낸다 (zip 은 중앙 디렉터리로 개별 파일 접근 가능).

  python extract_vwi_images.py <images.zip> <train.jsonl> <dest_root>
- train.jsonl 의 image_rel (예: visualwebinstruct/80921.png) 을 zip 멤버 이름과 맞춘다. 멤버 이름에 앞 경로가 더 붙어 있으면
  끝부분 일치로 찾는다. dest_root/<image_rel> 로 저장. PIL 로 열어 확인.
"""
import json, os, sys, time, zipfile
from PIL import Image

zp, train, dest = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
z = zipfile.ZipFile(zp)
names = z.namelist()
print(f"[zip] 멤버 {len(names):,}개, 예시 {names[:3]} ({time.time() - t0:.0f}s)", flush=True)
need = sorted({json.loads(l)["image_rel"] for l in open(train)})
by_suffix = {}
for n in names:
    if n.endswith("/"):
        continue
    for k in (n, n.split("/", 1)[-1] if "/" in n else n):
        by_suffix.setdefault(k, n)
got = bad = miss = 0
for rel in need:
    m = by_suffix.get(rel) or next((n for n in names if n.endswith("/" + rel)), None)
    if m is None:
        miss += 1; continue
    out = os.path.join(dest, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
    with z.open(m) as fi, open(out, "wb") as fo:
        fo.write(fi.read())
    try:
        Image.open(out).convert("RGB"); got += 1
    except Exception:
        bad += 1
print(f"[extract] 필요 {len(need)}, 추출·열기 성공 {got}, 열기 실패 {bad}, zip 에 없음 {miss} ({time.time() - t0:.0f}s)")
sys.exit(0 if miss == 0 and bad == 0 else 2)
