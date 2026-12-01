#!/usr/bin/env python
"""MAmmoTH-VL 이미지 묶음(tar.gz) 안의 파일 경로 목록을 뽑는다 (압축 해제 없이 스트리밍).

  python list_tar_images.py <shard.tar.gz> <out.txt>

- out.txt: 한 줄에 경로 하나 (tar 안 경로 그대로, 앞의 "./" 만 제거). 디렉터리는 제외.
- 다운로드 중인 부분 파일도 읽을 수 있는 데까지 읽고, 잘린 경우 마지막에 경고를 남긴다
  (테스트용. 실제 목록은 다운로드 완료 후 다시 뽑을 것).
"""
import sys, tarfile, time

src, out = sys.argv[1], sys.argv[2]
n, nbytes, t0, truncated = 0, 0, time.time(), False
with open(out, "w") as fo:
    try:
        with tarfile.open(src, mode="r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith("./") else m.name
                fo.write(name + "\n")
                n += 1; nbytes += m.size
                if n % 200000 == 0:
                    print(f"  {n:,} files, {nbytes/1e9:.1f} GB, {time.time()-t0:.0f}s", flush=True)
    except (EOFError, tarfile.ReadError, OSError) as e:
        truncated = True
        print(f"[경고] 묶음 끝까지 읽지 못함 (부분 파일?): {type(e).__name__}: {e}", flush=True)
print(f"{'부분 ' if truncated else ''}완료: {n:,} files, {nbytes/1e9:.2f} GB, {time.time()-t0:.0f}s → {out}")
