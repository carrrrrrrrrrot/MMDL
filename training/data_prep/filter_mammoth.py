#!/usr/bin/env python
"""mammoth_si_10M.json 을 스트리밍(ijson)으로 읽어, 이미지가 주어진 목록에 있는 레코드만 jsonl 로 저장한다.

  python filter_mammoth.py <mammoth_si_10M.json> <images.txt> <out.jsonl> [--max_records N]

- 21.8 GB 라 json.load 금지. 레코드 하나씩 읽고 바로 버린다.
- images.txt: list_tar_images.py 결과 (묶음 안 이미지 경로).
- 출력 한 줄 = 레코드 하나:
    idx            JSON 배열 안 위치 (0부터). id 가 출처끼리 겹칠 수 있어 고유 키로 쓴다
    id, source     원본 필드 (source 가 없으면 data_source, 그것도 없으면 null)
    image          이미지 경로 (tar 안 경로와 같은 형식)
    n_turns        질문-답 쌍 수
    question       첫 human 발화 ("<image>" 토큰 포함 원문)
    answer         첫 gpt 발화
    conversations  원본 대화 전체 (여러 턴인 레코드도 손실 없이)
- 끝에 통계(전체/이미지 없음/목록에 없음/저장 수, 출처별 저장 수)를 <out>.stats.json 으로 남긴다.
- 부분 파일이면 읽을 수 있는 데까지 처리하고 경고를 남긴다.
"""
import argparse, collections, json, time
import ijson

ap = argparse.ArgumentParser()
ap.add_argument("json_path"); ap.add_argument("images_txt"); ap.add_argument("out_jsonl")
ap.add_argument("--max_records", type=int, default=0, help="테스트용: 앞에서부터 N개만 읽음")
a = ap.parse_args()

with open(a.images_txt) as f:
    images = {l.strip() for l in f if l.strip()}
print(f"이미지 목록 {len(images):,}개, ijson backend={ijson.backend}", flush=True)

st = collections.Counter(); by_src = collections.Counter(); t0 = time.time(); truncated = False
with open(a.json_path, "rb") as fi, open(a.out_jsonl, "w") as fo:
    try:
        for idx, r in enumerate(ijson.items(fi, "item", use_float=True)):
            st["total"] += 1
            img = r.get("image")
            if not isinstance(img, str) or not img:
                st["no_image" if img is None else "image_not_str"] += 1
            else:
                img = img[2:] if img.startswith("./") else img
                if img not in images:
                    st["image_not_in_shard"] += 1
                else:
                    conv = r.get("conversations") or []
                    human = next((t["value"] for t in conv if t.get("from") == "human"), None)
                    gpt = next((t["value"] for t in conv if t.get("from") == "gpt"), None)
                    src = r.get("source") or r.get("data_source")
                    fo.write(json.dumps({"idx": idx, "id": r.get("id"), "source": src, "image": img,
                                         "n_turns": sum(t.get("from") == "gpt" for t in conv),
                                         "question": human, "answer": gpt, "conversations": conv},
                                        ensure_ascii=False) + "\n")
                    st["kept"] += 1; by_src[src] += 1
            if st["total"] % 500000 == 0:
                print(f"  {st['total']:,} read, {st['kept']:,} kept, {time.time()-t0:.0f}s", flush=True)
            if a.max_records and st["total"] >= a.max_records:
                break
    except (ijson.IncompleteJSONError, ijson.JSONError) as e:
        truncated = True
        print(f"[경고] JSON 끝까지 읽지 못함 (부분 파일?): {str(e)[:200]}", flush=True)

stats = {"truncated": truncated, "seconds": round(time.time() - t0), **st,
         "kept_by_source": dict(by_src.most_common())}
json.dump(stats, open(a.out_jsonl + ".stats.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in stats.items() if k != "kept_by_source"}, ensure_ascii=False))
