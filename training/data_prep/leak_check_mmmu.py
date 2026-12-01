#!/usr/bin/env python
"""외부 학습 데이터 질문과 MMMU 문항의 겹침 1차 점검 (CPU).

  python leak_check_mmmu.py <data.parquet> <out_dir> --mmmu_root <MMMU 데이터 루트> [--k 50 --stride 10]
정규화: 소문자, <image N>·"Please conclude your answer as Answer: xxx…" 같은 지시문 제거, 영숫자만 남김.
검사:
  1) 정확 일치: 정규화한 질문 전체가 같음
  2) 긴 공통 부분: MMMU 질문의 k-글자 조각(모든 위치)을 색인, 외부 질문은 stride 간격 조각으로 조회
     → (k+stride-1) 글자 이상 공통 부분이 있으면 반드시 후보가 됨. 후보는 difflib 로 최장 공통 부분 길이와
        MMMU 질문 대비 비율을 계산 (ratio ≥ 0.5 / 0.8 집계)
  3) 정규화 길이 < k+stride 인 짧은 MMMU 질문은 2)로 못 잡으므로 정확 일치만 (건수 따로 보고)
MMMU: <mmmu_root>/<과목>/{dev,validation,test}-*.parquet (로컬에 있는 split 만, 없으면 미검사로 표시)
출력: leak_candidates.jsonl, leak_summary.json
"""
import argparse, collections, difflib, glob, json, os, re
import pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--mmmu_root", required=True); ap.add_argument("--k", type=int, default=50)
ap.add_argument("--stride", type=int, default=10); ap.add_argument("--question_col", default="question")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
BOILER = re.compile(r"please conclude your answer as answer:? ?xxx at the end if possible\.?", re.I)
def norm(t):
    t = BOILER.sub(" ", t or "")
    t = re.sub(r"<image\s*\d*>", " ", t, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", t.lower())

mm = {}; splits = collections.Counter()
for sp in ("dev", "validation", "test"):
    for f in sorted(glob.glob(f"{a.mmmu_root}/*/{sp}-*.parquet")):
        for r in pq.read_table(f, columns=["id", "question"]).to_pylist():
            mm[r["id"]] = (sp, r["question"], norm(r["question"])); splits[sp] += 1
exact = collections.defaultdict(list)
for i, (sp, q, n) in mm.items():
    if n: exact[n].append(i)
K, S = a.k, a.stride
shing = collections.defaultdict(set); short = 0
for i, (sp, q, n) in mm.items():
    if len(n) < K + S:
        short += 1; continue
    for p in range(len(n) - K + 1):
        shing[n[p:p + K]].add(i)

seen_q = {}; cands = []; n_rows = 0
pf = pq.ParquetFile(a.data)
cols = [c for c in (a.question_col, "url", "idx", "old_idx") if c in pf.schema_arrow.names]
for batch in pf.iter_batches(batch_size=20000, columns=cols):
    for r in batch.to_pylist():
        n_rows += 1
        n = norm(r[a.question_col])
        if n in seen_q:  # 같은 질문(답만 다른 행)은 한 번만 검사
            continue
        hits = set(exact.get(n, []))
        found = {h: ("exact", 1.0, len(mm[h][2])) for h in hits}
        cand = set()
        for p in range(0, max(1, len(n) - K + 1), S):
            cand |= shing.get(n[p:p + K], set())
        for h in cand - hits:
            m = mm[h][2]
            blk = difflib.SequenceMatcher(None, n, m, autojunk=False).find_longest_match(0, len(n), 0, len(m))
            found[h] = ("substring", round(blk.size / len(m), 3), blk.size)
        seen_q[n] = bool(found)
        for h, (kind, ratio, size) in found.items():
            cands.append({"data_idx": r.get("idx"), "old_idx": r.get("old_idx"), "url": r.get("url"), "mmmu_id": h,
                          "mmmu_split": mm[h][0], "kind": kind, "lcs_ratio_of_mmmu": ratio, "lcs_chars": size,
                          "data_q": (r[a.question_col] or "")[:300], "mmmu_q": mm[h][1][:300]})
with open(os.path.join(a.out, "leak_candidates.jsonl"), "w") as f:
    for c in sorted(cands, key=lambda c: -c["lcs_ratio_of_mmmu"]):
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
def agg(th):
    sel = [c for c in cands if c["lcs_ratio_of_mmmu"] >= th]
    return {"pairs": len(sel), "mmmu_items": len({c["mmmu_id"] for c in sel}),
            "data_questions": len({c["data_q"] for c in sel}),
            "by_split": dict(collections.Counter(c["mmmu_split"] for c in {(c["mmmu_id"]): c for c in sel}.values()))}
summ = {"data_rows": n_rows, "data_unique_questions": len(seen_q), "mmmu_items_by_split": dict(splits),
        "mmmu_short_items_exact_only": short, "k": K, "stride": S, "min_detectable_common_chars": K + S - 1,
        "exact": agg(1.0) if any(c["kind"] == "exact" for c in cands) else {"pairs": 0},
        "exact_only": {"pairs": sum(c["kind"] == "exact" for c in cands),
                       "mmmu_items": len({c["mmmu_id"] for c in cands if c["kind"] == "exact"})},
        "lcs>=0.8": agg(0.8), "lcs>=0.5": agg(0.5), "any_candidate": agg(0.0),
        "mmmu_pro": "미검사 (로컬 데이터 없음)"}
json.dump(summ, open(os.path.join(a.out, "leak_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
