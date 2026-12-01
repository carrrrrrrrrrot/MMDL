#!/usr/bin/env python
"""base 자기 증류 SFT 데이터: base 가 직접 낸 정답 응답을 그대로 학습 정답으로 쓴다.

  python build_selfdistill.py --pool pool.jsonl --responses responses.jsonl --scored scored.jsonl --out_dir DIR \
      [--per_item 2] [--max_samples 2400] [--seed 3407] [--mmmu_samples <base MMMU seed_3407 samples jsonl>]

- 응답 조건: v1.2 정답(scored.jsonl correct=1) 이고 finish_reason == stop
- 문항당 최대 per_item 개, 무작위(seed) 선택 — 짧은 응답을 고르지 않는다(길이 편향 방지)
- max_samples(= 300 step × GA 8 = 2,400) 를 넘으면 정답 1~K-1 문항(어려운 문항)을 모두 먼저 넣고 K/K 문항을 무작위로 채운다
- 형식: pool 의 system/user 메시지 + assistant = 응답 text.strip() (SFT1·VWI 와 같은 스키마)
- 길이 점검: 선택 응답 vs 같은 풀 base 전체 응답 vs base MMMU 응답(문자 수) → summary.json 의 length
"""
import argparse, collections, glob, json, os, random, statistics, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import REPO  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("pool", "responses", "scored", "out_dir"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--per_item", type=int, default=2); ap.add_argument("--max_samples", type=int, default=2400)
ap.add_argument("--seed", type=int, default=3407)
ap.add_argument("--mmmu_samples", default=glob.glob(f"{REPO}/results/runs/M4_final/seed_3407/*/*_samples_*.jsonl"))
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
rng = random.Random(a.seed)

pool = {r["pool_id"]: r for r in map(json.loads, open(a.pool))}
score = {(s["pool_id"], s["seed"]): s for s in map(json.loads, open(a.scored))}
resp = collections.defaultdict(list)
for r in map(json.loads, open(a.responses)):
    if r["pool_id"] in pool:
        resp[r["pool_id"]].append(r)

def stats(L):
    L = sorted(L)
    return {"n": len(L), "median": statistics.median(L) if L else None, "p10": L[int(len(L) * .1)] if L else None,
            "p90": L[int(len(L) * .9)] if L else None, "mean": round(statistics.mean(L), 1) if L else None}

cand = {}; kdist = collections.Counter()
for pid, rs in resp.items():
    k = sum(score[(r["pool_id"], r["seed"])]["correct"] for r in rs)
    kdist[f"{k}/{len(rs)}"] += 1
    good = [r for r in rs if score[(r["pool_id"], r["seed"])]["correct"] == 1 and r["finish_reason"] == "stop"]
    if good:
        rng.shuffle(good)
        cand[pid] = (k, len(rs), good[: a.per_item])
hard = [p for p, (k, n, _) in cand.items() if k < n]
easy = [p for p, (k, n, _) in cand.items() if k == n]
rng.shuffle(easy)
chosen_items, total = [], 0
for p in hard + easy:
    m = len(cand[p][2])
    if total + m > a.max_samples:
        continue
    chosen_items.append(p); total += m
out = []
for p in chosen_items:
    q = pool[p]
    base_msgs = [m for m in q["messages"] if m["role"] != "assistant"]
    for r in cand[p][2]:
        out.append({"id": f"sd_{p}_s{r['seed']}", "pool_id": p, "dataset": q["dataset"], "source": q["source"],
                    "question_type": q["question_type"], "images": q["images"], "seed": r["seed"], "n_tokens": r["n_tokens"],
                    "k_correct": cand[p][0], "status": "ok",
                    "messages": base_msgs + [{"role": "assistant", "content": [{"type": "text", "text": r["text"].strip()}]}]})
rng.shuffle(out)
with open(os.path.join(a.out_dir, "train.jsonl"), "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 길이 점검 (문자 수)
sel_c = [len(r["messages"][-1]["content"][0]["text"]) for r in out]
all_c = [len(r["text"]) for rs in resp.values() for r in rs]
all_stop_c = [len(r["text"]) for rs in resp.values() for r in rs if r["finish_reason"] == "stop"]
wrong_stop_c = [len(r["text"]) for rs in resp.values() for r in rs
                if r["finish_reason"] == "stop" and score[(r["pool_id"], r["seed"])]["correct"] == 0]
mm = []
files = a.mmmu_samples if isinstance(a.mmmu_samples, list) else [a.mmmu_samples]
for fpath in files[:1]:
    for l in open(fpath):
        x = json.loads(l); t = x.get("filtered_resps") or x.get("resps")
        while isinstance(t, list):
            t = t[0]
        mm.append(len(t))
mm_stop = None
summ = {"items_with_responses": len(resp), "k_correct_dist": dict(sorted(kdist.items())),
        "items_with_good_response": len(cand), "hard_items(1..K-1)": len(hard), "easy_items(K/K)": len(easy),
        "items_used": len(chosen_items), "samples": len(out), "steps_at_GA8": -(-len(out) // 8),
        "by_dataset": dict(collections.Counter(r["dataset"] for r in out)),
        "by_k": dict(sorted(collections.Counter(r["k_correct"] for r in out).items())),
        "length_chars": {"selected": stats(sel_c), "pool_all": stats(all_c), "pool_stop": stats(all_stop_c),
                         "pool_wrong_stop": stats(wrong_stop_c), "mmmu_base_s3407": stats(mm),
                         "mmmu_file": files[0] if files else None},
        "selected_tokens": stats([r["n_tokens"] for r in out])}
json.dump(summ, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
