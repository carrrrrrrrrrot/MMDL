#!/usr/bin/env python
"""(b2) 쌍 늘리기: 새 생성 없이 기존 4응답에서 문항당 최대 2쌍.

  python3 -I build_pairs2.py --full_dir <base_gen/full> --responses <base_gen/responses.jsonl> --out <pairs2.jsonl>

- 첫 쌍 = 기존 (b) pairs.jsonl 의 쌍 그대로 (b2 ⊇ b 데이터, 비교 쉬움)
- 둘째 쌍 = 같은 문항의 정답×오답 조합 중 첫 쌍과 다른 것. 우선순위: chosen·rejected 둘 다 다름 > 하나만 다름. 같은 순위는 무작위(seed)
  (K=4 에서 1/4·3/4 문항은 한쪽이 1개뿐이라 그쪽은 첫 쌍과 같은 응답을 다시 씀)
- 판정·유형은 score_pairs.py 의 scored.jsonl 그대로 (v1.2), 쌍 형식도 score_pairs 와 같음
- 긴 쌍 제외(max_pair_tokens 4096)는 dpo_train 이 처리. 이 스크립트는 통계만 보고
"""
import argparse, collections, itertools, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--full_dir", required=True); ap.add_argument("--responses", required=True)
ap.add_argument("--pool", default=None); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=3407)
a = ap.parse_args()
rng = random.Random(a.seed)
pool_path = a.pool or os.path.join(os.path.dirname(os.path.dirname(a.full_dir.rstrip("/"))), "pool.jsonl")
pool = {r["pool_id"]: r for r in map(json.loads, open(pool_path))}
text = {(r["pool_id"], str(r["seed"])): r for r in map(json.loads, open(a.responses))}
sc = collections.defaultdict(list)
for r in map(json.loads, open(os.path.join(a.full_dir, "scored.jsonl"))):
    sc[r["pool_id"]].append(r)
old = [json.loads(l) for l in open(os.path.join(a.full_dir, "pairs.jsonl"))]


def rtype(r):
    return "truncated" if r["finish_reason"] == "length" else ("no_answer" if r["final_answer"] is None else "wrong")


def make(q, rs, c, rj):
    t = lambda r: text[(q["pool_id"], str(r["seed"]))]["text"]
    return {"prompt": q["messages"],
            "chosen": [{"role": "assistant", "content": [{"type": "text", "text": t(c).strip()}]}],
            "rejected": [{"role": "assistant", "content": [{"type": "text", "text": t(rj).strip()}]}],
            "images": q["images"],
            "meta": {"pool_id": q["pool_id"], "dataset": q["dataset"], "source": q["source"], "question_type": q["question_type"],
                     "gold": q["gold"], "k_correct": sum(r["correct"] for r in rs), "n": len(rs),
                     "chosen_seed": c["seed"], "rejected_seed": rj["seed"], "rejected_type": rtype(rj),
                     "chosen_tokens": c["n_tokens"], "rejected_tokens": rj["n_tokens"],
                     "chosen_chars": len(t(c)), "rejected_chars": len(t(rj)), "pair_index": 1}}


out = []; kind = collections.Counter()
for p in old:
    pid = p["meta"]["pool_id"]; rs = sc[pid]; q = pool[pid]
    p = dict(p); p["meta"] = dict(p["meta"], pair_index=0); out.append(p)
    c0, r0 = str(p["meta"]["chosen_seed"]), str(p["meta"]["rejected_seed"])
    good = [r for r in rs if r["correct"]]; bad = [r for r in rs if not r["correct"]]
    cand = [(c, rj) for c, rj in itertools.product(good, bad) if (str(c["seed"]), str(rj["seed"])) != (c0, r0)]
    if not cand:
        kind["no_second"] += 1; continue
    rng.shuffle(cand)
    cand.sort(key=lambda x: -((str(x[0]["seed"]) != c0) + (str(x[1]["seed"]) != r0)))
    c, rj = cand[0]
    kind["both_differ" if str(c["seed"]) != c0 and str(rj["seed"]) != r0 else
         ("chosen_differs" if str(c["seed"]) != c0 else "rejected_differs")] += 1
    out.append(make(q, rs, c, rj))

with open(a.out, "w") as f:
    for p in out:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")


def lb(ps):
    ct = [p["meta"]["chosen_tokens"] for p in ps]; rt = [p["meta"]["rejected_tokens"] for p in ps]
    return {"n": len(ps), "chosen_tok_median": statistics.median(ct), "rejected_tok_median": statistics.median(rt),
            "chosen_shorter_frac": round(sum(c < r for c, r in zip(ct, rt)) / len(ps), 3)}


T = lambda ps: dict(collections.Counter(p["meta"]["rejected_type"] for p in ps))
second = [p for p in out if p["meta"]["pair_index"] == 1]
summ = {"pairs": len(out), "items": len(old), "first_pairs(b)": len(old), "second_pairs": len(second),
        "second_pair_kind": dict(kind),
        "rejected_type_all": T(out), "rejected_type_b": T(old), "rejected_type_second": T(second),
        "k_correct_of_items": dict(collections.Counter(f'{p["meta"]["k_correct"]}/{p["meta"]["n"]}' for p in old)),
        "unique_truncated_rejected_responses": len({(p["meta"]["pool_id"], str(p["meta"]["rejected_seed"])) for p in out
                                                    if p["meta"]["rejected_type"] == "truncated"}),
        "over_4096_tokens": sum(max(p["meta"]["chosen_tokens"], p["meta"]["rejected_tokens"]) > 4096 for p in out),
        "length_bias_by_type": {t: lb([p for p in out if p["meta"]["rejected_type"] == t]) for t in T(out)},
        "pairs_by_dataset": dict(collections.Counter(p["meta"]["dataset"] for p in out)),
        "steps_2ep_ga8": 2 * -(-len(out) // 8)}
json.dump(summ, open(a.out + ".summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
