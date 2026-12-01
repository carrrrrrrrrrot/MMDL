#!/usr/bin/env python
"""(e) 잘린 답 쌍만 DPO: pairs2.jsonl 에서 meta.rejected_type == 'truncated' 쌍만 그대로 추출

  python3 -I build_pairs_trunc.py --pairs2 <full/pairs2.jsonl> --out <full/pairs_trunc.jsonl>
"""
import argparse, collections, hashlib, json

ap = argparse.ArgumentParser(); ap.add_argument("--pairs2", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
src = [json.loads(l) for l in open(a.pairs2)]
out = [p for p in src if p["meta"]["rejected_type"] == "truncated"]
with open(a.out, "w") as f:
    for p in out:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
m = [p["meta"] for p in out]
summ = {"source": a.pairs2, "source_sha256": hashlib.sha256(open(a.pairs2, "rb").read()).hexdigest(), "source_pairs": len(src),
        "pairs": len(out), "items": len({x["pool_id"] for x in m}),
        "unique_rejected_responses": len({(x["pool_id"], str(x["rejected_seed"])) for x in m}),
        "unique_chosen_responses": len({(x["pool_id"], str(x["chosen_seed"])) for x in m}),
        "pair_index": dict(collections.Counter(x["pair_index"] for x in m)),
        "k_correct": dict(collections.Counter(f'{x["k_correct"]}/{x["n"]}' for x in m)),
        "by_dataset": dict(collections.Counter(x["dataset"] for x in m)),
        "over_4096_tokens": sum(max(x["chosen_tokens"], x["rejected_tokens"]) > 4096 for x in m),
        "steps_2ep_ga8": 2 * -(-len(out) // 8),
        "out_sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest()}
json.dump(summ, open(a.out + ".summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
