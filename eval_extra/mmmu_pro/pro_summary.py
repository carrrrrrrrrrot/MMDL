"""MMMU-Pro run 요약 / 두 run 대응 비교. 채점 = v1.2 객관식 기준 (parsed_pred[0] == answer, random fallback 은 오답).
  python -I pro_summary.py RUN_DIR                 # 단일 run
  python -I pro_summary.py RUN_A RUN_B             # 대응 비교 (b − a), 부호검정
부분집합: all / test_only (id test_*, MMMU val 과 겹치지 않음) / val_overlap (id validation_*, MMMU val 900 과 같은 문항)
"""
import glob, json, math, os, statistics, sys


def load(d):
    f = glob.glob(os.path.join(d, "*", "*_samples_*.jsonl"))[0]
    out = {}
    for line in open(f):
        s = json.loads(line); a = s["mmmu_acc"]; r = s["filtered_resps"]; r = r[0] if isinstance(r, list) else r
        out[a["id"]] = {"c": int(a["parsed_pred"][0] == a["answer"]), "na": a.get("final_answer") is None, "len": len(r)}
    return out


SUB = {"all": lambda i: True, "test_only": lambda i: i.startswith("test_"), "val_overlap": lambda i: i.startswith("validation_")}


def summ(R):
    o = {}
    for k, f in SUB.items():
        ids = [i for i in R if f(i)]
        if not ids: continue
        L = sorted(R[i]["len"] for i in ids)
        o[k] = {"n": len(ids), "correct": sum(R[i]["c"] for i in ids), "acc_pct": round(100 * sum(R[i]["c"] for i in ids) / len(ids), 2),
                "no_answer": sum(R[i]["na"] for i in ids), "len_median": L[len(L) // 2], "len_p90": L[int(0.9 * (len(L) - 1))],
                "gt30k": sum(x > 30000 for x in L)}
    return o


def sign(x, y):
    n = x + y; k = min(x, y)
    return {"b_only": x, "a_only": y, "z": round((x - y) / math.sqrt(n), 2) if n else None,
            "p_two_sided": round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else None}


if len(sys.argv) == 2:
    print(json.dumps(summ(load(sys.argv[1])), ensure_ascii=False))
else:
    A, B = load(sys.argv[1]), load(sys.argv[2]); assert set(A) == set(B), (len(A), len(B))
    out = {"a": sys.argv[1], "b": sys.argv[2], "a_summary": summ(A), "b_summary": summ(B), "pair": {}}
    for k, f in SUB.items():
        ids = [i for i in A if f(i)]
        out["pair"][k] = {"delta_b_minus_a": sum(B[i]["c"] - A[i]["c"] for i in ids),
                          **sign(sum(B[i]["c"] and not A[i]["c"] for i in ids), sum(A[i]["c"] and not B[i]["c"] for i in ids))}
    print(json.dumps(out, ensure_ascii=False))
