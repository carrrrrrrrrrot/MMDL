"""두 MMMU-Pro run 의 잘림(무응답) 분해. a = 기준선, b = 비교 모델. 채점은 pro_summary.py 와 같음 (v1.2 객관식).
  python -I pro_trunc.py RUN_A RUN_B
"""
import glob, json, os, sys


def load(d):  # pro_summary.load 와 같음 (import 하면 pro_summary 본문이 실행되므로 복사)
    f = glob.glob(os.path.join(d, "*", "*_samples_*.jsonl"))[0]
    out = {}
    for line in open(f):
        s = json.loads(line); a = s["mmmu_acc"]
        out[a["id"]] = {"c": int(a["parsed_pred"][0] == a["answer"]), "na": a.get("final_answer") is None}
    return out


A, B = load(sys.argv[1]), load(sys.argv[2]); assert set(A) == set(B)
ana = [i for i in A if A[i]["na"]]; aa = [i for i in A if not A[i]["na"]]
w2r = sum(B[i]["c"] and not A[i]["c"] for i in aa); r2w = sum(A[i]["c"] and not B[i]["c"] for i in aa)
print(json.dumps({"n": len(A), "no_answer": [len(ana), sum(B[i]["na"] for i in A)],
  "both_no_answer": sum(B[i]["na"] for i in ana),
  "a_no_answer": len(ana), "b_correct_on_a_no_answer": sum(B[i]["c"] for i in ana), "a_correct_on_a_no_answer": sum(A[i]["c"] for i in ana),
  "a_answered": len(aa), "net_on_a_answered": w2r - r2w, "w2r_on_a_answered": w2r, "r2w_on_a_answered": r2w,
  "b_no_answer_on_a_answered": sum(B[i]["na"] for i in aa)}, ensure_ascii=False))
