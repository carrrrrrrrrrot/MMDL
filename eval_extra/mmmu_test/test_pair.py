"""MMMU test 두 run 문항 대응 비교 (b − a), 2026-02 공개 정답으로 로컬 채점 (v1.2 is_correct).
실행: python eval_extra/mmmu_test/test_pair.py A_SEED_DIR B_SEED_DIR
"""
import collections, json, math, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import summarize_results as S  # noqa: E402


def load(d):
    rows, _ = S.load_seed(d)
    assert len(rows) == 10500, (d, len(rows))
    return {r["id"]: (int(S.is_correct(r)), r.get("final_answer") is None, r["subdomain"]) for r in rows}


A, B = load(sys.argv[1]), load(sys.argv[2]); assert set(A) == set(B)
bo = sum(B[i][0] and not A[i][0] for i in A); ao = sum(A[i][0] and not B[i][0] for i in A); n = bo + ao
p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(bo, ao) + 1)) / 2 ** n)
ans = [i for i in A if not A[i][1]]; na = [i for i in A if A[i][1]]
subj = collections.defaultdict(lambda: [0, 0, 0])
for i in A:
    s = subj[A[i][2]]; s[0] += 1; s[1] += A[i][0]; s[2] += B[i][0]
out = {"a": sys.argv[1], "b": sys.argv[2], "scoring": "2026-02 공개 정답으로 로컬 채점 (v1.2 is_correct)",
       "correct": [sum(v[0] for v in A.values()), sum(v[0] for v in B.values())],
       "no_answer": [sum(v[1] for v in A.values()), sum(v[1] for v in B.values())],
       "delta_b_minus_a": sum(B[i][0] - A[i][0] for i in A), "b_only": bo, "a_only": ao,
       "sign_test_z": round((bo - ao) / math.sqrt(n), 2), "sign_test_p_two_sided": float(f"{p:.3g}"),
       "a_no_answer": len(na), "b_correct_on_a_no_answer": sum(B[i][0] for i in na), "a_correct_on_a_no_answer": sum(A[i][0] for i in na),
       "a_answered": len(ans), "net_on_a_answered": sum(B[i][0] - A[i][0] for i in ans),
       "w2r_on_a_answered": sum(B[i][0] and not A[i][0] for i in ans), "r2w_on_a_answered": sum(A[i][0] and not B[i][0] for i in ans),
       "per_subject": {k: {"n": v[0], "a": v[1], "b": v[2], "delta": v[2] - v[1]} for k, v in sorted(subj.items())}}
print(json.dumps(out, ensure_ascii=False, indent=1))
