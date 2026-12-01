#!/usr/bin/env python
"""DPO 응답 채점과 선호쌍 구성 (v1.2 판정).

  PY=~/anaconda3/envs/vllm011/bin/python   # lmms_eval 필요 (평가 env, 읽기 전용 사용)
  $PY -I score_pairs.py --pool pool.jsonl --responses responses.jsonl --out_dir <dir> \\
      [--pairs_per_item 1] [--rejected_prefer any|wrong|no_answer] [--seed 3407]

판정: eval_tasks/mmmu_mmdl/mmdl_utils.py 의 mmdl_process_results 를 그대로 호출(읽기만)하고,
  객관식은 parsed_pred == gold, open 은 eval_open(normalize_gold(doc), parsed_pred)
  (= scripts/summarize_results.is_correct 와 같은 기준). 정답 1 / 그 외 0.
  객관식에서 Answer 줄이 없거나 후보를 못 찾으면 random fallback 없이 0 (v1.2 엄격 점수).
선택: 문항의 K개 응답 중 정답이 1~K-1개인 문항만 (전부 정답/전부 오답은 신호 없음 → 제외)
쌍: chosen = 정답 응답, rejected = 오답 응답. rejected 유형: wrong(답은 냈지만 틀림) / no_answer(Answer 없음) /
    truncated(finish_reason=length). --pairs_per_item 개수만큼 (정답×오답 조합 안에서 중복 없이 무작위)
출력: scored.jsonl(응답별 점수), pairs.jsonl(TRL DPO 형식: prompt/chosen/rejected 대화 + images + meta),
      summary.json (문항 선택 통계, rejected 유형, 길이 편향 점검)
"""
import argparse, collections, importlib.util, itertools, json, os, random, statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
spec = importlib.util.spec_from_file_location("mmdl_utils", os.path.join(REPO, "eval_tasks/mmmu_mmdl/mmdl_utils.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
from lmms_eval.tasks.mmmu.utils import eval_open  # noqa: E402


def v12_score(question_type, gold, options, text, doc_id="dpo_x_0"):
    """v1.2 판정 0/1 과 파싱 결과."""
    doc = {"id": doc_id, "question_type": question_type, "answer": gold,
           "options": str(options if options else [])}
    random.seed(0)  # 공식 파서의 random fallback 을 결정적으로 (v1.2 는 어차피 fallback 을 오답 처리)
    acc = M.mmdl_process_results(doc, [text])["mmmu_acc"]
    p = acc["parsed_pred"][0]
    if question_type == "multiple-choice":
        ok = int(p == gold)
    else:
        ok = int(bool(eval_open(M.normalize_gold(doc), p)))
    return ok, acc["final_answer"], p


def rejected_type(r):
    if r["finish_reason"] == "length":
        return "truncated"
    if r["final_answer"] is None:
        return "no_answer"
    return "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--responses", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pairs_per_item", type=int, default=1)
    ap.add_argument("--rejected_prefer", choices=["any", "wrong", "no_answer"], default="any",
                    help="rejected 후보 중 우선할 유형 (없으면 나머지에서)")
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    pool = {r["pool_id"]: r for r in map(json.loads, open(a.pool))}
    by_q = collections.defaultdict(list)
    with open(f"{a.out_dir}/scored.jsonl", "w") as fo:
        for r in map(json.loads, open(a.responses)):
            q = pool[r["pool_id"]]
            r["correct"], r["final_answer"], r["parsed_pred"] = v12_score(q["question_type"], q["gold"], q["options"], r["text"])
            r["parsed_pred"] = r["parsed_pred"] if isinstance(r["parsed_pred"], str) else str(r["parsed_pred"])
            by_q[r["pool_id"]].append(r)
            fo.write(json.dumps({k: r[k] for k in ("pool_id", "seed", "correct", "final_answer", "parsed_pred",
                                                    "finish_reason", "n_tokens")}, ensure_ascii=False) + "\n")

    st = collections.Counter(); kdist = collections.Counter(); pairs = []
    for pid, rs in by_q.items():
        k = sum(r["correct"] for r in rs); kdist[f"{k}/{len(rs)}"] += 1
        if k == 0 or k == len(rs):
            st["skip_all_wrong" if k == 0 else "skip_all_correct"] += 1; continue
        st["selected_items"] += 1
        good = [r for r in rs if r["correct"]]
        bad = [r for r in rs if not r["correct"]]
        if a.rejected_prefer != "any":
            pref = [r for r in bad if rejected_type(r) == a.rejected_prefer]
            bad = pref or bad
        combos = list(itertools.product(good, bad)); rng.shuffle(combos)
        q = pool[pid]
        for c, rj in combos[: a.pairs_per_item]:
            pairs.append({
                "prompt": q["messages"],
                "chosen": [{"role": "assistant", "content": [{"type": "text", "text": c["text"].strip()}]}],
                "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rj["text"].strip()}]}],
                "images": q["images"],
                "meta": {"pool_id": pid, "dataset": q["dataset"], "source": q["source"], "question_type": q["question_type"],
                         "gold": q["gold"], "k_correct": sum(r["correct"] for r in rs), "n": len(rs),
                         "chosen_seed": c["seed"], "rejected_seed": rj["seed"], "rejected_type": rejected_type(rj),
                         "chosen_tokens": c["n_tokens"], "rejected_tokens": rj["n_tokens"],
                         "chosen_chars": len(c["text"]), "rejected_chars": len(rj["text"])}})
    with open(f"{a.out_dir}/pairs.jsonl", "w") as fo:
        for p in pairs:
            fo.write(json.dumps(p, ensure_ascii=False) + "\n")

    def length_bias(ps):
        if not ps:
            return None
        ct = [p["meta"]["chosen_tokens"] for p in ps]; rt = [p["meta"]["rejected_tokens"] for p in ps]
        longer = sum(c > r for c, r in zip(ct, rt)); shorter = sum(c < r for c, r in zip(ct, rt))
        return {"n": len(ps), "chosen_tok_median": statistics.median(ct), "rejected_tok_median": statistics.median(rt),
                "chosen_longer_frac": round(longer / len(ps), 3), "chosen_shorter_frac": round(shorter / len(ps), 3),
                "median_diff_chosen_minus_rejected": statistics.median(c - r for c, r in zip(ct, rt))}

    by_type = collections.defaultdict(list)
    for p in pairs:
        by_type[p["meta"]["rejected_type"]].append(p)
    all_r = [r for rs in by_q.values() for r in rs]
    summary = {
        "items": len(by_q), "responses": len(all_r),
        "response_accuracy": round(sum(r["correct"] for r in all_r) / max(1, len(all_r)), 4),
        "truncated_responses": sum(r["finish_reason"] == "length" for r in all_r),
        "no_answer_responses": sum(r["final_answer"] is None for r in all_r),
        "k_correct_dist": dict(sorted(kdist.items())), **st, "pairs": len(pairs),
        "pairs_per_item": a.pairs_per_item, "rejected_prefer": a.rejected_prefer,
        "rejected_type": {k: len(v) for k, v in by_type.items()},
        "pairs_by_dataset": dict(collections.Counter(p["meta"]["dataset"] for p in pairs)),
        "length_bias_all": length_bias(pairs),
        "length_bias_by_rejected_type": {k: length_bias(v) for k, v in by_type.items()},
    }
    json.dump(summary, open(f"{a.out_dir}/summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
