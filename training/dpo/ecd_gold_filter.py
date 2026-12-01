#!/usr/bin/env python
"""ECD gold 규칙 필터. DPO 쌍·자기 증류 양쪽에 같은 규칙을 쓴다.

남기는 ECD gold (그 외 ECD 는 제외, ECD 가 아닌 문항은 그대로 둔다):
  1) 숫자 값: 부호·통화기호·천단위 쉼표·소수 허용, 뒤에 % 또는 단위 최대 2단어(영문·/ 포함, 괄호 없음)
     예) 96, 0.857, 11.11%, $15, 37 m/s, 1210 million USD, 5 days, 2:3
  2) 한 단어 짧은 값: 공백 없는 토큰 1개, 20자 이하, 서술형 수량어 아님
     예) Green, Zinc, Decreasing, 5th
제외 예) Approximately 20, About 5, Twice, Dark orange, Green (#2ca02c), 25%, Web Applications, 0 to 100,
        4 (Thousands USD), Interest Rates(두 단어 이상 이름)

  python ecd_gold_filter.py <pool.jsonl> <out_pool.jsonl> [--scored scored.jsonl]
  - out_pool: 규칙 통과 풀(비ECD 포함). 통계는 stdout + <out_pool>.summary.json
  - --scored: 측정 결과(scored.jsonl)를 주면 0/4·1~3·4/4 분포가 규칙 적용 전후로 어떻게 바뀌는지 출력
"""
import argparse, collections, json, re

DESCRIPTIVE = {"approximately", "approx", "about", "around", "roughly", "nearly", "almost", "over", "under",
               "twice", "thrice", "double", "triple", "half", "quadruple", "several", "many", "few"}
NUM = r"[-+−]?[$€£¥₩]?\d[\d,]*(?:\.\d+)?"
NUMERIC = re.compile(rf"^{NUM}(?:\s*%|\s*:\s*{NUM}|(?:\s*[A-Za-z/°$€£¥%²³.]+){{0,2}})?$")
ONE_WORD = re.compile(r"^[^\s,()\[\]#]{1,20}$")


def gold_reason(g):
    """통과하면 None, 아니면 제외 사유 문자열."""
    g = (g or "").strip().strip("\"'").rstrip(".")
    if not g:
        return "empty"
    w = g.split()
    if w[0].lower().rstrip(",:") in DESCRIPTIVE:
        return "descriptive"
    if NUMERIC.match(g):
        return None
    if ONE_WORD.match(g):
        return "descriptive" if g.lower() in DESCRIPTIVE else None
    if "," in g:
        return "multi_value"
    if "(" in g or "#" in g:
        return "paren_or_hex"
    if re.search(r"\d", g):
        return "numeric_phrase"   # 0 to 100, After 50 GB 등
    return "multi_word"


def keep(rec):
    return rec.get("dataset") != "ecd" or gold_reason(rec.get("gold")) is None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pool"); ap.add_argument("out"); ap.add_argument("--scored")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pool)]
    reasons = collections.Counter(); ex = collections.defaultdict(list); kept = []
    for r in rows:
        if r.get("dataset") == "ecd":
            why = gold_reason(r.get("gold")); reasons[why or "kept"] += 1
            if why:
                if len(ex[why]) < 6:
                    ex[why].append(r["gold"])
                continue
        kept.append(r)
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ecd = sum(r.get("dataset") == "ecd" for r in rows)
    summ = {"pool": len(rows), "kept": len(kept), "ecd": n_ecd, "ecd_kept": reasons["kept"],
            "ecd_removed": n_ecd - reasons["kept"], "ecd_removed_by_reason": {k: v for k, v in reasons.items() if k != "kept"},
            "examples": ex}
    if a.scored:
        ids = {r["pool_id"]: r for r in rows}
        by = collections.defaultdict(int)
        for l in open(a.scored):
            s = json.loads(l); by[s["pool_id"]] += s["correct"]
        def dist(sel):
            c = collections.Counter(); [c.update([f"{v}/4"]) for p, v in by.items() if sel(p)]; return dict(sorted(c.items()))
        is_ecd = lambda p: ids[p]["dataset"] == "ecd"
        summ["measure"] = {"ecd_before": dist(is_ecd), "ecd_after": dist(lambda p: is_ecd(p) and keep(ids[p])),
                           "ecd_removed_dist": dist(lambda p: is_ecd(p) and not keep(ids[p])),
                           "all_after": dist(lambda p: keep(ids[p]))}
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))
