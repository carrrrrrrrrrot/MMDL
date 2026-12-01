#!/usr/bin/env python
"""Selective DPO 문항 풀: SFT1 학습에 쓰지 않은 문항 중 v1.2 채점으로 자동 판정 가능한 것만 고른다.

  python build_pool.py [--out $MMDL_DATA/dpo_pool] [--cap geo170k(qa)=1000 --cap clevr_700k_new.json=500]
                       [--n_ecd 2000] [--seed 3407]
원천
  - MAmmoTH: mammoth_shard1/converted.jsonl 의 status ok 중 long_final_answer 제외, SFT1 manifest 의 mammoth idx 제외
  - ECD    : ecd/converted_ecd.jsonl 의 status ok 중 SFT1 에 쓴 이미지 제외, 이미지당 1문항(무작위)
자동 채점 가능 기준 (v1.2 판정에 넣을 정답 gold 를 만들 수 있는 것)
  - 객관식: 정답이 보기 글자 하나 (A~)이고 user 본문에서 보기 목록을 복원할 수 있음
  - 정답이 "Not Applicable", "None" 같은 무응답형이면 제외
  - open : 최종 답이 숫자(단위·% 허용, 예 "17.31%", "36.0", "-0.13") 이거나 3단어·25자 이하 짧은 문자열
           (v1.2 open 채점 = parse_open_response 가 숫자/문자열로 비교하므로 문장형은 판정 불가)
yes/no 제외: clevr 는 정답이 yes/no 인 문항 제외 (우연 정답 확률이 높아 DPO 신호가 약함)
출처 상한: SFT1 과 같은 취지로 geo170k(qa), clevr 를 무작위 상한 (--cap 로 조정)
출력: pool.jsonl (pool_id, dataset, source, idx, question_type, gold, options, messages[system,user], images, sft_answer),
      summary.json (후보 수, 출처별 분포, 탈락 사유)
"""
import argparse, collections, json, os, random, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import DATA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=f"{DATA}/dpo_pool")
ap.add_argument("--mammoth", default=f"{DATA}/mammoth_shard1/ok/train.jsonl")
ap.add_argument("--ecd", default=f"{DATA}/ecd/train_ok.jsonl")
ap.add_argument("--sft_manifest", default=f"{DATA}/sft1_main/manifest.jsonl")
ap.add_argument("--cap", action="append", default=None, help="source=N (여러 번)")
ap.add_argument("--n_ecd", type=int, default=2000, help="ECD 문항 수 상한 (이미지당 1개)")
ap.add_argument("--seed", type=int, default=3407)
ap.add_argument("--exclude_yesno_source", action="append", default=None,
                help="정답이 yes/no 인 문항을 뺄 출처 (기본: clevr_700k_new.json)")
a = ap.parse_args()
caps = {"geo170k(qa)": 1000, "clevr_700k_new.json": 500}
for c in a.cap or []:
    k, v = c.rsplit("=", 1); caps[k] = int(v)
yesno_src = set(a.exclude_yesno_source or ["clevr_700k_new.json"])
rng = random.Random(a.seed)
os.makedirs(a.out, exist_ok=True)

NUM = re.compile(r"^[-+]?\$?\s*\d[\d,]*(\.\d+)?\s*(%|[a-zA-Z°/²³ ]{0,12})?$")
OPT_BLOCK = re.compile(r"\nOptions:\n(.*?)\nThink step by step", re.S)
OPT_LINE = re.compile(r"^([A-Z])\. (.*)$")


def user_text(r):
    return "".join(c.get("text", "<image>") for c in r["messages"][1]["content"])


def final_answer(r):
    fin = r["messages"][-1]["content"][0]["text"].rstrip().split("\n")[-1][len("Answer: "):].strip()
    return fin.strip().strip("\"'`").rstrip(".").strip("\"'`").strip()  # '"no."' → 'no' (gold 비교용)


NON_ANSWER = re.compile(r"^(not applicable|n/?a|none|unknown|cannot be determined|not determinable|not specified|"
                        r"no data|not available|undetermined|not shown|not visible|indeterminate)\.?$", re.I)


def gradable(r):
    """(ok, gold, options, reason)"""
    fin = final_answer(r)
    if NON_ANSWER.match(fin):
        return False, None, None, "gold_is_non_answer"
    if r["question_type"] == "multiple-choice":
        m = OPT_BLOCK.search(user_text(r))
        if not m:
            return False, None, None, "mc_options_not_found"
        opts = []
        for line in m.group(1).split("\n"):
            mm = OPT_LINE.match(line)
            if not mm or mm.group(1) != chr(ord("A") + len(opts)):
                return False, None, None, "mc_options_malformed"
            opts.append(mm.group(2))
        if not (len(fin) == 1 and "A" <= fin <= chr(ord("A") + len(opts) - 1)):
            return False, None, None, "mc_gold_not_letter"
        return True, fin, opts, "mc"
    if NUM.match(fin):
        return True, fin, None, "open_numeric"
    if len(fin.split()) <= 3 and len(fin) <= 25:
        return True, fin, None, "open_short_string"
    return False, None, None, "open_not_short"


used_m, used_img = set(), set()
for l in open(a.sft_manifest):
    x = json.loads(l)
    (used_m.add(x["idx"]) if x["dataset"] == "mammoth" else used_img.add(x["image"]))

stat = collections.Counter()
pool = []
# MAmmoTH
by_src = collections.defaultdict(list)
for l in open(a.mammoth):
    r = json.loads(l); stat["mammoth_ok"] += 1
    if r["flags"].get("long_final_answer"):
        stat["mammoth_drop_long_final"] += 1; continue
    if r["idx"] in used_m:
        stat["mammoth_drop_used_in_sft1"] += 1; continue
    ok, gold, opts, why = gradable(r)
    if ok and r["source"] in yesno_src and gold.lower() in ("yes", "no"):
        ok, why = False, "yesno_excluded"
    stat[f"mammoth_{why}"] += 1
    if ok:
        by_src[r["source"]].append((r, gold, opts))
for src in sorted(by_src):
    rows = by_src[src]
    if src in caps and len(rows) > caps[src]:
        stat[f"mammoth_cap_{src}"] = len(rows) - caps[src]
        rows = rng.sample(rows, caps[src])
    for r, gold, opts in rows:
        pool.append(("mammoth", r, gold, opts))
# ECD
by_img = collections.defaultdict(list)
for l in open(a.ecd):
    r = json.loads(l); stat["ecd_ok"] += 1
    if r["images"][0] in used_img:
        stat["ecd_drop_image_used_in_sft1"] += 1; continue
    ok, gold, opts, why = gradable(r)
    stat[f"ecd_{why}"] += 1
    if ok:
        by_img[r["images"][0]].append((r, gold, opts))
imgs = sorted(by_img)
rng.shuffle(imgs)
stat["ecd_images_available"] = len(imgs)
for im in imgs[: a.n_ecd]:
    r, gold, opts = rng.choice(by_img[im])
    pool.append(("ecd", r, gold, opts))

rng.shuffle(pool)
dist = collections.Counter()
with open(f"{a.out}/pool.jsonl", "w") as f:
    for i, (ds, r, gold, opts) in enumerate(pool):
        rec = {"pool_id": f"dpo_{ds}_{r['idx']}", "dataset": ds, "source": r["source"], "idx": r["idx"],
               "question_type": r["question_type"], "gold": gold, "options": opts,
               "messages": r["messages"][:2], "images": r["images"],
               "sft_answer": r["messages"][-1]["content"][0]["text"]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        dist[(ds, r["source"], r["question_type"])] += 1
summary = {"seed": a.seed, "caps": caps, "exclude_yesno_source": sorted(yesno_src), "n_ecd": a.n_ecd, "total": len(pool), "stat": dict(stat),
           "by_dataset_qtype": dict(collections.Counter(f"{d}/{q}" for (d, s, q) in dist.elements())),
           "by_source": {f"{d}/{s}/{q}": v for (d, s, q), v in dist.most_common()}}
json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != "by_source"}, indent=1, ensure_ascii=False))
for k, v in list(summary["by_source"].items())[:15]:
    print(f"  {v:6d} {k}")
