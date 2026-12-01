#!/usr/bin/env python
"""SFT1-main-0 학습 세트 생성.

- MAmmoTH ok (mammoth_shard1/ok/train.jsonl) 에서 long_final_answer 제외
- geo170k(qa) 2,000건, clevr_700k_new.json 1,000건 무작위 상한, 나머지 출처는 전부
- ECD train_ok 에서 서로 다른 이미지 5,000장 무작위 → 이미지당 QA 1개 무작위
- 합쳐 섞음 (seed 3407)
출력: <out>/train.jsonl, manifest.jsonl(학습 순서대로 dataset·idx·id·source), summary.json
"""
import collections, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import DATA  # noqa: E402

SEED = 3407
CAPS = {"geo170k(qa)": 2000, "clevr_700k_new.json": 1000}
N_ECD_IMAGES = 5000
M_TRAIN = f"{DATA}/mammoth_shard1/ok/train.jsonl"
E_TRAIN = f"{DATA}/ecd/train_ok.jsonl"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/sft1_main"

rng = random.Random(SEED)
os.makedirs(OUT, exist_ok=True)

# MAmmoTH
m_all = [json.loads(l) for l in open(M_TRAIN)]
m = [r for r in m_all if not r["flags"].get("long_final_answer")]
by_src = collections.defaultdict(list)
for r in m:
    by_src[r["source"]].append(r)
m_sel = []
for src in sorted(by_src):
    rows = by_src[src]
    if src in CAPS and len(rows) > CAPS[src]:
        rows = rng.sample(rows, CAPS[src])
    m_sel += rows
for r in m_sel:
    r["dataset"] = "mammoth"

# ECD
e_all = [json.loads(l) for l in open(E_TRAIN)]
by_img = collections.defaultdict(list)
for r in e_all:
    by_img[r["images"][0]].append(r)
imgs = rng.sample(sorted(by_img), N_ECD_IMAGES)
e_sel = [rng.choice(by_img[i]) for i in imgs]
for r in e_sel:
    r["dataset"] = "ecd"

data = m_sel + e_sel
rng.shuffle(data)
with open(f"{OUT}/train.jsonl", "w") as f:
    for r in data:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(f"{OUT}/manifest.jsonl", "w") as f:
    for r in data:
        f.write(json.dumps({"dataset": r["dataset"], "idx": r["idx"], "id": r["id"], "source": r["source"],
                            "question_type": r["question_type"], "image": r["images"][0]}, ensure_ascii=False) + "\n")

cnt = collections.Counter((r["dataset"], r["source"]) for r in data)
qt = collections.Counter((r["dataset"], r["question_type"]) for r in data)
summary = {"seed": SEED, "total": len(data), "mammoth_ok_all": len(m_all), "mammoth_after_long_final_excl": len(m),
           "mammoth_selected": len(m_sel), "ecd_ok_all": len(e_all), "ecd_images_available": len(by_img),
           "ecd_selected": len(e_sel), "caps": CAPS,
           "by_dataset_qtype": {f"{a}/{b}": v for (a, b), v in sorted(qt.items())},
           "by_source": {f"{a}/{b}": v for (a, b), v in cnt.most_common()}}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != "by_source"}, ensure_ascii=False, indent=1))
for k, v in list(summary["by_source"].items())[:15]:
    print(f"  {v:6d}  {k}")
