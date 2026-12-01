#!/usr/bin/env python
"""VisualWebInstruct qa.parquet → v1.2 학습 형식 (convert_v12 와 같은 스키마·문구·정책).

  python convert_vwi.py <qa.parquet> <leak_candidates.jsonl> <out_dir> [--image_root DIR] [--n 2000 --seed 3407]
1) 누수 제외: leak_check_mmmu.py 후보(모든 비율)의 질문을 정규화 문자열로 모아, 같은 정규화 질문의 모든 답 행을 제외
2) 변환 (status):
   - unsupported      : 이미지가 정확히 1장이 아님
   - no_final_answer  : 답에 "Answer:" 없음
   - short_no_reasoning: 마지막 "Answer:" 앞 추론이 15단어 미만
   - long_final_answer: 최종 답 40자 초과 (문장형)
   - not_applicable   : 최종 답이 Not Applicable/None/N/A 류
   - mc_answer_unmapped: 보기가 있는 문항인데 최종 답을 보기 글자로 못 바꿈
   - ok
   user: "Question: <image 1>\\n<질문>[\\nOptions:\\nA. …]\\n<v1.2 지시문>" (원본의 "Please conclude your answer as Answer: xxx…" 제거)
   assistant: <추론>.strip() + "\\nAnswer: <최종답>"
3) 파일럿 표본: ok 중 무작위 n건 (seed). 출력 converted_ok.jsonl(전체 ok), pilot_<n>.jsonl, summary.json
   이미지 경로는 image_root/<VWI 상대경로> (image_root 가 없으면 상대경로 그대로)
"""
import argparse, collections, json, os, random, re, sys
from urllib.parse import urlparse
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_v12 import SYSTEM_PROMPT, PRE_PROMPT, MC_PROMPT, OPEN_PROMPT, _split_choices, _clean_final  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("parquet"); ap.add_argument("leak"); ap.add_argument("out")
ap.add_argument("--image_root", default=""); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--seed", type=int, default=3407)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
BOILER = re.compile(r"\s*please conclude your answer as answer:? ?xxx at the end if possible\.?\s*", re.I)
NORM_BOILER = BOILER
def norm(t):
    t = NORM_BOILER.sub(" ", t or ""); t = re.sub(r"<image\s*\d*>", " ", t, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", t.lower())
NA = re.compile(r"^(not applicable|n/?a|none|unknown|cannot be determined|not determinable|not specified|no data|"
                r"not available|undetermined|not shown|not visible|indeterminate)\.?$", re.I)
ANS = re.compile(r"\**\s*(?:final |simple |short |revised |correct )?answer\s*\**\s*[:：]\s*\**", re.I)
OPT_INLINE = re.compile(r"(?m)^\s*\(?([A-H])[\.\)]\s+(.+)$")

leak_q = set()
for l in open(a.leak):
    c = json.loads(l)
    leak_q.add(c["old_idx"])  # 후보 행의 old_idx → 아래에서 그 질문의 정규화 문자열로 확장
pf = pq.ParquetFile(a.parquet)
leak_norm = set()
for b in pf.iter_batches(batch_size=50000, columns=["old_idx", "question"]):
    for r in b.to_pylist():
        if r["old_idx"] in leak_q:
            leak_norm.add(norm(r["question"]))


def options_of(q):
    body, opts = _split_choices(q)
    if opts:
        return body, opts
    ms = OPT_INLINE.findall(q)  # 헤더 없이 "A. …" 줄이 연속으로 있는 경우
    if len(ms) >= 2 and [m[0] for m in ms] == [chr(ord("A") + i) for i in range(len(ms))]:
        body = OPT_INLINE.sub("", q).strip()
        return body, [m[1].strip() for m in ms]
    return q, None


def convert(r):
    flags = {"domain": urlparse(r["url"] or "").netloc.replace("www.", "")}
    imgs = r["image"] or []
    if len(imgs) != 1:
        return "unsupported", None, flags
    q = BOILER.sub("\n", r["question"] or "").strip()
    body, opts = options_of(q)
    ans = (r["answer"] or "").strip()
    hits = list(ANS.finditer(ans))
    if not hits:
        return "no_final_answer", None, flags
    h = hits[-1]
    reasoning = ans[: h.start()].rstrip(" *\n").strip()
    final = _clean_final(ans[h.end():].strip().split("\n")[0])
    if not final:
        return "no_final_answer", None, flags
    if len(reasoning.split()) < 15:
        return "short_no_reasoning", None, flags
    if NA.match(final.strip("\"'` ")):
        return "not_applicable", None, flags
    if opts:
        f = final.strip("() .*")
        letters = [chr(ord("A") + i) for i in range(len(opts))]
        if len(f) == 1 and f.upper() in letters:
            final = f.upper()
        elif (hit := [letters[i] for i, o in enumerate(opts) if o.strip().lower() == final.strip().lower()]):
            final = hit[0]
        else:
            return "mc_answer_unmapped", None, flags
    elif len(final) > 40:
        return "long_final_answer", None, flags
    img = os.path.join(a.image_root, imgs[0]) if a.image_root else imgs[0]
    if opts:
        opt_text = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(opts))
        post = f"\n{body}\nOptions:\n{opt_text}\n{MC_PROMPT}"
    else:
        post = f"\n{body}\n{OPEN_PROMPT}"
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": PRE_PROMPT}, {"type": "image", "image": img},
                                         {"type": "text", "text": post}]},
            {"role": "assistant", "content": [{"type": "text", "text": f"{reasoning}\nAnswer: {final}"}]}]
    return "ok", {"idx": r["idx"], "id": f"vwi_{r['idx']}", "old_idx": r["old_idx"], "source": "VisualWebInstruct",
                  "question_type": "multiple-choice" if opts else "open", "messages": msgs, "images": [img],
                  "image_rel": imgs[0], "url": r["url"], "status": "ok", "flags": flags, "dataset": "vwi",
                  "raw_question": r["question"], "raw_answer": r["answer"]}, flags


st = collections.Counter(); ok_dom = collections.Counter(); ok = []
for b in pf.iter_batches(batch_size=20000):
    for r in b.to_pylist():
        st["rows"] += 1
        if norm(r["question"]) in leak_norm:
            st["excluded_leak"] += 1; continue
        s, rec, fl = convert(r); st[s] += 1
        if rec:
            ok.append(rec); ok_dom[fl["domain"]] += 1
with open(os.path.join(a.out, "converted_ok.jsonl"), "w") as f:
    for r in ok:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
rng = random.Random(a.seed); pilot = rng.sample(ok, min(a.n, len(ok)))
with open(os.path.join(a.out, f"pilot_{a.n}.jsonl"), "w") as f:
    for r in pilot:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
pd = collections.Counter(r["flags"]["domain"] for r in pilot)
summ = {"status": dict(st), "leak_norm_questions": len(leak_norm), "ok": len(ok),
        "ok_unique_questions": len({r["old_idx"] for r in ok}),
        "ok_mc": sum(r["question_type"] == "multiple-choice" for r in ok), "ok_top_domains": ok_dom.most_common(15),
        "pilot_n": len(pilot), "pilot_unique_questions": len({r["old_idx"] for r in pilot}),
        "pilot_unique_images": len({r["image_rel"] for r in pilot}), "pilot_mc": sum(r["question_type"] == "multiple-choice" for r in pilot),
        "pilot_top_domains": pd.most_common(10),
        "pilot_top_domain_share": round(pd.most_common(1)[0][1] / len(pilot), 3) if pilot else None}
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
