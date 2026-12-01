#!/usr/bin/env python
"""DPO 후보 응답 생성: 병합 모델로 문항당 응답 K개(서로 다른 시드)를 vLLM 0.11 로 만든다.

  PY=~/anaconda3/envs/vllm011/bin/python   # 평가 env (읽기 전용으로 사용, 패키지 설치 안 함)
  $PY -I gen_responses.py --model <병합 모델 폴더> --pool pool.jsonl --out responses.jsonl \\
      [--seeds 3407 1 2 3] [--max_tokens 4096] [--limit N]

평가(v1.2, scripts/run_mmmu_eval.sh → lmms-eval vllm chat, is_qwen3_vl=True)와 같게 맞춘 것:
  - LLM 인자: gpu_memory_utilization 0.85, max_model_len 40960, limit_mm_per_prompt image 7,
    mm_processor_kwargs min_pixels 4096 / max_pixels 16,777,216, seed=1 (LLM 생성자)
  - 이미지: qwen_vl_utils.fetch_image({"image": PIL RGB}, image_patch_size=16) (mmdl_doc_to_messages 와 같음)
    → lmms_eval.protocol.ChatMessages.to_qwen3_vl_openai_messages() 로 PNG base64 변환 → LLM.chat()
  - system "You are a helpful assistant." + user (pool 의 messages 그대로 = v1.2 프롬프트)
  - SamplingParams: temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.0, presence_penalty 1.5, seed=요청별
다른 점: max_tokens 기본 4096 (평가 16384). 잘림은 finish_reason=="length" 로 남긴다.
출력 한 줄 = 응답 하나: pool_id, seed, text, finish_reason, n_tokens, prompt_tokens
"""
import argparse, json, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[3407, 1, 2, 3])
ap.add_argument("--max_tokens", type=int, default=4096)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=1024, help="한 번에 LLM.chat 에 넘기는 요청 수 (응답 단위)")
ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
ap.add_argument("--max_num_seqs", type=int, default=0, help="동시 시퀀스 수 상한 (0=vLLM 기본 256). 04:19 샘플러 OOM 대응")
a = ap.parse_args()

from PIL import Image
from qwen_vl_utils import fetch_image
from lmms_eval.protocol import ChatMessages
from vllm import LLM, SamplingParams

pool = [json.loads(l) for l in open(a.pool)]
if a.limit:
    pool = pool[: a.limit]
done = set()
if os.path.exists(a.out):  # 이어서 생성
    for l in open(a.out):
        x = json.loads(l); done.add((x["pool_id"], x["seed"]))
print(f"[gen] 문항 {len(pool)} × 시드 {a.seeds} (이미 생성 {len(done)})", flush=True)


def to_openai(rec):
    raw = []
    for m in rec["messages"]:
        content = []
        for c in m["content"]:
            if c["type"] == "image":
                img = fetch_image({"image": Image.open(c["image"]).convert("RGB")}, image_patch_size=16)
                content.append({"type": "image", "url": img})
            else:
                content.append({"type": "text", "text": c["text"]})
        raw.append({"role": m["role"], "content": content})
    return ChatMessages(messages=raw).to_qwen3_vl_openai_messages({})


llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=40960,
          limit_mm_per_prompt={"image": 7}, mm_processor_kwargs={"min_pixels": 4096, "max_pixels": 16777216},
          trust_remote_code=True, seed=1, **({"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}))
jobs = [(rec, s) for rec in pool for s in a.seeds if (rec["pool_id"], s) not in done]
t0 = time.time()
with open(a.out, "a") as fo:
    for b in range(0, len(jobs), a.batch):
        chunk = jobs[b: b + a.batch]
        cache = {}
        msgs = []
        for rec, s in chunk:
            if rec["pool_id"] not in cache:
                cache[rec["pool_id"]] = to_openai(rec)
            msgs.append(cache[rec["pool_id"]])
        params = [SamplingParams(max_tokens=a.max_tokens, temperature=0.7, top_p=0.8, top_k=20,
                                 repetition_penalty=1.0, presence_penalty=1.5, seed=s) for _, s in chunk]
        outs = llm.chat(messages=msgs, sampling_params=params)
        for (rec, s), o in zip(chunk, outs):
            c = o.outputs[0]
            fo.write(json.dumps({"pool_id": rec["pool_id"], "seed": s, "text": c.text, "finish_reason": c.finish_reason,
                                 "n_tokens": len(c.token_ids), "prompt_tokens": len(o.prompt_token_ids or [])},
                                ensure_ascii=False) + "\n")
        fo.flush()
        print(f"[gen] {min(b + a.batch, len(jobs))}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
print("[gen] done")
