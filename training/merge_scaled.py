#!/usr/bin/env python
"""LoRA 변화량에 배율을 곱해 병합 (LoRA 약하게 섞기). merge_lora.py 는 수정하지 않고 그대로 호출한다.

  python merge_scaled.py --adapter <dir> --scale 0.25 --out <dir> [--base ...]
- 어댑터를 임시 폴더로 복사해 lora_B 텐서만 scale 배 → 병합 결과 W + scale·(α/r)·B·A
- 임시 어댑터로 merge_lora.py 실행 → out/MERGE_INFO.json 에 lora_scale, 원본 어댑터 경로·SHA256 추가
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True); ap.add_argument("--scale", type=float, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--base", default=None)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
src_w = os.path.join(a.adapter, "adapter_model.safetensors")
sha = hashlib.sha256(open(src_w, "rb").read()).hexdigest()
out_parent = os.path.dirname(os.path.abspath(a.out)); os.makedirs(out_parent, exist_ok=True)
with tempfile.TemporaryDirectory(dir=out_parent) as tmp:
    for f in ("adapter_config.json",):
        shutil.copy(os.path.join(a.adapter, f), tmp)
    sd = load_file(src_w)
    n = 0
    for k in sd:
        if "lora_B" in k:
            sd[k] = (sd[k].float() * a.scale).to(sd[k].dtype); n += 1
    save_file(sd, os.path.join(tmp, "adapter_model.safetensors"))
    print(f"[scaled] lora_B {n}개 × {a.scale}", flush=True)
    cmd = [sys.executable, os.path.join(here, "merge_lora.py"), "--adapter", tmp, "--out", a.out]
    if a.base:
        cmd += ["--base", a.base]
    subprocess.run(cmd, check=True)
info_p = os.path.join(a.out, "MERGE_INFO.json")
info = json.load(open(info_p))
info.update({"lora_scale": a.scale, "scaled_tensor": "lora_B", "source_adapter_path": os.path.realpath(a.adapter),
             "source_adapter_sha256": sha, "note": "adapter_path/adapter_sha256 는 배율을 곱한 임시 어댑터(삭제됨) 기준"})
json.dump(info, open(info_p, "w"), indent=2, ensure_ascii=False)
print(f"[scaled] 완료 {a.out} (scale {a.scale})")
