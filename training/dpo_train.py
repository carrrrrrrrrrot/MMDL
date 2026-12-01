#!/usr/bin/env python
"""선택적 DPO 학습 (TRL DPOTrainer + LoRA).

  python dpo_train.py --config configs/dpo_e_trunc.yaml [--key value ...]   # yaml 값을 CLI 로 덮어씀
  python dpo_train.py --config ... --check_batch 2                          # 학습 없이 배치를 디코딩해 확인

모델: model_path(원본 Qwen3-VL-4B-Instruct)에 새 LoRA 를 붙인다.
reference: ref_model=None + PEFT → DPOTrainer 가 어댑터를 끈 모델(= 원본)을 reference 로 쓴다.
데이터: score_pairs.py / build_pairs*.py 의 jsonl (prompt/chosen/rejected 대화 + images 경로).
        이미지 경로가 상대 경로면 MMDL_DATA 기준으로 읽는다.

평가와 맞춘 것, 주의할 것:
 1. 이미지 크기: processor 의 size 를 {min_pixels, max_pixels} 로 바꿔 평가(v1.2)와 같게 한다.
 2. 잘림: TRL collator 의 max_length 는 응답 끝("Answer:" 줄)을 자르므로 쓰지 않고(null),
    긴 쌍은 max_pair_tokens 로 미리 제외한다.
 3. 메모리: amp_bf16=false 는 모델을 bf16 으로 두되 logits 의 fp32 변환을 없앤다 (24GB 에서 OOM 방지).
 4. 재현성: LoRA 초기화는 TRL 이 set_seed 를 부르기 전에 일어나므로 seed 로 고정되지 않는다.
    seed 는 데이터 순서와 dropout 에만 적용된다. 다시 학습하면 다른 어댑터가 나온다 (README 4.3절).
"""
import argparse, json, os, sys, time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data_path, load_config  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--check_batch", type=int, default=0, help="학습 없이 collator 출력 N개를 디코딩")
    args, rest = ap.parse_known_args()
    return args, load_config(args.config, rest)


def main():
    args, cfg = parse_args()
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import DPOConfig, DPOTrainer

    processor = AutoProcessor.from_pretrained(cfg["model_path"])
    processor.image_processor.size = {"shortest_edge": cfg["min_pixels"], "longest_edge": cfg["max_pixels"]}  # 1번

    rows = [json.loads(l) for l in open(cfg["train_file"])]
    if cfg.get("max_pair_tokens"):  # 2번: 긴 쌍 제외 (응답 토큰 기준, 프롬프트·이미지 토큰은 별도)
        n0 = len(rows)
        rows = [r for r in rows if max(r["meta"]["chosen_tokens"], r["meta"]["rejected_tokens"]) <= cfg["max_pair_tokens"]]
        print(f"[data] max_pair_tokens {cfg['max_pair_tokens']} 초과 제외 {n0 - len(rows)}", flush=True)

    def strip_img(msgs):  # 대화의 image 항목은 자리표시만 남기고, 실제 이미지는 images 열로
        return [{"role": m["role"], "content": [{"type": "image"} if c["type"] == "image" else {"type": "text", "text": c["text"]}
                                                 for c in m["content"]]} for m in msgs]

    ds = Dataset.from_list([{"prompt": json.dumps(strip_img(r["prompt"])), "chosen": json.dumps(r["chosen"]),
                             "rejected": json.dumps(r["rejected"]), "images": r["images"]} for r in rows])

    def load(batch):  # 경로 → PIL, 대화 json → 리스트
        return {"prompt": [json.loads(x) for x in batch["prompt"]], "chosen": [json.loads(x) for x in batch["chosen"]],
                "rejected": [json.loads(x) for x in batch["rejected"]],
                "images": [[Image.open(data_path(p)).convert("RGB") for p in ps] for ps in batch["images"]]}
    ds.set_transform(load)

    if args.check_batch:
        from trl.trainer.dpo_trainer import DataCollatorForVisionPreference
        col = DataCollatorForVisionPreference(processor=processor, max_length=cfg.get("max_length"))
        tok = processor.tokenizer
        for i in range(args.check_batch):
            b = col([ds[i]])
            for j, name in enumerate(("chosen", "rejected")):
                ids, cm = b["input_ids"][j], b["completion_mask"][j].bool()
                print(f"== {i} {name}: len {len(ids)}, completion {int(cm.sum())}, grid {b['image_grid_thw'].tolist()}")
                print("[completion]", repr(tok.decode(ids[cm]))[:400])
                print("[before completion]", repr(tok.decode(ids[~cm][-8:])))
        return

    model = AutoModelForImageTextToText.from_pretrained(cfg["model_path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_cfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], bias="none",
                          target_modules=cfg["lora_target_modules"])
    targs = DPOConfig(
        output_dir=cfg["output_dir"], per_device_train_batch_size=1,
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"], warmup_ratio=cfg["warmup_ratio"], num_train_epochs=cfg["num_train_epochs"],
        max_steps=cfg.get("max_steps", -1), beta=cfg["beta"], loss_type=cfg.get("loss_type", ["sigmoid"]),
        loss_weights=cfg.get("loss_weights"),  # (c) RPO: loss_type [sigmoid, sft] + [1.0, rpo_alpha]. None = 균등(기존 동작)
        max_length=cfg.get("max_length"), gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=cfg.get("amp_bf16", True),  # False: 모델은 bf16 그대로, logits fp32 변환 없음 (OOM 방지)
        logging_steps=cfg.get("logging_steps", 10), save_strategy=cfg.get("save_strategy", "steps"),
        save_steps=cfg.get("save_steps", 100), save_total_limit=cfg.get("save_total_limit", 2), seed=cfg.get("seed", 42),
        report_to=[], remove_unused_columns=False, dataloader_num_workers=0,
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=targs, train_dataset=ds, processing_class=processor,
                         peft_config=peft_cfg)
    resume = cfg.get("resume_from_checkpoint")
    if resume == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(cfg["output_dir"]) if os.path.isdir(cfg["output_dir"]) else None
    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=resume)
    adir = os.path.join(cfg["output_dir"], "adapter")
    trainer.model.save_pretrained(adir)
    json.dump({"config": cfg, "metrics": out.metrics, "log_history": trainer.state.log_history, "n_pairs": len(rows)},
              open(os.path.join(cfg["output_dir"], "train_info.json"), "w"), indent=1, default=str)
    print(f"[dpo] done {time.time() - t0:.0f}s → {adir}")


if __name__ == "__main__":
    main()
