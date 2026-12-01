#!/usr/bin/env python
"""Qwen3-VL-4B LoRA SFT (TRL SFTTrainer). 학습 데이터는 data_prep/convert_v12.py 형식(v1.2 평가 프롬프트).

  python sft_train.py --config configs/sft_pilot.yaml [--key value ...]   # yaml 값을 CLI 로 덮어씀
  python sft_train.py --config ... --check_batch 3     # 학습 없이 배치 3개를 디코딩해 라벨·이미지 위치 확인
  python sft_train.py --config ... --profile 10 --max_pixels 401408
        # 가장 긴 샘플 10개로 10 step(GA=1) 돌리며 step별 peak VRAM·시간·이미지 토큰을 CSV 로 기록

라벨: assistant 답안 토큰(+ 끝의 <|im_end|>)만 학습, system/user/이미지 토큰과 패딩은 -100.
  prompt(=system+user, add_generation_prompt) 를 같은 이미지로 토큰화한 길이만큼 앞을 가린다.
  prompt 토큰이 전체 토큰의 앞부분과 정확히 같은지 샘플마다 검사한다.
이미지: 평가(mmdl_utils.py)와 같은 qwen_vl_utils.fetch_image(image_patch_size=16) 로 미리 크기를 맞추고,
  processor 가 다시 바꾸지 않도록 image_processor 의 size 를 [min_pixels, max_pixels] 로 맞춘다.
max_length 를 넘는 샘플은 자르지 않고 제외한다 (마지막 Answer 줄 보호).
중간 저장: save_strategy=steps, save_steps=N, save_total_limit=K → output_dir/checkpoint-<step>/ (어댑터+optimizer+
  scheduler+rng+trainer_state), 최근 K개만 유지. 이어서 학습: --resume_from_checkpoint auto (마지막 checkpoint) 또는 경로.
  학습이 끝나면 output_dir/adapter/ 에 최종 어댑터를 따로 저장한다.
"""
import argparse, csv, json, os, sys, time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data_path, load_config  # noqa: E402

IGNORE = -100


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--check_batch", type=int, default=0)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--profile_csv", default=None)
    args, rest = ap.parse_known_args()
    return args, load_config(args.config, rest)  # --key value 로 yaml 덮어쓰기


def load_image(path, cfg):
    from qwen_vl_utils import fetch_image
    img = Image.open(data_path(path)).convert("RGB")
    return fetch_image({"image": img, "min_pixels": cfg["min_pixels"], "max_pixels": cfg["max_pixels"]},
                       image_patch_size=16)


class V12Collator:
    def __init__(self, processor, cfg):
        self.p, self.cfg = processor, cfg
        self.pad_id = processor.tokenizer.pad_token_id
        self.im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.last_stats = []

    @staticmethod
    def _strip(messages):
        out = []
        for m in messages:
            content = [{"type": "image"} if c["type"] == "image" else {"type": "text", "text": c["text"]}
                       for c in m["content"]]
            out.append({"role": m["role"], "content": content})
        return out

    def encode(self, ex):
        msgs = self._strip(ex["messages"])
        assert msgs[-1]["role"] == "assistant"
        images = [load_image(c["image"], self.cfg) for m in ex["messages"] for c in m["content"] if c["type"] == "image"]
        full = self.p.apply_chat_template(msgs, tokenize=False)
        prompt = self.p.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        assert full.startswith(prompt), "prompt 가 전체 텍스트의 앞부분이 아님"
        enc = self.p(text=[full], images=images or None, return_tensors="pt")
        penc = self.p(text=[prompt], images=images or None, return_tensors="pt")
        ids = enc["input_ids"][0]
        plen = penc["input_ids"].shape[1]
        assert torch.equal(ids[:plen], penc["input_ids"][0]), "prompt 토큰이 전체 토큰의 앞부분과 다름"
        labels = ids.clone()
        labels[:plen] = IGNORE
        # 마지막 <|im_end|> 뒤(줄바꿈)는 학습하지 않음
        ends = (ids == self.im_end).nonzero().flatten()
        if len(ends):
            labels[ends[-1] + 1:] = IGNORE
        grid = enc.get("image_grid_thw")
        n_img_tok = int(grid.prod(-1).sum() // (self.p.image_processor.merge_size ** 2)) if grid is not None else 0
        return {"input_ids": ids, "labels": labels, "pixel_values": enc.get("pixel_values"),
                "image_grid_thw": grid, "n_img_tok": n_img_tok, "prompt_len": plen}

    def __call__(self, examples):
        encs = [self.encode(ex) for ex in examples]
        L = max(len(e["input_ids"]) for e in encs)
        ids = torch.full((len(encs), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(encs), L), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(encs), L), dtype=torch.long)
        for i, e in enumerate(encs):  # 오른쪽 패딩
            n = len(e["input_ids"])
            ids[i, :n], labels[i, :n], mask[i, :n] = e["input_ids"], e["labels"], 1
        batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}
        pv = [e["pixel_values"] for e in encs if e["pixel_values"] is not None]
        if pv:
            batch["pixel_values"] = torch.cat(pv)
            batch["image_grid_thw"] = torch.cat([e["image_grid_thw"] for e in encs if e["image_grid_thw"] is not None])
        self.last_stats = [{"seq_len": len(e["input_ids"]), "n_img_tok": e["n_img_tok"],
                            "n_label_tok": int((e["labels"] != IGNORE).sum())} for e in encs]
        return batch


def check_batch(collator, data, n):
    tok = collator.p.tokenizer
    for ex in data[:n]:
        b = collator([ex])
        ids, lab = b["input_ids"][0], b["labels"][0]
        st = collator.last_stats[0]
        print("=" * 100)
        print(f"idx {ex.get('idx')} source {ex.get('source')} | seq_len {st['seq_len']} | img_tok {st['n_img_tok']} | "
              f"label_tok {st['n_label_tok']} | pixel_values {tuple(b['pixel_values'].shape)} grid {b['image_grid_thw'].tolist()}")
        txt = tok.decode(ids, skip_special_tokens=False)
        # 이미지 패드 토큰을 줄여서 표시
        pad = "<|image_pad|>"
        print("[전체 입력, image_pad 축약]\n" + txt.replace(pad * st["n_img_tok"], f"<|image_pad|>×{st['n_img_tok']}"))
        lab_ids = ids[lab != IGNORE]
        print("[라벨이 걸린 토큰만 디코딩]\n" + repr(tok.decode(lab_ids, skip_special_tokens=False)))
        first = int((lab != IGNORE).nonzero()[0])
        print(f"[라벨 시작 직전 토큰] {tok.decode(ids[max(0, first - 6):first])!r}")
        img_pos = (ids == tok.convert_tokens_to_ids(pad)).nonzero().flatten()
        print(f"[이미지 토큰 위치] {int(img_pos[0])}..{int(img_pos[-1])}, 그 사이 라벨 -100 여부: "
              f"{bool((lab[img_pos] == IGNORE).all())}; 이미지 앞 텍스트: "
              f"{tok.decode(ids[max(0, int(img_pos[0]) - 6):int(img_pos[0])])!r}")
        print(f"[마지막 라벨 줄] {tok.decode(lab_ids).strip().splitlines()[-1]!r}  잘림 없음: {st['seq_len'] <= collator.cfg['max_length']}")


def main():
    args, cfg = parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText, TrainerCallback
    from peft import LoraConfig, get_peft_model
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    processor = AutoProcessor.from_pretrained(cfg["base_model"])
    processor.image_processor.size = {"shortest_edge": cfg["min_pixels"], "longest_edge": cfg["max_pixels"]}
    collator = V12Collator(processor, cfg)
    data = [json.loads(l) for l in open(cfg["train_file"])]
    data = [d for d in data if d.get("status", "ok") == "ok" and d["messages"][-1]["role"] == "assistant"]

    if args.check_batch:
        check_batch(collator, data, args.check_batch)
        return

    # 길이 측정 → max_length 초과 샘플 제외 (자르지 않음)
    t0 = time.time()
    lens = []
    for d in data:
        e = collator.encode(d)
        lens.append((len(e["input_ids"]), e["n_img_tok"]))
    keep = [d for d, (L, _) in zip(data, lens) if L <= cfg["max_length"]]
    Ls = sorted(L for L, _ in lens); its = sorted(t for _, t in lens)
    print(f"[data] {len(data)}개, max_length {cfg['max_length']} 초과 제외 {len(data) - len(keep)}개 | "
          f"seq_len 중앙 {Ls[len(Ls)//2]} 최대 {Ls[-1]} | img_tok 중앙 {its[len(its)//2]} 최대 {its[-1]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if args.profile:  # 가장 긴 샘플부터 → 최악의 경우 VRAM
        order = sorted(range(len(data)), key=lambda i: -lens[i][0])
        keep = [data[i] for i in order if lens[i][0] <= cfg["max_length"]][: args.profile]
        cfg.update(gradient_accumulation_steps=1, max_steps=args.profile, num_train_epochs=1, warmup_ratio=0.0)

    model = AutoModelForImageTextToText.from_pretrained(cfg["base_model"], dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda")
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], bias="none",
                      target_modules=cfg["lora_target_modules"], revision=cfg.get("base_revision"))
    model = get_peft_model(model, lcfg)
    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    n_tr = sum(x for _, x in trainable)
    print(f"[lora] trainable tensors {len(trainable)}, params {n_tr:,}, visual 포함 "
          f"{any('visual' in n for n, _ in trainable)}", flush=True)
    for n, x in trainable[:4] + trainable[-2:]:
        print(f"   {n} {x}")

    class StepStats(TrainerCallback):
        def __init__(self):
            self.rows = []
        def on_step_begin(self, a, s, c, **kw):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); self.t = time.time()
        def on_step_end(self, a, s, c, **kw):
            torch.cuda.synchronize()
            r = {"step": s.global_step, "sec": round(time.time() - self.t, 2),
                 "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                 "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
            r.update(collator.last_stats[-1] if collator.last_stats else {})
            self.rows.append(r)
            print(f"[step] {r}", flush=True)

    cb = StepStats()
    targs = SFTConfig(
        output_dir=cfg["output_dir"], per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"], learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"], warmup_ratio=cfg["warmup_ratio"],
        num_train_epochs=cfg["num_train_epochs"], max_steps=cfg["max_steps"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=cfg["bf16"],
        logging_steps=cfg["logging_steps"], save_strategy=cfg["save_strategy"], seed=cfg["seed"],
        save_steps=cfg.get("save_steps", 500), save_total_limit=cfg.get("save_total_limit", 2),
        report_to=[], remove_unused_columns=False, max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True}, dataloader_num_workers=2,
    )
    ds = Dataset.from_list([{"messages": json.dumps(d["messages"]), "images": d["images"]} for d in keep])

    def collate(rows):  # messages 는 json 문자열로 넘겨 arrow 스키마 문제를 피함
        return collator([{"messages": json.loads(r["messages"])} for r in rows])

    trainer = SFTTrainer(model=model, args=targs, train_dataset=ds, processing_class=processor,
                         data_collator=collate, callbacks=[cb])
    # 이어서 학습: resume_from_checkpoint = auto(output_dir 의 마지막 checkpoint-*) | 경로 | null
    resume = cfg.get("resume_from_checkpoint")
    if resume == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(cfg["output_dir"]) if os.path.isdir(cfg["output_dir"]) else None
    print(f"[resume] {resume}", flush=True)
    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=resume)
    print(f"[train] {out.metrics} ({time.time() - t0:.0f}s), max reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB")

    if args.profile:
        path = args.profile_csv or os.path.join(cfg["output_dir"], f"profile_maxpix{cfg['max_pixels']}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cb.rows[0])); w.writeheader(); w.writerows(cb.rows)
        print(f"[profile] → {path}")
        return

    adir = os.path.join(cfg["output_dir"], "adapter")
    model.save_pretrained(adir)
    hist = [h for h in trainer.state.log_history if "loss" in h]
    json.dump({"config": cfg, "train_metrics": out.metrics, "log_history": trainer.state.log_history,
               "n_train": len(keep), "trainable_params": n_tr, "step_stats": cb.rows},
              open(os.path.join(cfg["output_dir"], "train_info.json"), "w"), indent=1, default=str)
    print(f"[save] {adir} | loss 처음 {hist[0]['loss'] if hist else None} 마지막 {hist[-1]['loss'] if hist else None}")


if __name__ == "__main__":
    main()
