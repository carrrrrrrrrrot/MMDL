# MMDL 5팀 — Qwen3-VL-4B-Instruct의 MMMU 성능 개선

Qwen3-VL-4B-Instruct를 MMMU validation 900문항으로 평가하고, SFT·DPO·GRPO로 성능을 개선한 코드와 결과입니다.
최종 모델은 **원본 모델이 4,096토큰 안에 답을 끝내지 못한 응답을 rejected로 쓴 DPO 모델**(발표의 "라", 코드 이름 `dpo_e_trunc`)입니다.

## 1. 결과

모두 RTX 4090에서 같은 평가 코드(v1.2)로 측정했습니다. val의 ±는 샘플링 seed 3개(3407, 1, 2)의 표본 표준편차입니다.

| 모델 | MMMU val 900문항 | 원본 대비 | `Answer:` 없는 응답 (seed 3407/1/2) | 결과 파일 |
|---|---|---|---|---|
| 원본 Qwen3-VL-4B-Instruct | 61.70 ± 0.17 (555/557/554) | – | 90 / 93 / 85 | [`results/runs/M4_final`](results/runs/M4_final/summary.md) |
| **최종 모델 (라)** | **65.15 ± 0.72** (593/586/580) | **+3.44%p** | 24 / 36 / 32 | [`results/final/dpo_e_trunc`](results/final/dpo_e_trunc/summary.md) |
| (라) 재학습 1 | 63.67 ± 0.88 (576/579/564) | +1.96%p | 31 / 23 / 33 | [`results/final/dpo_e_retrain1`](results/final/dpo_e_retrain1/summary.md) |
| (라) 재학습 2 | 63.93 ± 1.45 (571/590/565) | +2.22%p | 37 / 33 / 39 | [`results/final/dpo_e_retrain2`](results/final/dpo_e_retrain2/summary.md) |
| (라) + GRPO | 64.44 ± 0.77 (584/572/584) | +2.74%p ((라) 대비 −0.70%p) | 36 / 35 / 31 | [`results/final/grpo_on_dpo_e`](results/final/grpo_on_dpo_e/summary.md) |

- **같은 설정으로 세 번 학습한 평균은 64.25%(+2.54%p, 학습 실행 간 표준편차 0.79%p)입니다.** 65.15%는 세 실행 중 가장 높은 값이므로, 방법의 효과는 이 평균으로 보는 것이 적절합니다.
- MMMU val은 모델을 고를 때도 사용했습니다. 아래는 학습이나 모델 선택에 쓰지 않은 문항의 결과입니다 (seed 3407 한 번).

| 벤치마크 | 문항 수 | 원본 | 최종 모델 (라) | 차이 (부호검정 p) |
|---|---|---|---|---|
| MMMU test | 10,500 | 59.15% | 63.09% | +3.93%p (9.7e-24) |
| MMMU-Pro standard, 보기 10개 | 1,153 | 52.99% | 55.85% | +2.86%p (0.019) |
| MMMU-Pro standard, 보기 4개 | 1,153 | 59.58% | 64.70% | +5.12%p (4.2e-05) |

- MMMU test는 데이터셋(revision `98e6ac0c`)에 공개된 정답으로 직접 채점한 값이며, 공식 리더보드 점수가 아닙니다.
- MMMU-Pro는 전체 1,730문항에서 MMMU val과 같은 577문항을 뺀 결과입니다.
- 개선은 주로 **답을 끝내지 못하는 응답이 줄어든 데서** 나왔습니다. MMMU test에서 원본이 답을 낸 9,118문항만 보면 순 61문항을 잃었습니다 (새로 맞힘 582, 새로 틀림 643).
- 결과 요약은 [`results/final/mmmu_test`](results/final/mmmu_test), [`results/final/mmmu_pro`](results/final/mmmu_pro)에 있고, 시도한 실험 전체의 seed별 점수는 [`results/final/experiments.csv`](results/final/experiments.csv)에 있습니다.

## 2. 재현 방법 선택

| 방법 | 하는 일 | GPU | 시간 (RTX 4090) | 기대 결과 |
|---|---|---|---|---|
| **① 재채점** (3.2절) | 저장된 응답의 점수를 다시 계산 | 불필요 | 몇 초 | 1절의 val 점수가 **그대로** 나옴 |
| **② 재평가** (3.3절) | 제공한 어댑터를 병합해 val 900문항을 다시 풀고 채점 | 24GB | (라) seed당 약 1시간 10분, 원본 약 2시간 | 생성 결과에 따라 **점수가 조금 달라질 수 있음** |
| **③ 재학습** (4절) | 제공한 학습 쌍으로 DPO를 다시 학습 | 24GB | 학습 약 50분 (평가 별도) | **다른 어댑터가 나옴** (4.3절) |

## 3. 평가

평가 코드의 전체 명세(프롬프트, 생성·채점 설정, Qwen3-VL 공개 평가 코드와의 차이, 한계)는 [`docs/eval_pipeline.md`](docs/eval_pipeline.md)에 있습니다.
원본과 모든 학습 모델을 같은 task(`mmmu_val_mmdl`, `metadata.version: 1.2`)로 평가했습니다.

### 3.1 환경, 모델, 데이터

```bash
git clone https://github.com/carrrrrrrrrrot/MMDL.git && cd MMDL
conda create -n vllm011 python=3.10 -y
conda activate vllm011
pip install -r requirements.txt               # vllm 0.11.0, torch 2.8.0 (CUDA 12.8), transformers 4.57.1 등
pip install --no-deps -e code/lmms-eval       # 이 repo에 포함된 lmms-eval 0.7.3 (수정 없음)
```

- 확인한 환경: RTX 4090 24GB 1장, NVIDIA 드라이버 550.78. 평가 peak VRAM은 약 23GB입니다.
- ①만 실행한다면 아래 모델과 데이터는 받지 않아도 됩니다.

```bash
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --local-dir <MODEL_DIR>
huggingface-cli download MMMU/MMMU --repo-type dataset --revision 98e6ac0cb9b7b2cd2c991b85a50762edc4aedc68 --local-dir <DATA_ROOT>
```

- `<DATA_ROOT>/<과목>/validation-*.parquet`이 30개 있어야 합니다. 스크립트가 개수를 확인합니다.
- 모델은 revision을 고정하기 위해 **로컬 경로**로 넘깁니다.

### 3.2 ① 저장된 응답 재채점 (GPU 불필요)

```bash
python scripts/summarize_results.py results/runs/M4_final           # 원본:  61.70 ± 0.17
python scripts/summarize_results.py results/final/dpo_e_trunc       # 최종:  65.15 ± 0.72
python scripts/summarize_results.py results/final/dpo_e_retrain1    # 63.67 ± 0.88
python scripts/summarize_results.py results/final/dpo_e_retrain2    # 63.93 ± 1.45
python scripts/summarize_results.py results/final/grpo_on_dpo_e     # 64.44 ± 0.77
```

- 과목별 정확도, 종합 점수(= 30과목 평균 = 정답 수 / 900), `Answer:` 없는 응답 수를 출력합니다. `--out <파일>`을 붙이면 파일로 저장합니다.
- 먼저 실행 당시 lmms-eval이 기록한 점수와 맞는지 확인한 뒤, v1.2 기준으로 다시 채점합니다.
- 출력의 "공식 관례 점수"는 무응답 객관식에 **MMMU 파서의 random fallback**을 적용한 참고 점수입니다. Qwen3-VL 공개 평가 코드의 채점 방식과는 다릅니다.
- MMMU test와 MMMU-Pro는 요약 파일만 있고 전체 응답은 용량 때문에 넣지 않아, ①로 다시 채점할 수 없습니다.

### 3.3 ② 모델 평가

**원본 모델**

```bash
PYTHON=$(which python) bash scripts/run_mmmu_eval.sh \
    --model_path <MODEL_DIR> --data_root <DATA_ROOT> \
    --seeds "3407 1 2" --run_name base
python scripts/summarize_results.py results/runs/base
```

**최종 모델 (라)**: 평가 코드는 병합된 모델만 받으므로 LoRA 어댑터를 먼저 병합합니다. 병합은 **학습 환경**(4.1절)에서 CPU로 실행합니다.

```bash
conda activate mmdl-train
python training/merge_lora.py --base <MODEL_DIR> --adapter adapters/dpo_e_trunc --out <MERGED_DIR>
sha256sum <MERGED_DIR>/*.safetensors
# 1d9e148aa1a102407bf3dd89b7f5a8d2bfbe792922bee9db243c4b54d03d1b2b  model-00001-of-00002.safetensors
# 0c615cbfe078470dfdeb299976580391f8482fed83ac521ec90b3de331b7f0f5  model-00002-of-00002.safetensors

conda activate vllm011
PYTHON=$(which python) bash scripts/run_mmmu_eval.sh \
    --model_path <MERGED_DIR> --data_root <DATA_ROOT> \
    --seeds "3407 1 2" --run_name dpo_e_trunc
python scripts/summarize_results.py results/runs/dpo_e_trunc
```

- 위 해시가 나오면 65.15%를 측정한 모델과 가중치가 같습니다. **병합 방식에 따라 점수가 달라질 수 있으므로 이 스크립트를 쓰세요.** 같은 어댑터를 다른 방식으로 병합한 모델은 가중치의 bf16 반올림만 달랐는데도 seed 3407에서 593개가 아닌 564개를 맞혔습니다.
- **seed가 같아도 응답이 똑같이 나오지 않을 수 있습니다.** 패키지 버전, 가중치, seed를 같게 하고 앞의 20문항만 다시 평가했을 때, 기존 900문항 실행과 글자까지 같은 응답은 없었습니다 (정답은 둘 다 15개, 최종 답이 같은 문항은 13개). 한 번에 처리하는 문항 수가 달라 완전히 같은 조건은 아니며, 정확한 원인은 확인하지 않았습니다.
- 결과는 `results/runs/<이름>/seed_<seed>/`에 저장됩니다. 진행 상황은 `bash scripts/watch_progress.sh <이름>`으로 봅니다.
- 설치만 빠르게 확인하려면 `--seeds 3407 --limit 20`을 붙입니다. 이때 나온 점수는 본 결과와 비교할 수 없고, 900문항이 아니라서 `summarize_results.py`로는 요약되지 않습니다.

**MMMU test, MMMU-Pro**

```bash
huggingface-cli download MMMU/MMMU_Pro --repo-type dataset --revision 0d7426df4ccb3d8704a992fe6850abee7c262127 --local-dir <PRO_ROOT>
export PYTHON=$(which python)
bash eval_extra/run_extra.sh --bench test  --data_root <DATA_ROOT> --model_path <MERGED_DIR> --run_name test_e
bash eval_extra/run_extra.sh --bench pro10 --data_root <PRO_ROOT>  --model_path <MERGED_DIR> --run_name pro10_e
bash eval_extra/run_extra.sh --bench pro4  --data_root <PRO_ROOT>  --model_path <MERGED_DIR> --run_name pro4_e
# 원본도 같은 방식으로 실행한 뒤 (예: test_base, pro10_base) 비교
python eval_extra/mmmu_test/test_pair.py results/runs/test_base/seed_3407 results/runs/test_e/seed_3407
python eval_extra/mmmu_pro/pro_summary.py results/runs/pro10_base/seed_3407 results/runs/pro10_e/seed_3407
```

- MMMU test는 (라) 약 18시간, 원본 약 31시간이 걸렸습니다. 도중에 멈추면 처음부터 다시 실행해야 합니다.
- MMMU-Pro는 기본으로 MMMU val과 겹치지 않는 1,153문항(`MMMU_PRO_SUBSET=test_only`)을 평가합니다.

## 4. 학습

### 4.1 환경과 경로

```bash
conda create -n mmdl-train python=3.11 -y
conda activate mmdl-train
pip install -r training/requirements-train.txt    # torch 2.8.0 (CUDA 12.8), transformers 4.57.1, trl 1.14.2, peft 0.21.0

export MMDL_BASE_MODEL=<MODEL_DIR>                # 3.1절에서 받은 원본 모델
export MMDL_DATA=<큰 디스크>/data                 # 기본값 workdir/data
export MMDL_OUT=<큰 디스크>/out                   # 체크포인트 위치, 기본값 workdir/out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### 4.2 ③ 최종 모델 학습

학습 쌍 305개는 repo에 있습니다([`training/data/dpo_pairs_trunc.jsonl`](training/data/dpo_pairs_trunc.jsonl)). 이 쌍에 쓰인 이미지 137장은 일부 출처의 재배포 조건이 분명하지 않아 넣지 않았습니다. 아래처럼 원본 묶음에서 필요한 이미지만 꺼내면 해시까지 자동으로 확인합니다.

```bash
# 원본 묶음 다운로드: MAmmoTH-VL shard_1 (32.7GB), ECD 이미지 (1.3GB)
huggingface-cli download MAmmoTH-VL/MAmmoTH-VL-Instruct-12M single_image_data/shard_1.tar.gz --repo-type dataset \
    --revision bac8f77cb8a8f9c4d0de407c6e3a589bd722562a --local-dir <MAMMOTH_DIR>
huggingface-cli download ChartFoundation/ECD-10k-Images images.tar --repo-type dataset \
    --revision 284489f140e56f253ac8c1bd76ce45ba8566c645 --local-dir <ECD_DIR>

python training/data_prep/prepare_dpo_images.py \
    --mammoth_tar <MAMMOTH_DIR>/single_image_data/shard_1.tar.gz --ecd_tar <ECD_DIR>/images.tar
# → 이미지 137/137장 확인 (SHA256)

python training/dpo_train.py --config training/configs/dpo_e_trunc.yaml
python training/merge_lora.py --base $MMDL_BASE_MODEL \
    --adapter $MMDL_OUT/checkpoints/dpo_e_trunc/adapter --out <MERGED_DIR>
```

학습한 모델은 3.3절과 같은 방법으로 평가합니다.

| 항목 | 값 |
|---|---|
| 데이터 | 305쌍 (169문항: MAmmoTH-VL 161, ECD 8). chosen = 정답 응답, rejected = 4,096토큰에서 잘린 응답. 모두 원본 모델이 생성 |
| LoRA | r 16, α 32, dropout 0.05. 언어 모델의 q/k/v/o_proj만 학습 (비전 인코더 제외) |
| DPO | β 0.1, lr 5e-5 (cosine, warmup 10%), 배치 1 × 누적 8, 2 epoch = 78 step |
| 이미지 | min / max_pixels 4,096 / 16,777,216 (평가와 같음) |
| 자원 | RTX 4090 약 50분, peak VRAM 약 20GB |

실행을 빨리 확인하려면 `--max_steps 2 --output_dir <임시 폴더>`를 붙입니다. 학습을 중단했다가 같은 `output_dir`로 다시 실행하면 저장된 체크포인트부터 이어지므로, 처음부터 학습하려면 새 폴더를 쓰세요.

### 4.3 재현성의 한계

- **다시 학습해도 같은 어댑터가 나오지 않습니다.** TRL이 seed를 설정하기 전에 LoRA를 초기화하기 때문에, 설정의 `seed`는 데이터 순서와 dropout에만 적용됩니다. 같은 설정으로 세 번 학습한 결과는 65.15 / 63.67 / 63.93%였습니다. 보고한 모델을 쓰려면 제공한 어댑터로 ②를 실행하세요.
- **원본 모델의 응답을 다시 생성해도 똑같다는 보장이 없습니다.** 실제 생성 때도 메모리 부족으로 중단되어 설정을 바꾼 뒤 이어서 실행했습니다. 그래서 당시 응답 10,648개를 [`training/data/base_responses.jsonl.gz`](training/data/base_responses.jsonl.gz)로 제공합니다.
- 실제 학습 때는 코드 오류로 `logging_steps` 설정이 적용되지 않아 로그가 1스텝이 아니라 10스텝마다 남았습니다. 지금 코드는 이를 고쳤으며, 로그 간격만 달라지고 학습 계산은 같습니다.

### 4.4 학습 데이터 만들기 (선택)

4.2절의 학습 쌍을 원본 데이터부터 만드는 과정입니다. MAmmoTH-VL의 `mammoth_si_10M.json`(21.8GB)과 ECD의 `ECD_QAs_All.json`도 4.2절과 같은 revision으로 받습니다. 4번과 5번만 평가 환경(`vllm011`)에서, 나머지는 학습 환경에서 실행합니다.

```bash
P=training/data_prep; D=training/dpo; M=$MMDL_DATA/mammoth_shard1; E=$MMDL_DATA/ecd; G=$MMDL_DATA/dpo_pool/base_gen
mkdir -p $M $E $G
SHARD=<MAMMOTH_DIR>/single_image_data/shard_1.tar.gz

# 1. MAmmoTH-VL: 이미지가 있는 문항만 골라 평가 프롬프트 형식으로 변환
python $P/list_tar_images.py $SHARD $M/shard1_images.txt
python $P/filter_mammoth.py <MAMMOTH_DIR>/mammoth_si_10M.json $M/shard1_images.txt $M/filtered.jsonl
python $P/convert_v12.py $M/filtered.jsonl $M/converted.jsonl
python $P/build_subset.py $M/converted.jsonl $SHARD $M/ok --status ok

# 2. ECD: 같은 형식으로 변환하고 status=ok 문항만 사용
tar xf <ECD_DIR>/images.tar -C $E
python $P/convert_ecd.py <ECD_DIR>/ECD_QAs_All.json $E/images $E/converted_ecd.jsonl
grep '"status": "ok"' $E/converted_ecd.jsonl > $E/train_ok.jsonl

# 3. SFT 데이터(12,278건)를 만들고, 여기에 쓰지 않은 문항으로 DPO 문항 풀 구성 (3,500 → 정답 형식 필터 → 2,662)
python $P/build_sft1.py
python $D/build_pool.py
python $D/ecd_gold_filter.py $MMDL_DATA/dpo_pool/pool.jsonl $MMDL_DATA/dpo_pool/pool_goldfilt.jsonl

# 4. 원본 모델로 문항당 응답 4개 생성 (최대 4,096토큰, GPU 필요).
#    실제 사용한 응답을 쓰려면 생성 대신: gunzip -c training/data/base_responses.jsonl.gz > $G/responses.jsonl
python $D/gen_responses.py --model $MMDL_BASE_MODEL --pool $MMDL_DATA/dpo_pool/pool_goldfilt.jsonl \
    --out $G/responses.jsonl --max_tokens 4096 --batch 128 --max_num_seqs 96

# 5. v1.2 기준으로 채점해 정답과 오답이 모두 있는 문항에서 쌍 구성 (455쌍)
python $D/score_pairs.py --pool $MMDL_DATA/dpo_pool/pool_goldfilt.jsonl --responses $G/responses.jsonl --out_dir $G/full

# 6. 문항당 최대 2쌍으로 늘린 뒤(910쌍), rejected가 잘린 쌍만 선택 (305쌍)
python $D/build_pairs2.py --full_dir $G/full --responses $G/responses.jsonl \
    --pool $MMDL_DATA/dpo_pool/pool_goldfilt.jsonl --out $G/full/pairs2.jsonl
python $D/build_pairs_trunc.py --pairs2 $G/full/pairs2.jsonl --out $G/full/pairs_trunc.jsonl
```

- 만들어진 파일에는 이미지 절대경로(`$MMDL_DATA/...`)가 들어가므로 파일 해시는 경로에 따라 달라집니다. repo의 `dpo_pairs_trunc.jsonl`은 이 경로만 상대경로로 바꾼 파일입니다.
- **누수 점검:** 최종 학습 문항 169개를 MMMU val 900문항과 대조했습니다(이미지 해시, 질문 문자열). 후보로 나온 이미지 2쌍은 모두 검은색 단색 이미지 때문에 잘못 잡힌 것이었고, **확인된 누수는 없습니다.** 이 169문항을 대상으로 한 의미 유사도·OCR 검사와 MMMU test·MMMU-Pro 대조는 하지 않았습니다.

### 4.5 다른 실험

설정은 [`training/configs/`](training/configs)에, seed별 점수는 [`results/final/experiments.csv`](results/final/experiments.csv)에 있습니다.

| 실험 | 실행 방법 |
|---|---|
| SFT (MAmmoTH-VL + ECD) | `python training/sft_train.py --config training/configs/sft1_main.yaml` |
| SFT 어댑터를 0.1배로 병합 | `python training/merge_scaled.py --base <MODEL_DIR> --adapter <SFT 어댑터> --scale 0.1 --out <DIR>` |
| 자기 증류 SFT | `python training/dpo/build_selfdistill.py --pool <pool_goldfilt.jsonl> --responses <responses.jsonl> --scored <scored.jsonl> --out_dir $MMDL_DATA/selfdistill0` 실행 후 `sft_train.py --config training/configs/selfdistill0.yaml` |
| VisualWebInstruct SFT | `leak_check_mmmu.py` → `convert_vwi.py --image_root $MMDL_DATA/vwi_pilot/images` → `extract_vwi_images.py` 순서로 데이터를 만들고, 결과인 `pilot_2000.jsonl`을 `$MMDL_DATA/vwi_pilot/pilot_train.jsonl`로 저장한 뒤 `vwi_pilot.yaml`로 학습 (데이터: `TIGER-Lab/VisualWebInstruct` revision `f6997e4e`) |
| 다른 DPO·RPO 설정, (라) 재학습 | `python training/dpo_train.py --config training/configs/<설정>.yaml` |

- **GRPO:** RTX PRO 6000 96GB에서 [EasyR1](https://github.com/hiyouga/EasyR1) 커밋 `a73346d0`에 패치를 적용해 학습했습니다. (라) 병합 모델에서 시작해 ECD 500문항, 문항당 응답 5개, 정답 1 / 오답 0 보상, lr 1e-6, 업데이트 15번을 사용했습니다.
  - 코드: [`b/b_stage1_paper_style`](https://github.com/carrrrrrrrrrot/MMDL/tree/93f4118a2d308eb4a2c904f0acecfed6cdd3a365/b/b_stage1_paper_style) (EasyR1 패치), [`b/b_stage2_ecd500`](https://github.com/carrrrrrrrrrot/MMDL/tree/93f4118a2d308eb4a2c904f0acecfed6cdd3a365/b/b_stage2_ecd500) (학습)
  - 학습 기록: [`a_exact_e_grpo_20261123`](https://github.com/carrrrrrrrrrot/MMDL/tree/93f4118a2d308eb4a2c904f0acecfed6cdd3a365/b/b_handoff_resume/a_exact_e_grpo_20261123)
  - 어댑터: [`dpo_e_a_exact_grpo_ecd500_20261123`](https://github.com/carrrrrrrrrrot/MMDL/tree/e6b51040850d6a8420007a13483f0b180556410b/b/b_adapter_for_a/dpo_e_a_exact_grpo_ecd500_20261123). 원본이 아니라 **(라) 병합 모델**을 `--base`로 지정해 병합합니다.
  - 이 코드에는 학습 서버의 절대경로(`/data/chaewon/...`)가 남아 있어, 다른 환경에서 실행하려면 경로를 바꿔야 합니다. 새 환경에서 다시 실행해 보지는 않았습니다.

## 5. 구성

| 경로 | 내용 |
|---|---|
| `adapters/dpo_e_trunc/` | 최종 모델 (라)의 LoRA 어댑터 (가중치 SHA256 `7650bfbb…`) |
| `training/` | 데이터 준비(`data_prep/`), 응답 생성과 DPO 쌍 구성(`dpo/`), 학습(`sft_train.py`, `dpo_train.py`), 병합(`merge_lora.py`, `merge_scaled.py`), 설정(`configs/`), 학습 쌍과 원본 모델의 응답(`data/`) |
| `eval_tasks/mmmu_mmdl/` | val 평가 기준 v1.2: task yaml(프롬프트, 생성 설정)과 `mmdl_utils.py`(메시지 구성, 채점 전처리) |
| `eval_extra/` | MMMU test·MMMU-Pro 평가 (v1.2와 같은 프롬프트·생성 설정·채점) |
| `scripts/` | 평가 실행(`run_mmmu_eval.sh`), 재채점·결과표(`summarize_results.py`), 진행 확인, HF·vLLM 입력 비교(`parity/`), 진단(`diagnosis/`), LLM judge 보조 분석(`judge/`) |
| `results/final/` | 최종 실험 결과 |
| `results/runs/`, 그 외 `results/` | 원본 모델 결과(`runs/M4_final`)와 중간발표 때의 보조·진단 실험 |
| `code/lmms-eval/` | lmms-eval 0.7.3 원본 |
| `docs/eval_pipeline.md` | 평가 파이프라인 명세 |
| `reports/mmmu_baseline.md` | 중간발표 보고서 (원본 모델 평가) |

## 6. 모델과 데이터 출처

| 이름 | 용도 | 라이선스 (Hugging Face 표기) |
|---|---|---|
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 원본 모델 | Apache-2.0 |
| [MAmmoTH-VL-Instruct-12M](https://huggingface.co/datasets/MAmmoTH-VL/MAmmoTH-VL-Instruct-12M) (Geo170K, CLEVR 등 포함) | SFT, DPO | Apache-2.0 (포함된 개별 데이터의 조건은 따로 확인 필요) |
| [ECD-10k-Images](https://huggingface.co/datasets/ChartFoundation/ECD-10k-Images) | SFT, DPO, GRPO | MIT |
| [VisualWebInstruct](https://huggingface.co/datasets/TIGER-Lab/VisualWebInstruct) | SFT | Apache-2.0 |
| [MMMU](https://huggingface.co/datasets/MMMU/MMMU), [MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) | 평가 | 각 데이터셋 페이지 참고 |
