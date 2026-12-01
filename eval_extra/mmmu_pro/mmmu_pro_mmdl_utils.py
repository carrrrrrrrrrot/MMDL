"""MMMU-Pro standard(10 options) 보류 평가용 얇은 래퍼.

프롬프트·이미지 처리·응답 전처리·공식 파서는 v1.2 의 mmdl_utils.py (eval_tasks/mmmu_mmdl, 수정 없이 사본) 를 그대로 쓴다.
MMMU-Pro 에는 question_type 열이 없으므로 모든 문항에 "multiple-choice" 를 넣는다 (전부 객관식, 보기 2~12개 → A~L).

부분집합 (환경 변수 MMMU_PRO_SUBSET, run_extra.sh 가 run_meta.txt 에 기록):
  all (기본)  1,730문항
  test_only   id 가 test_ 로 시작하는 1,153문항 (validation_* 577문항 = MMMU validation 900 과 같은 문항 제외)
  half        고정 시드(20261123) 무작위 절반 865문항 (id 정렬 후 random.Random(20261123).sample)
"""
import os
import random


def mmmu_pro_process_docs(dataset):
    dataset = dataset.map(lambda doc: {"question_type": "multiple-choice"})
    sub = os.environ.get("MMMU_PRO_SUBSET", "all")
    if sub == "test_only":
        return dataset.filter(lambda doc: doc["id"].startswith("test_"))
    if sub == "half":
        ids = sorted(dataset["id"])
        keep = set(random.Random(20261123).sample(ids, len(ids) // 2))
        return dataset.filter(lambda doc: doc["id"] in keep)
    assert sub == "all", sub
    return dataset
