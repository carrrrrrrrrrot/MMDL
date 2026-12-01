"""학습·데이터 코드의 경로 설정. 모든 경로는 환경 변수로 정한다 (기본값: repo 루트의 workdir/).

  MMDL_DATA        원본 데이터와 만든 학습 데이터 (기본 <repo>/workdir/data)
  MMDL_OUT         체크포인트·병합 모델          (기본 <repo>/workdir/out)
  MMDL_BASE_MODEL  Qwen3-VL-4B-Instruct 폴더 (revision ebb281ec…). 학습 전에 반드시 지정
"""
import os
import re

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MMDL_REPO", REPO)
DATA = os.environ.setdefault("MMDL_DATA", os.path.join(REPO, "workdir", "data"))
OUT = os.environ.setdefault("MMDL_OUT", os.path.join(REPO, "workdir", "out"))


def load_config(path, overrides=()):
    """yaml 을 읽고 "--key value" 로 덮어쓴 뒤, 문자열 안의 ${환경변수} 를 푼다."""
    cfg = yaml.safe_load(open(path))
    it = iter(overrides)
    for k in it:
        if not k.startswith("--"):
            raise SystemExit(f"알 수 없는 인자: {k}")
        cfg[k[2:]] = yaml.safe_load(next(it))
    for k, v in cfg.items():
        if isinstance(v, str) and "${" in v:
            v = os.path.expandvars(v)
            left = re.findall(r"\$\{(\w+)\}", v)
            if left:
                raise SystemExit(f"환경 변수를 지정하세요: {', '.join(left)} (설정 {k})")
            cfg[k] = v
    return cfg


def data_path(p):
    """상대 경로는 MMDL_DATA 기준, 절대 경로는 그대로."""
    return p if os.path.isabs(p) else os.path.join(DATA, p)
