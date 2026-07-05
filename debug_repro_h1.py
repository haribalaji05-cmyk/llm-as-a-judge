import os
from datetime import datetime

os.environ["LLM_JUDGE"] = "0"
os.environ["DEBUG_RUN_ID"] = "post-fix-h1"

from llm_judge.pipeline import _build_llm_judge_prompt

analysis = {
    "stance": {"match": True},
    "temporal_score": 0.0,
    "temporal": {"detail": "0/1 expected period(s) matched"},
    "gold_temporal": [],
    "cand_temporal": [{"raw": "December 2019", "normalized": datetime(2019, 12, 1), "normalized_key": "2019"}],
    "question_temporal": [{"raw": "FY2018", "normalized": None, "normalized_key": "FY2018"}],
    "syntactic_score": 0.0,
    "syntactic": {},
    "numeric_mape": 1.0,
    "numeric_worst": 1.0,
    "numeric_precision": 1.0,
    "numeric_detail": {},
    "bert_f1": 0.5,
    "bert_detail": {},
    "structured_assertions": {},
    "rule_checks": {},
    "overall": 0.57,
}

prompt = _build_llm_judge_prompt("Q?", "$1", "December 2019 $1", analysis, "Poor", "temporal mismatch")
print("prompt build OK, len=", len(prompt))
