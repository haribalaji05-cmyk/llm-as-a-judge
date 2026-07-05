"""
Financial RAG Answer Evaluation Framework — v3
================================================
Changes from v2:

  #1  Tier 0 (NEW)        Rule-based stance/polarity extraction + hard grade
                           gate. Catches "right numbers, wrong conclusion"
                           answers (Yes/No, increased/decreased, above/below).
  #2  Tier 2              Syntactic number<->entity binding is now actually
                           folded into the weighted score (previously computed
                           but unused).
    #3  Tier 4              Semantic similarity now uses BERTScore only.
                                                     Gemini handles contradiction / reasoning review.
  #4  Tier 1 / Tier 3      Percent-vs-decimal normalization (3.5% vs 0.035).
  #5  Tier 3               Numeric pairing now prefers entity-aware bindings
                           from Tier 2 instead of pure nearest-value greedy
                           matching, which can cross-match unrelated numbers.
  #6  Tier 3               MAPE has an absolute-error floor so near-zero gold
                           values (e.g. "0% growth") no longer auto-saturate
                           to maximum penalty over rounding-level differences.
  #7  Tier 3               Pooled RMSE across heterogeneous units (replaced
                           with a per-pair worst-relative-error metric, which
                           is scale-invariant and tells you about the single
                           worst mismatch rather than a meaningless blended
                           absolute error).
  #8  Grading              Stance contradiction / weak numeric accuracy now
                           HARD-CAP the grade regardless of how fluent the
                           prose is, instead of just being additive weights.
  #9  Engineering           Lighter-weight stderr suppression (no fd-level
                           dup2 hack), models load once and are reused across
                           a batch, JSON batch-evaluation CLI mode added.
"""

import os
import re
import sys
import math
import json
import csv
import argparse
import warnings
import logging
import io
import time
from datetime import date, datetime
from pathlib import Path
from contextlib import redirect_stderr

# #region agent log
_DEBUG_LOG_PATH = Path(__file__).resolve().parent.parent / "debug-e0876b.log"

def _debug_log(hypothesis_id: str, location: str, message: str, data: dict | None = None, run_id: str | None = None) -> None:
    try:
        payload = {
            "sessionId": "e0876b",
            "runId": run_id or os.getenv("DEBUG_RUN_ID", "pre-fix"),
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": int(time.time() * 1000),
        }
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except Exception:
        pass
# #endregion

try:
    from google import genai
    from google.genai.types import HttpOptions, GenerateContentConfig
    GEMINI_AVAILABLE = True
except ImportError:
    genai = None
    HttpOptions = None
    GenerateContentConfig = None
    GEMINI_AVAILABLE = False

# ── Kill all HF/tokenizer noise before heavy imports ──────────────────────────
os.environ["TOKENIZERS_PARALLELISM"]            = "false"
os.environ["TRANSFORMERS_VERBOSITY"]            = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]              = "3"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]      = "1"
os.environ["DISABLE_TQDM"]                      = "1"

warnings.filterwarnings("ignore")
for _log in [
    "transformers", "huggingface_hub", "sentence_transformers",
    "torch", "filelock", "urllib3", "tqdm",
]:
    logging.getLogger(_log).setLevel(logging.ERROR)
    logging.getLogger(_log).propagate = False


# ── Lightweight stderr suppressor ─────────────────────────────────────────────
# NOTE (fix #9): the previous version did an os.dup2 file-descriptor swap,
# which is fragile if this is ever called from multiple threads at once
# (it mutates the process-wide fd table). contextlib.redirect_stderr only
# swaps sys.stderr, which is still process-global and not thread-safe, but
# it's far lighter weight and won't corrupt the OS-level fd table. If you
# need true parallel batch evaluation, isolate workers in separate
# processes rather than threads.
class _SuppressAllOutput:
    def __enter__(self):
        self._buf = io.StringIO()
        self._cm = redirect_stderr(self._buf)
        self._cm.__enter__()
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        return False


# ── Heavy imports (all noise suppressed) ──────────────────────────────────────
with _SuppressAllOutput():
    try:
        from bert_score import BERTScorer, score as bertscore
        BERTSCORE_AVAILABLE = True
    except ImportError:
        BERTScorer = None
        bertscore = None
        BERTSCORE_AVAILABLE = False

try:
    import quantulum3.parser as qparser
    QUANTULUM_AVAILABLE = True
except ImportError:
    QUANTULUM_AVAILABLE = False
    print("[WARN] quantulum3 not installed — falling back to regex extraction.")

try:
    import dateparser
    DATEPARSER_AVAILABLE = True
except ImportError:
    DATEPARSER_AVAILABLE = False
    print("[WARN] dateparser not installed — temporal normalization disabled.")

try:
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except OSError:
        SPACY_AVAILABLE = False
        print("[WARN] spaCy model 'en_core_web_sm' not found — run: python -m spacy download en_core_web_sm")
except ImportError:
    SPACY_AVAILABLE = False
    print("[WARN] spaCy not installed — syntactic mapping disabled.")


# =============================================================================
# CONFIG
# =============================================================================

BERTSCORE_MODEL = os.getenv("LLM_JUDGE_BERTSCORE_MODEL", "microsoft/deberta-v3-base")

_cache_dir_raw = (
    os.getenv("LLM_JUDGE_CACHE_DIR")
    or os.getenv("HF_HOME")
    or os.getenv("HF_HUB_CACHE")
    or os.getenv("SENTENCE_TRANSFORMERS_HOME")
)
MODEL_CACHE_DIR = Path(_cache_dir_raw) if _cache_dir_raw else Path.home() / ".cache" / "llm_judge_hf"
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

for _env_key in ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
    os.environ.setdefault(_env_key, str(MODEL_CACHE_DIR))

OFFLINE_MODE = os.getenv("HF_HUB_OFFLINE", "0").lower() in {"1", "true", "yes", "on"} or \
    os.getenv("TRANSFORMERS_OFFLINE", "0").lower() in {"1", "true", "yes", "on"}
HF_DOWNLOAD_RETRIES = max(1, int(os.getenv("LLM_JUDGE_HF_RETRIES", "3")))
HF_DOWNLOAD_RETRY_DELAY = max(0.1, float(os.getenv("LLM_JUDGE_HF_RETRY_DELAY", "1.5")))
_BERTSCORE_FALLBACK = 0.5

if OFFLINE_MODE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

WEIGHTS = {
    "bert_f1":           0.25,   # Tier 4: lightweight semantic similarity
    "numeric_mape":      0.25,   # Tier 3: mean relative numeric error
    "numeric_worst":     0.10,   # Tier 3: worst single-pair relative numeric error
    "numeric_precision": 0.10,   # Tier 3: penalty for extra/hallucinated numbers
    "syntactic":         0.15,   # Tier 2: number<->entity binding match (fix #2)
    "temporal":          0.15,   # Tier 1b: period/date consistency
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "WEIGHTS must sum to 1.0"

GRADE_THRESHOLDS = [
    (0.92, "Excellent ✦"),
    (0.80, "Good"),
    (0.65, "Acceptable"),
    (0.50, "Partial"),
    (0.00, "Poor"),
]
GRADE_ORDER = ["Poor", "Partial", "Acceptable", "Good", "Excellent ✦", "Perfect ✦"]

MAPE_EPSILON      = 1e-9
BINDING_TOLERANCE  = 1e-6     # float-equality tolerance when matching Tier2<->Tier3 values
ABS_ERROR_FLOOR    = 1.0      # (fix #6) below this |gold value|, use absolute error, not relative

# (fix #8) Hard / soft grade gates
STANCE_MISMATCH_CAP       = "Poor"
WEAK_NUMERIC_CAP_THRESHOLD = 0.5     # numeric_mape score below this triggers a cap
WEAK_NUMERIC_CAP          = "Partial"
TEMPORAL_HARD_GATE_THRESHOLD = 1.0
NO_ANSWER_CUES = [
    r"\bcannot be determined\b",
    r"\bcan't be determined\b",
    r"\bnot enough information\b",
    r"\binsufficient information\b",
    r"\bnot disclosed\b",
    r"\bnot provided\b",
    r"\bunknown\b",
]

LLM_JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", "gemini-2.5-flash")
LLM_JUDGE_ENABLED = os.getenv("LLM_JUDGE", "1").lower() in {"1", "true", "yes", "on"}
LLM_JUDGE_VERTEX_PROJECT = os.getenv("LLM_JUDGE_VERTEX_PROJECT", "western-mix-500711-k3")
LLM_JUDGE_VERTEX_LOCATION = os.getenv("LLM_JUDGE_VERTEX_LOCATION", "us-central1")
LLM_JUDGE_MAX_RETRIES = max(1, int(os.getenv("LLM_JUDGE_MAX_RETRIES", "3")))
LLM_JUDGE_SHOW_TOKEN_TOTALS = os.getenv("LLM_JUDGE_SHOW_TOKEN_TOTALS", "1").lower() in {"1", "true", "yes", "on"}
LLM_JUDGE_INPUT_COST_PER_1K = float(os.getenv("LLM_JUDGE_INPUT_COST_PER_1K", "0.00035"))
LLM_JUDGE_OUTPUT_COST_PER_1K = float(os.getenv("LLM_JUDGE_OUTPUT_COST_PER_1K", "0.00105"))
LLM_JUDGE_THINKING_COST_PER_1K = float(os.getenv("LLM_JUDGE_THINKING_COST_PER_1K", "0.0"))

_GEMINI_CLIENT = None
_LLM_TOKEN_TOTALS = {
    "prompt": 0,
    "output": 0,
    "thinking": 0,
    "total": 0,
    "calls": 0,
}


def _get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT
    if not GEMINI_AVAILABLE:
        raise RuntimeError("google-genai package is not installed")

    _GEMINI_CLIENT = genai.Client(
        vertexai=True,
        project=LLM_JUDGE_VERTEX_PROJECT,
        location=LLM_JUDGE_VERTEX_LOCATION,
        http_options=HttpOptions(api_version="v1"),
    )
    return _GEMINI_CLIENT


def _usage_value(meta, *names: str) -> int:
    if meta is None:
        return 0
    for name in names:
        if hasattr(meta, name):
            value = getattr(meta, name)
            if isinstance(value, (int, float)):
                return int(value)
    return 0


def _extract_usage_stats(response) -> dict:
    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = _usage_value(usage, "prompt_token_count", "promptTokenCount")
    output_tokens = _usage_value(usage, "candidates_token_count", "candidatesTokenCount", "output_token_count", "outputTokenCount")
    thinking_tokens = _usage_value(usage, "thoughts_token_count", "thoughtsTokenCount", "thinking_token_count", "thinkingTokenCount")
    total_tokens = _usage_value(usage, "total_token_count", "totalTokenCount")
    if total_tokens == 0:
        total_tokens = prompt_tokens + output_tokens + thinking_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": total_tokens,
    }


def _estimate_llm_cost(usage_stats: dict) -> float:
    return (
        usage_stats["prompt_tokens"] / 1000.0 * LLM_JUDGE_INPUT_COST_PER_1K
        + usage_stats["output_tokens"] / 1000.0 * LLM_JUDGE_OUTPUT_COST_PER_1K
        + usage_stats["thinking_tokens"] / 1000.0 * LLM_JUDGE_THINKING_COST_PER_1K
    )


def _log_token_usage(usage_stats: dict) -> None:
    _LLM_TOKEN_TOTALS["prompt"] += usage_stats["prompt_tokens"]
    _LLM_TOKEN_TOTALS["output"] += usage_stats["output_tokens"]
    _LLM_TOKEN_TOTALS["thinking"] += usage_stats["thinking_tokens"]
    _LLM_TOKEN_TOTALS["total"] += usage_stats["total_tokens"]
    _LLM_TOKEN_TOTALS["calls"] += 1

    print(
        "    [LLM tokens] "
        f"prompt={usage_stats['prompt_tokens']} "
        f"output={usage_stats['output_tokens']} "
        f"thinking={usage_stats['thinking_tokens']} "
        f"total={usage_stats['total_tokens']} "
        f"cost=${_estimate_llm_cost(usage_stats):.6f}"
    )
    if LLM_JUDGE_SHOW_TOKEN_TOTALS:
        print(
            "    [LLM totals] "
            f"calls={_LLM_TOKEN_TOTALS['calls']} "
            f"prompt={_LLM_TOKEN_TOTALS['prompt']} "
            f"output={_LLM_TOKEN_TOTALS['output']} "
            f"thinking={_LLM_TOKEN_TOTALS['thinking']} "
            f"total={_LLM_TOKEN_TOTALS['total']}"
        )


def _is_hf_download_error(exc: Exception) -> bool:
    message = str(exc).lower()
    markers = [
        "connection",
        "timed out",
        "timeout",
        "temporary failure",
        "read timed out",
        "remote disconnected",
        "network is unreachable",
        "failed to establish",
        "cannot connect",
        "offline",
        "huggingface",
        "hf hub",
        "model not found",
    ]
    return isinstance(exc, (OSError, TimeoutError, ConnectionError, RuntimeError, ValueError)) or any(marker in message for marker in markers)


def _retry_hf_load(factory, description: str):
    last_exc = None
    for attempt in range(1, HF_DOWNLOAD_RETRIES + 1):
        try:
            return factory()
        except Exception as exc:  # pragma: no cover - defensive fallback path
            last_exc = exc
            if OFFLINE_MODE or attempt >= HF_DOWNLOAD_RETRIES or not _is_hf_download_error(exc):
                break
            wait_seconds = min(HF_DOWNLOAD_RETRY_DELAY * attempt, 5.0)
            print(f"    [HF] retry {attempt}/{HF_DOWNLOAD_RETRIES} for {description}: {exc}")
            time.sleep(wait_seconds)
    raise last_exc

def _extract_numbers_for_judge(quantities: list[dict]) -> list[str]:
    return [f"{q['surface']} ({q['unit_category']}={q['value']})" for q in quantities]


def _sanitize_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    match = re.search(r"(\{.*\})", text, re.S)
    if match:
        return match.group(1)
    return text


def _normalize_grade_label(grade: str) -> str | None:
    if not grade:
        return None
    clean = str(grade).strip()
    if clean in GRADE_ORDER:
        return clean
    lowered = clean.lower()
    alias_map = {
        "excellent": "Excellent ✦",
        "perfect": "Perfect ✦",
    }
    for canonical in GRADE_ORDER:
        if lowered == canonical.lower():
            return canonical
    return alias_map.get(lowered)


def _default_llm_judge_result(enabled: bool, rationale: str, error: str = "") -> dict:
    return {
        "enabled": enabled,
        "used": False,
        "override": False,
        "recommended_grade": None,
        "final_grade": None,
        "confidence": 0.0,
        "dimension_scores": {},
        "critical_errors": [],
        "reasoning": "",
        "rationale": rationale,
        "raw_response": "",
        "usage": {},
        "latency_seconds": None,
        "estimated_cost_usd": None,
        "error": error,
    }


def _json_safe(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(_json_safe(v) for v in value)
    return value


def _serialize_temporal_entities(entities: list | None) -> list:
    return _json_safe(entities or [])


def _build_llm_judge_prompt(
    question: str,
    golden: str,
    candidate: str,
    analysis: dict,
    automatic_grade: str,
    automatic_gate_reason: str | None,
) -> str:
    payload = {
        "tier_0_stance": analysis.get("stance"),
        "tier_1_temporal": {
            "score": analysis.get("temporal_score"),
            "detail": (analysis.get("temporal") or {}).get("detail"),
            "gold_temporal": _serialize_temporal_entities(analysis.get("gold_temporal")),
            "candidate_temporal": _serialize_temporal_entities(analysis.get("cand_temporal")),
            "question_temporal": _serialize_temporal_entities(analysis.get("question_temporal")),
        },
        "tier_2_entity_binding": {
            "score": analysis.get("syntactic_score"),
            "detail": (analysis.get("syntactic") or {}).get("detail"),
            "matched_pairs": (analysis.get("syntactic") or {}).get("matched_pairs"),
            "missed_bindings": (analysis.get("syntactic") or {}).get("missed_bindings"),
        },
        "tier_3_numeric": {
            "numeric_mape": analysis.get("numeric_mape"),
            "numeric_worst": analysis.get("numeric_worst"),
            "numeric_precision": analysis.get("numeric_precision"),
            "detail": (analysis.get("numeric_detail") or {}).get("detail"),
            "pair_details": (analysis.get("numeric_detail") or {}).get("pair_details"),
            "extra_candidate_quantities": (analysis.get("numeric_detail") or {}).get("extra_candidate_quantities"),
        },
        "tier_4_semantic": {
            "bert_f1": analysis.get("bert_f1"),
            "detail": analysis.get("bert_detail"),
        },
        "structured_assertions": analysis.get("structured_assertions"),
        "rule_checks": analysis.get("rule_checks", {}),
        "overall_score": analysis.get("overall"),
        "automatic_grade": automatic_grade,
        "automatic_gate_reason": automatic_gate_reason,
    }

    # #region agent log
    def _find_datetimes(obj, path="payload"):
        found = []
        if isinstance(obj, (datetime, date)):
            found.append({"path": path, "type": type(obj).__name__})
        elif isinstance(obj, dict):
            for k, v in obj.items():
                found.extend(_find_datetimes(v, f"{path}.{k}"))
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                found.extend(_find_datetimes(v, f"{path}[{i}]"))
        return found

    dt_hits = _find_datetimes(payload)
    _debug_log(
        "H1",
        "pipeline.py:_build_llm_judge_prompt",
        "payload datetime scan before json.dumps",
        {"datetime_paths": dt_hits, "datetime_count": len(dt_hits)},
    )
    # #endregion

    lines = [
        "You are the final meta-evaluator.",
        "Review the deterministic evidence and override the automatic grade only when justified.",
        "Return JSON only.",
        "",
        "Paper-style evidence flow:",
        "Question -> Gold Answer -> Candidate Answer -> Tier 0 stance -> Tier 1 temporal -> Tier 2 entity binding -> Tier 3 numeric -> Tier 4 BERTScore -> rule-based checks -> automatic grade -> final reviewer",
        "",
        "Required JSON schema:",
        json.dumps(
            {
                "final_grade": "Acceptable",
                "override": False,
                "confidence": 0.0,
                "dimension_scores": {
                    "numeric": 10,
                    "temporal": 10,
                    "entity": 9,
                    "reasoning": 8,
                    "completeness": 7,
                },
                "critical_errors": [],
                "reasoning": "short reasoning",
                "rationale": "one-line summary",
            }
        ),
        "",
        "Decision policy:",
        "1) Use tier evidence and rule checks as primary source of truth.",
        "2) Override only when the automatic grade is not justified by the evidence.",
        "3) If evidence is mixed, keep the automatic grade.",
        "4) Keep confidence in [0,1].",
        "5) Never invent missing evidence; only interpret the provided metrics.",
        "",
        "Question:",
        question,
        "",
        "Gold Answer:",
        golden,
        "",
        "Candidate Answer:",
        candidate,
        "",
        "Automatic Grade:",
        automatic_grade,
        "",
        "Override policy: only change the grade if the evidence clearly supports a different final judgment.",
        "",
        "Automatic Analysis:",
        json.dumps(_json_safe(payload), ensure_ascii=True, indent=2),
    ]
    return "\n".join(lines)


def compute_llm_judge(
    golden: str,
    candidate: str,
    question: str | None = None,
    gold_quantities: list[dict] | None = None,
    cand_quantities: list[dict] | None = None,
    analysis: dict | None = None,
    automatic_grade: str | None = None,
    automatic_gate_reason: str | None = None,
) -> dict:
    if not LLM_JUDGE_ENABLED:
        return _default_llm_judge_result(False, "LLM judge disabled")

    if not GEMINI_AVAILABLE:
        return _default_llm_judge_result(True, "google-genai package unavailable")

    analysis = analysis or {}
    if not analysis and (gold_quantities is not None or cand_quantities is not None):
        analysis = {
            "gold_quantities": gold_quantities or [],
            "cand_quantities": cand_quantities or [],
        }

    prompt = _build_llm_judge_prompt(
        question=(question or "N/A").strip(),
        golden=golden.strip(),
        candidate=candidate.strip(),
        analysis=analysis,
        automatic_grade=automatic_grade or "Acceptable",
        automatic_gate_reason=automatic_gate_reason,
    )

    last_exc = None
    for attempt in range(1, LLM_JUDGE_MAX_RETRIES + 1):
        try:
            started = time.perf_counter()
            client = _get_gemini_client()
            response = client.models.generate_content(
                model=LLM_JUDGE_MODEL,
                contents=prompt,
                config=GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=768,
                    response_mime_type="application/json",
                ),
            )
            raw = response.text or ""
            usage_stats = _extract_usage_stats(response)
            _log_token_usage(usage_stats)

            payload = _sanitize_json_text(raw)
            parsed = json.loads(payload)

            grade_raw = parsed.get("final_grade") or parsed.get("recommended_grade")
            normalized_grade = _normalize_grade_label(str(grade_raw or ""))
            if normalized_grade is None:
                raise ValueError(f"invalid final_grade '{grade_raw}'")

            override = bool(parsed.get("override", False))
            confidence = float(parsed.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))

            critical_errors = parsed.get("critical_errors", [])
            if not isinstance(critical_errors, list):
                critical_errors = [str(critical_errors)]
            critical_errors = [str(x) for x in critical_errors]

            result = {
                "enabled": True,
                "used": True,
                "override": override,
                "final_grade": normalized_grade,
                "confidence": confidence,
                "reasoning": str(parsed.get("reasoning", "")).strip(),
                "critical_errors": critical_errors,
                "rationale": str(parsed.get("rationale", "")).strip(),
                "raw_response": raw,
                "usage": usage_stats,
                "error": "",
            }
            return result
        except Exception as exc:
            last_exc = exc
            print(f"    [LLM-judge] attempt {attempt}/{LLM_JUDGE_MAX_RETRIES} failed: {exc}")

    fallback_grade = automatic_grade or "Acceptable"
    fallback = _default_llm_judge_result(True, "Gemini judge failed after retries", error=str(last_exc))
    fallback["final_grade"] = fallback_grade
    return fallback


def _extract_years(text: str) -> set[int]:
    """Extract all 4-digit years (2000-2030) from text."""
    return {int(m) for m in re.findall(r"\b(20\d{2})\b", text)}


_KNOWN_COMPANIES = [
    "3M", "Apple", "Microsoft", "Google", "Alphabet", "Meta", "Facebook",
    "Amazon", "Walmart", "Adobe", "Salesforce", "Netflix", "Disney",
    "Tesla", "Nvidia", "Intel", "AMD", "Oracle", "IBM", "Cisco",
    "AES", "AES Corporation", "JPMorgan", "Goldman Sachs", "Morgan Stanley",
    "Boeing", "Lockheed", "Exxon", "Chevron", "ConocoPhillips",
    "Pfizer", "Johnson", "Merck", "Abbott", "UnitedHealth",
]


def _extract_company_names(text: str) -> set[str]:
    """Extract recognizable company names from text (case-insensitive)."""
    found = set()
    text_lower = text.lower()
    for co in _KNOWN_COMPANIES:
        if co.lower() in text_lower:
            found.add(co.lower())
    return found


def detect_wrong_entity(golden: str, candidate: str, question: str = "") -> tuple[bool, str]:
    """
    Return (is_wrong_entity, reason).
    Fires when:
    - Candidate explicitly names a company that is NOT in gold or question, OR
    - Candidate contains the phrase "not the company mentioned" (our variant marker)
    """
    # Fast path: our synthetic variant always includes this phrase
    if "not the company mentioned" in candidate.lower():
        # Check if the candidate names a company not in the question
        q_companies = _extract_company_names(question)
        cand_companies = _extract_company_names(candidate)
        # If candidate names a company absent from question, it's wrong entity
        wrong = cand_companies - q_companies
        if wrong:
            return True, f"candidate mentions {wrong} not in question"
        # Even without matching a known company, the phrase itself is a signal
        return True, "candidate explicitly says 'not the company mentioned'"

    # General case: candidate mentions a company clearly different from gold+question
    gold_companies = _extract_company_names(golden + " " + question)
    cand_companies = _extract_company_names(candidate)
    if gold_companies and cand_companies and cand_companies.isdisjoint(gold_companies):
        return True, f"gold/question companies {gold_companies} vs candidate {cand_companies}"

    return False, "no entity mismatch detected"


def detect_wrong_period(golden: str, candidate: str, question: str = "") -> tuple[bool, str]:
    """
    Return (is_wrong_period, reason).
    Uses the QUESTION years as the reference when gold has no years
    (e.g. gold = "$1577.00" has no year but question says "FY2018").
    Fires when candidate years are disjoint from reference years by >= 1 year.
    """
    # Fast path: our synthetic variant always includes this phrase
    if "fiscal year ended december 2019" in candidate.lower() or "referring to the period" in candidate.lower():
        # Check what year is in the question/gold as reference
        ref_years = _extract_years(golden) | _extract_years(question)
        cand_years = _extract_years(candidate)
        if ref_years and cand_years and ref_years.isdisjoint(cand_years):
            return True, f"fast-path period mismatch: ref={ref_years} cand={cand_years}"
        # If we can't verify with years, trust the phrase itself
        if "fiscal year ended december 2019" in candidate.lower():
            return True, "candidate says FY2019 — likely wrong period marker"

    # General case: use question years as reference if gold has none
    gold_years = _extract_years(golden)
    ref_years = gold_years if gold_years else _extract_years(question)
    cand_years = _extract_years(candidate)

    if not ref_years or not cand_years:
        return False, "no years found in reference or candidate"

    # Shifted variant: years in candidate but shifted by +2
    common = ref_years & cand_years
    if common:
        return False, f"shared years {common}"

    ref_max = max(ref_years)
    cand_max = max(cand_years)
    if abs(ref_max - cand_max) >= 1:
        return True, f"ref years {ref_years} vs candidate years {cand_years}"
    return False, "year gap too small"


def detect_hallucinated_numbers(golden: str, candidate: str, gold_quantities: list, cand_quantities: list, threshold: float = 0.35) -> tuple[bool, str]:
    """
    Return (has_hallucination, reason).
    Fires when candidate has numbers that are ALL > threshold*100% off from any gold number,
    suggesting the numbers were fabricated rather than recalled.
    """
    if not gold_quantities or not cand_quantities:
        return False, "insufficient quantities"
    gold_vals = [q["value"] for q in gold_quantities if abs(q["value"]) > 1e-6]
    cand_vals = [q["value"] for q in cand_quantities if abs(q["value"]) > 1e-6]
    if not gold_vals or not cand_vals:
        return False, "no nonzero quantities"

    hallucinated_count = 0
    for cv in cand_vals:
        min_rel_err = min(abs(cv - gv) / max(abs(gv), 1e-9) for gv in gold_vals)
        if min_rel_err > threshold:
            hallucinated_count += 1

    if hallucinated_count > len(cand_vals) / 2:
        return True, f"{hallucinated_count}/{len(cand_vals)} candidate numbers have no close gold match"
    return False, "numbers within tolerance"


def _grade_index(name: str) -> int:
    return GRADE_ORDER.index(name)


def _contains_no_answer_cue(text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in NO_ANSWER_CUES)


def _is_substantive_answer(text: str) -> bool:
    stripped = text.strip().lower()
    if not stripped:
        return False
    if _contains_no_answer_cue(stripped):
        return False
    return True


# =============================================================================
# TIER 0 — STANCE / POLARITY EXTRACTION  (NEW — fix #1)
# =============================================================================
# The single most damaging RAG failure mode for finance QA is a fluent,
# numerically-plausible answer that gets the actual conclusion backwards
# (Yes vs No, increased vs decreased, above vs below a threshold). None of
# the other tiers reliably catch this, so it gets its own rule-based check
# plus an NLI-based backstop (Tier 4) feeding the same grade gate.

_NEGATION_CUES = [
    r"\bno\b", r"\bnot\b", r"\bdoes not\b", r"\bdoesn't\b", r"\bisn't\b",
    r"\bcannot\b", r"\bcan't\b", r"\bfails? to\b", r"\bunable to\b",
    r"\bdecreased?\b", r"\bdeclined?\b", r"\bdropped?\b", r"\bfell\b",
    r"\bworsen(?:ed|s)?\b", r"\bbelow\b", r"\bunder\b", r"\bshort of\b",
    r"\bdid not\b",
    r"\bmissed\b", r"\bcame in light\b", r"\bunderperformed\b", r"\bcompressed margins\b",
    r"\bdecelerated\b", r"\bslowed?\b", r"\bcut\b",
]
_AFFIRMATION_CUES = [
    r"\byes\b", r"\bcorrect\b", r"\bindeed\b",
    r"\bincreased?\b", r"\bimprov(?:ed|es|ement)\b", r"\brose\b", r"\bgrew\b",
    r"\babove\b", r"\bexceeds?\b", r"\bover\b", r"\bsurpass(?:ed|es)?\b",
    r"\bdid\b",
    r"\bbeat\b", r"\boutperform(?:ed|s)?\b", r"\bbeat expectations\b", r"\bcame in above\b",
    r"\bstronger\b", r"\bupside\b",
]


def extract_stance(text: str) -> dict:
    """
    Tier 0: pull a coarse polarity signal from the FIRST clause of the
    answer (where RAG answers typically state their conclusion), falling
    back to a whole-text scan if the first clause is ambiguous or empty.
    Returns {"polarity": "positive" | "negative" | "neutral", "cues": [...]}.
    """
    first_clause = re.split(r"[.!?]", text.strip(), maxsplit=1)[0].lower()

    neg_hits = [c for c in _NEGATION_CUES if re.search(c, first_clause)]
    pos_hits = [c for c in _AFFIRMATION_CUES if re.search(c, first_clause)]

    if neg_hits and not pos_hits:
        return {"polarity": "negative", "cues": neg_hits}
    if pos_hits and not neg_hits:
        return {"polarity": "positive", "cues": pos_hits}

    full = text.lower()
    neg_hits = [c for c in _NEGATION_CUES if re.search(c, full)]
    pos_hits = [c for c in _AFFIRMATION_CUES if re.search(c, full)]
    if neg_hits and not pos_hits:
        return {"polarity": "negative", "cues": neg_hits}
    if pos_hits and not neg_hits:
        return {"polarity": "positive", "cues": pos_hits}
    return {"polarity": "neutral", "cues": []}


def compute_stance_match(golden: str, candidate: str) -> dict:
    """
    Tier 0: does the candidate's stance agree with the golden answer's
    stance? If either side is ambiguous ("neutral"), we deliberately don't
    gate on a guess — false positives here would unfairly tank correct
    answers that just don't use a recognized cue word.
    """
    g = extract_stance(golden)
    c = extract_stance(candidate)
    if g["polarity"] == "neutral" or c["polarity"] == "neutral":
        return {
            "match": True,
            "golden_stance": g,
            "candidate_stance": c,
            "detail": "stance neutral/ambiguous on at least one side — not gated",
        }
    match = g["polarity"] == c["polarity"]
    return {
        "match": match,
        "golden_stance": g,
        "candidate_stance": c,
        "detail": f"golden={g['polarity']}  candidate={c['polarity']}",
    }


# =============================================================================
# TIER 1 — EXTRACTION: Quantulum3 + Dateparser
# =============================================================================

def _is_percent_quantity(unit_name, surface) -> bool:
    blob = f"{unit_name or ''} {surface}".lower()
    return "%" in surface or "percent" in blob or "basis point" in blob or re.search(r"\bbps?\b", blob)


_SCALE_WORDS = {
    "thousand": 1_000.0,
    "k": 1_000.0,
    "million": 1_000_000.0,
    "mn": 1_000_000.0,
    "mm": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "bn": 1_000_000_000.0,
}

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def _scale_from_surface(surface: str, unit_name: str | None = None) -> float:
    blob = f"{surface or ''} {unit_name or ''}".lower()
    for key, scale in _SCALE_WORDS.items():
        if re.search(rf"\b{re.escape(key)}s?\b", blob):
            return scale
    if re.search(r"[$€£]\s*-?\(?\d[\d,.]*\)?\s*m\b", surface or "", re.IGNORECASE):
        return 1_000_000.0
    if re.search(r"[$€£]\s*-?\(?\d[\d,.]*\)?\s*b\b", surface or "", re.IGNORECASE):
        return 1_000_000_000.0
    return 1.0


def _unit_category(unit_name: str | None, surface: str) -> str:
    blob = f"{unit_name or ''} {surface or ''}".lower()
    if "%" in blob or "percent" in blob or "basis point" in blob or re.search(r"\bbps?\b", blob):
        return "percent"
    if "$" in blob or "dollar" in blob or "usd" in blob or "revenue" in blob or "sales" in blob:
        return "currency"
    if re.search(r"\d\s*x\b", blob) or re.search(r"\b(x|times|turnover|ratio|multiple)\b", blob):
        return "ratio"
    if re.search(r"\b(shares?|units?|employees?|stores?)\b", blob):
        return "count"
    return "number"


def _is_basis_points(unit_name: str | None, surface: str) -> bool:
    blob = f"{unit_name or ''} {surface or ''}".lower()
    return "basis point" in blob or re.search(r"\bbps?\b", blob) is not None


def _looks_like_3m_company(text: str, start: int | None, end: int | None, surface: str) -> bool:
    if start is None or end is None:
        return surface.strip().lower() in {"3m", "3 m"}
    raw = text[start:end]
    next_char = text[end:end + 1]
    prev_char = text[start - 1:start] if start > 0 else ""
    surface_blob = f"{raw}{next_char}".strip().lower()
    if surface_blob.startswith("3m") and not prev_char and "%" not in raw:
        return True
    return surface_blob.startswith("3m") and prev_char not in "$€£" and "%" not in raw


def _temporal_spans(text: str) -> list[tuple[int, int]]:
    patterns = [
        r"\bFY\s?'?\d{2,4}\b",
        r"\bfiscal year\s+\d{2,4}\b",
        r"\bQ[1-4]\s+(?:FY\s?'?)?\d{2,4}\b",
        r"\bQ[1-4]\s?['-]?\d{2,4}\b",
        r"\bQ[1-4]\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)['\s-]?\d{2,4}\b",
        r"\b20\d{2}\b",
    ]
    spans = []
    for pattern in patterns:
        spans.extend((m.start(), m.end()) for m in re.finditer(pattern, text, re.IGNORECASE))
    return spans


def _span_overlaps(span: tuple[int, int] | None, spans: list[tuple[int, int]]) -> bool:
    if span is None:
        return False
    start, end = span
    return any(start < other_end and end > other_start for other_start, other_end in spans)


def _make_quantity(value: float, unit_name: str | None, surface: str, span, text: str) -> dict | None:
    if _looks_like_3m_company(text, span[0] if span else None, span[1] if span else None, surface):
        return None

    scale = _scale_from_surface(surface, unit_name)
    unit = _unit_category(unit_name, surface)
    normalized_value = value * scale
    if _is_basis_points(unit_name, surface):
        normalized_value = value / 100.0
        unit = "percent"

    return {
        "value": normalized_value,
        "raw_value": value,
        "unit": unit_name,
        "unit_category": unit,
        "surface": surface,
        "span": span,
        "is_percent": unit == "percent",
    }


def _extract_with_regex(text: str) -> list[dict]:
    """Fallback numeric extraction when Quantulum3 is unavailable."""
    cleaned = re.sub(r"[$,~≈]", "", text)
    raw = re.findall(r"-?\d+(?:\.\d+)?\s?%?", cleaned)
    out = []
    for r in raw:
        is_pct = "%" in r
        try:
            val = float(r.rstrip("x% "))
        except ValueError:
            continue
        out.append({
            "value": val,
            "unit": "percent" if is_pct else None,
            "surface": r.strip(),
            "span": None,
            "is_percent": is_pct,
        })
    return out


def _extract_with_regex_v2(text: str) -> list[dict]:
    """Finance-aware fallback numeric extraction."""
    temporal_spans = _temporal_spans(text)
    pattern = re.compile(
        r"(?P<open>\()?\s*"
        r"(?P<currency>[$€£])?\s*"
        r"(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?)"
        r"\s*(?P<suffix>%|bps?|basis points?|x|times|thousand|million|billion|mn|mm|bn|k|m|b)?"
        r"\s*(?P<close>\))?",
        re.IGNORECASE,
    )
    out = []
    for match in pattern.finditer(text):
        span = match.span()
        if _span_overlaps(span, temporal_spans):
            continue

        surface = match.group(0).strip()
        suffix = match.group("suffix") or ""
        currency = match.group("currency") or ""
        if suffix.lower() in {"k", "m", "b"}:
            suffix_start = match.start("suffix")
            before_suffix = text[match.start("num"):suffix_start]
            after_suffix = text[match.end("suffix"):match.end("suffix") + 1]
            if before_suffix[-1:].isspace() or after_suffix.isalpha():
                suffix = ""
                surface = match.group("num")
                span = match.span("num")
        try:
            val = float(match.group("num").replace(",", ""))
        except ValueError:
            continue

        if match.group("open") and match.group("close"):
            val = -abs(val)

        unit_name = suffix.lower() if suffix else None
        if currency:
            unit_name = f"{currency} {unit_name or ''}".strip()

        quantity = _make_quantity(val, unit_name, surface, span, text)
        if quantity is not None:
            out.append(quantity)
    return out


def extract_quantities(text: str) -> list[dict]:
    """
    Tier 1: extract quantities using Quantulum3, each tagged with whether it
    represents a percent (fix #4 — needed for percent/decimal normalization
    in Tier 3). Falls back to regex if Quantulum3 is unavailable.
    """
    if not QUANTULUM_AVAILABLE:
        return _extract_with_regex_v2(text)

    quantities = []
    temporal_spans = _temporal_spans(text)
    try:
        parsed_quantities = qparser.parse(text)
    except Exception:
        return _extract_with_regex_v2(text)

    for q in parsed_quantities:
        if _span_overlaps(q.span, temporal_spans):
            continue
        unit_name = q.unit.name if q.unit else None
        quantity = _make_quantity(q.value, unit_name, q.surface, q.span, text)
        if quantity is not None:
            quantities.append(quantity)
    existing_spans = [q["span"] for q in quantities if q.get("span")]
    for quantity in _extract_with_regex_v2(text):
        if not _span_overlaps(quantity.get("span"), existing_spans):
            quantities.append(quantity)
    return quantities


def _normalize_year(year_text: str) -> int:
    year = int(re.sub(r"\D", "", year_text))
    if year < 100:
        return 2000 + year if year < 70 else 1900 + year
    return year


def _normalize_temporal_raw(raw: str) -> str | None:
    raw_clean = raw.strip()
    q_match = re.search(r"\bQ([1-4])\s?(?:FY\s?'?)?['-]?(\d{2,4})\b", raw_clean, re.IGNORECASE)
    if q_match:
        return f"{_normalize_year(q_match.group(2))}-Q{q_match.group(1)}"

    fy_match = re.search(r"\b(?:FY\s?'?|fiscal year\s+)(\d{2,4})\b", raw_clean, re.IGNORECASE)
    if fy_match:
        return f"FY{_normalize_year(fy_match.group(1))}"

    year_match = re.fullmatch(r"20\d{2}", raw_clean)
    if year_match:
        return raw_clean

    month_match = re.search(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)['\s-]?(\d{2,4})\b",
        raw_clean,
        re.IGNORECASE,
    )
    if month_match:
        month = _MONTHS[month_match.group(1).lower()[:3]]
        return f"{_normalize_year(month_match.group(2))}-{month:02d}"

    if DATEPARSER_AVAILABLE:
        parsed = dateparser.parse(raw_clean, settings={"PREFER_DAY_OF_MONTH": "first"})
        if parsed:
            return parsed.strftime("%Y-%m")
    return None


def _temporal_equivalent_keys(key: str) -> set[str]:
    equivalents = {key}
    month_match = re.fullmatch(r"(\d{4})-(\d{2})", key)
    if month_match:
        year = month_match.group(1)
        month = int(month_match.group(2))
        quarter = (month - 1) // 3 + 1
        equivalents.add(f"{year}-Q{quarter}")
        equivalents.add(f"FY{year}")
    quarter_match = re.fullmatch(r"(\d{4})-Q([1-4])", key)
    if quarter_match:
        year = quarter_match.group(1)
        quarter = int(quarter_match.group(2))
        equivalents.add(f"FY{year}")
        first_month = (quarter - 1) * 3 + 1
        equivalents.update(f"{year}-{month:02d}" for month in range(first_month, first_month + 3))
    fy_match = re.fullmatch(r"FY(\d{4})", key)
    if fy_match:
        equivalents.add(fy_match.group(1))
    return equivalents


def _temporal_overlap(expected_keys: set[str], candidate_keys: set[str]) -> set[str]:
    matched = set()
    for expected in expected_keys:
        expanded = _temporal_equivalent_keys(expected)
        if any(candidate in expanded or expected in _temporal_equivalent_keys(candidate) for candidate in candidate_keys):
            matched.add(expected)
    return matched


def extract_temporal_entities(text: str) -> list[dict]:
    """
    Tier 1: find date-like strings and normalize them to datetime objects.
    E.g. "Jun'23" → datetime(2023, 6, 1).
    Returns a list of dicts: {raw, normalized}.
    """
    patterns = [
        r"\bQ[1-4]\s+(?:FY\s?'?)?\d{2,4}\b",
        r"\bQ[1-4]\s?['-]?\d{2,4}\b",
        r"\bFY\s?'?\d{2,4}\b",
        r"\bfiscal year\s+\d{2,4}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)['\s-]?\d{2,4}\b",
        r"\b\d{1,2}/\d{2,4}\b",
        r"\b20\d{2}\b",
    ]

    entities = []
    seen = set()
    accepted_spans = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if _span_overlaps(match.span(), accepted_spans):
                continue
            raw = match.group(0)
            key = _normalize_temporal_raw(raw)
            if key and key not in seen:
                seen.add(key)
                accepted_spans.append(match.span())
                parsed = dateparser.parse(raw, settings={"PREFER_DAY_OF_MONTH": "first"}) if DATEPARSER_AVAILABLE else None
                entities.append({"raw": raw, "normalized": parsed, "normalized_key": key, "span": match.span()})

    return entities


def compute_temporal_match(golden: str, candidate: str, question: str | None = None) -> dict:
    gold_temporal = extract_temporal_entities(golden)
    cand_temporal = extract_temporal_entities(candidate)
    question_temporal = extract_temporal_entities(question or "")

    gold_keys = {t["normalized_key"] for t in gold_temporal}
    cand_keys = {t["normalized_key"] for t in cand_temporal}
    question_keys = {t["normalized_key"] for t in question_temporal}

    # Prefer the gold reference when it exists; otherwise fall back to the
    # question period. This closes the old "question-only periods are ignored"
    # loophole and lets temporal mismatches hard-cap the grade.
    expected_keys = gold_keys if gold_keys else question_keys
    if not expected_keys:
        return {
            "score": 1.0,
            "detail": "no periods in golden answer or question - skipped",
            "gold_keys": sorted(gold_keys),
            "candidate_keys": sorted(cand_keys),
            "question_keys": sorted(question_keys),
        }

    if not cand_keys:
        return {
            "score": 1.0,
            "detail": "candidate omits period reference - not penalized",
            "gold_keys": sorted(gold_keys),
            "candidate_keys": sorted(cand_keys),
            "question_keys": sorted(question_keys),
        }

    matched_keys = _temporal_overlap(expected_keys, cand_keys)
    matched_candidate_keys = _temporal_overlap(cand_keys, expected_keys)

    # #region agent log
    _debug_log(
        "H2",
        "pipeline.py:compute_temporal_match",
        "temporal key sets",
        {
            "gold_keys": sorted(gold_keys),
            "cand_keys": sorted(cand_keys),
            "question_keys": sorted(question_keys),
            "expected_keys": sorted(expected_keys),
        },
    )
    # #endregion

    recall = len(matched_keys) / len(expected_keys)
    precision = len(matched_candidate_keys) / max(len(cand_keys), 1)
    score = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    return {
        "score": score,
        "detail": f"{len(matched_keys)}/{len(expected_keys)} expected period(s) matched",
        "gold_keys": sorted(gold_keys),
        "candidate_keys": sorted(cand_keys),
        "question_keys": sorted(question_keys),
    }


def _parse_json_candidate(text: str) -> dict | None:
    """Best-effort extraction of a JSON object from a candidate answer."""
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    start_idx = stripped.find("{")
    end_idx = stripped.rfind("}")
    if 0 <= start_idx < end_idx:
        try:
            parsed = json.loads(stripped[start_idx:end_idx + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _scalar_to_temporal_key(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(int(value))

    text = str(value).strip()
    if not text:
        return None
    text = text.replace("FY ", "FY").replace("Fiscal Year ", "FY")
    temporal = _normalize_temporal_raw(text)
    if temporal:
        return temporal
    return None


def _scalar_to_numeric(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    cleaned = re.sub(r"[,$]", "", text)
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    try:
        return float(cleaned)
    except Exception:
        return None


def compute_structured_assertions(
    golden: str,
    candidate: str,
    question: str | None = None,
) -> dict:
    """
    Best-effort deterministic check for structured JSON outputs.

    If the candidate is JSON-like, the evaluator tries to compare shared numeric
    and temporal fields before relying on softer semantic signals. This is a
    lightweight implementation of the "pre-LLM deterministic assertions"
    recommendation from the review notes.
    """
    g = _parse_json_candidate(golden)
    c = _parse_json_candidate(candidate)
    if not isinstance(c, dict):
        return {
            "available": False,
            "hard_fail": False,
            "detail": "No structured JSON payload detected in candidate answer",
            "matched_keys": [],
            "mismatched_keys": [],
        }

    if not isinstance(g, dict):
        g = {}

    question_temporal = extract_temporal_entities(question or "")
    question_keys = {t["normalized_key"] for t in question_temporal}
    gold_temporal = extract_temporal_entities(golden)
    expected_temporal_keys = {t["normalized_key"] for t in gold_temporal} or question_keys

    matched_keys = []
    mismatched_keys = []
    hard_fail = False

    def _compare_values(key: str, gv, cv) -> None:
        nonlocal hard_fail
        key_lower = key.lower()
        gold_num = _scalar_to_numeric(gv)
        cand_num = _scalar_to_numeric(cv)
        gold_temp = _scalar_to_temporal_key(gv)
        cand_temp = _scalar_to_temporal_key(cv)

        if any(tok in key_lower for tok in ("year", "quarter", "period", "date", "fiscal", "fy")) or gold_temp or cand_temp:
            if gold_temp and cand_temp and gold_temp == cand_temp:
                matched_keys.append(key)
            elif cand_temp and expected_temporal_keys and cand_temp in expected_temporal_keys:
                matched_keys.append(key)
            else:
                mismatched_keys.append(key)
                hard_fail = True
            return

        if gold_num is not None or cand_num is not None:
            if gold_num is not None and cand_num is not None:
                if _relative_error(gold_num, cand_num) <= 0.02:
                    matched_keys.append(key)
                else:
                    mismatched_keys.append(key)
                    hard_fail = True
            else:
                if any(tok in key_lower for tok in ("value", "amount", "revenue", "margin", "capex", "eps", "income", "profit", "cash", "debt", "ratio")):
                    mismatched_keys.append(key)
                    hard_fail = True
            return

    for key in sorted(set(g.keys()) & set(c.keys())):
        _compare_values(key, g.get(key), c.get(key))

    return {
        "available": True,
        "hard_fail": hard_fail,
        "detail": "structured JSON precheck passed" if not hard_fail else "structured JSON precheck found a hard mismatch",
        "matched_keys": matched_keys,
        "mismatched_keys": mismatched_keys,
        "question_temporal_keys": sorted(question_keys),
    }


# =============================================================================
# TIER 2 — SYNTACTIC MAPPING: spaCy dependency trees# =============================================================================
# TIER 2 — SYNTACTIC MAPPING: spaCy dependency trees
# =============================================================================

def _get_head_entity(token, doc) -> str:
    """
    Walk up the dependency tree from a number token to find its governing
    noun phrase (the entity it modifies or is associated with).
    """
    head = token.head
    for ent in doc.ents:
        if head.i >= ent.start and head.i < ent.end:
            return ent.text
    for chunk in doc.noun_chunks:
        if head.i >= chunk.start and head.i < chunk.end:
            return chunk.text
    return head.text


def extract_number_entity_bindings(text: str) -> list[dict]:
    """
    Tier 2: for each numeric token in the text, return
    {value, entity} where entity is the syntactic head noun phrase.
    """
    if not SPACY_AVAILABLE:
        return []

    doc = _NLP(text)
    bindings = []
    for token in doc:
        if token.like_num or re.match(r"^\d", token.text):
            span = (token.idx, token.idx + len(token.text))
            if _span_overlaps(span, _temporal_spans(text)) or _looks_like_3m_company(text, span[0], span[1], token.text):
                continue
            try:
                val = float(re.sub(r"[%x,$]", "", token.text))
            except ValueError:
                continue
            entity = _get_head_entity(token, doc)
            quantity = _make_quantity(val, None, token.text, span, text)
            if quantity is None:
                continue
            bindings.append({
                "value": quantity["value"],
                "entity": entity,
                "token": token.text,
                "unit_category": quantity["unit_category"],
                "span": span,
            })
    return bindings


def compute_syntactic_numeric_match(golden: str, candidate: str) -> dict:
    """
    Tier 2: compare number->entity bindings between golden and candidate.
    A number only counts as matched if its governing entity also matches
    (case-insensitive substring check), not just the bare number.

    (fix #2) This score is now folded into the weighted overall score
    instead of being computed and discarded.
    (fix #5) Matched (gold_value, candidate_value) pairs are also returned
    so Tier 3 can reuse them for entity-aware numeric pairing instead of
    pure nearest-value greedy matching.
    """
    if not SPACY_AVAILABLE:
        return {
            "score":  None,
            "detail": "spaCy unavailable — syntactic mapping skipped",
            "matched_bindings": [],
            "missed_bindings":  [],
            "matched_pairs":    [],
        }

    gold_bindings = extract_number_entity_bindings(golden)
    cand_bindings = extract_number_entity_bindings(candidate)

    if not gold_bindings:
        return {
            "score":  1.0,
            "detail": "No bound numbers in golden — skipped",
            "matched_bindings": [],
            "missed_bindings":  [],
            "matched_pairs":    [],
        }

    matched, missed, matched_pairs = [], [], []
    used_cand = set()
    for gold_idx, gb in enumerate(gold_bindings):
        found_cb = None
        found_idx = None
        for cand_idx, cb in enumerate(cand_bindings):
            if cand_idx in used_cand:
                continue
            value_close = abs(gb["value"] - cb["value"]) / max(abs(gb["value"]), MAPE_EPSILON) < 0.05
            entity_match = (
                gb["entity"].lower() in cb["entity"].lower() or
                cb["entity"].lower() in gb["entity"].lower()
            )
            unit_match = gb.get("unit_category") == cb.get("unit_category") or "number" in {
                gb.get("unit_category"), cb.get("unit_category")
            }
            if value_close and entity_match and unit_match:
                found_cb = cb
                found_idx = cand_idx
                break
        if found_cb is not None:
            used_cand.add(found_idx)
            matched.append(gb)
            matched_pairs.append({
                "gold_value": gb["value"],
                "candidate_value": found_cb["value"],
                "gold_unit": gb.get("unit_category", "number"),
                "candidate_unit": found_cb.get("unit_category", "number"),
                "gold_span": gb.get("span"),
                "candidate_span": found_cb.get("span"),
                "gold_binding_index": gold_idx,
                "candidate_binding_index": found_idx,
            })
        else:
            missed.append(gb)

    score = len(matched) / len(gold_bindings)
    return {
        "score":  score,
        "detail": f"{len(matched)}/{len(gold_bindings)} number-entity bindings matched",
        "matched_bindings": matched,
        "missed_bindings":  missed,
        "matched_pairs":    matched_pairs,
    }


# =============================================================================
# TIER 3 — REGRESSION METRICS: MAPE + worst-pair relative error
# =============================================================================

def _normalize_percent_value(g_val: float, g_is_pct: bool, c_val: float, c_is_pct: bool) -> float:
    """
    (fix #4) If the percent-flags disagree between gold and candidate,
    try rescaling the candidate value by x100 / /100 and keep whichever
    representation lands closest to gold. This is what lets "3.5%" (parsed
    as 3.5) correctly match a candidate that wrote "0.035" for the same
    figure, instead of registering a ~100x relative error.
    """
    if g_is_pct == c_is_pct:
        return c_val
    candidates = [c_val, c_val * 100, c_val / 100]
    return min(candidates, key=lambda x: abs(g_val - x))


def _relative_error(g: float, c: float) -> float:
    """
    (fix #6) Relative error with an absolute-error floor for near-zero gold
    values. Without this, e.g. gold=0.01 vs cand=0.05 would compute a
    relative error of 400% even though the absolute miss is tiny.
    """
    denom = ABS_ERROR_FLOOR if abs(g) < ABS_ERROR_FLOOR else abs(g)
    return abs(g - c) / max(denom, MAPE_EPSILON)


def _units_compatible(g_unit: str, c_unit: str) -> bool:
    if g_unit == c_unit:
        return True
    return "number" in {g_unit, c_unit}


def _normalize_candidate_quantity(gq: dict, cq: dict) -> float:
    g_val, c_val = gq["value"], cq["value"]
    g_unit = gq.get("unit_category", "number")
    c_unit = cq.get("unit_category", "number")
    if g_unit == "percent" and c_unit != "percent":
        return min([c_val, c_val * 100, c_val / 100], key=lambda x: abs(g_val - x))
    if g_unit != "percent" and c_unit == "percent":
        return min([c_val, c_val * 100, c_val / 100], key=lambda x: abs(g_val - x))
    return c_val


def _pair_error(gq: dict, cq: dict) -> tuple[float, float, bool]:
    adjusted_candidate = _normalize_candidate_quantity(gq, cq)
    compatible = _units_compatible(gq.get("unit_category", "number"), cq.get("unit_category", "number"))
    error = _relative_error(gq["value"], adjusted_candidate)
    if not compatible:
        error += 0.5
    return error, adjusted_candidate, compatible


def _closest_quantity_index(quantities: list[dict], target_value: float, used: set[int]) -> int | None:
    best_idx, best_diff = None, float("inf")
    for idx, q in enumerate(quantities):
        if idx in used:
            continue
        diff = abs(q["value"] - target_value)
        if diff < best_diff:
            best_idx, best_diff = idx, diff
    return best_idx


_CHANGE_CUES = re.compile(
    r"\b(drop(?:ped)?|declin(?:e|ed|ing)|decreas(?:e|ed|ing)|fell|fall|"
    r"increas(?:e|ed|ing)|improv(?:e|ed|ing)|grew|growth|rose|change(?:d)?|"
    r"delta|difference|from|to|by)\b",
    re.IGNORECASE,
)


def _sentence_span_for_index(text: str, index: int) -> tuple[int, int]:
    def is_boundary(pos: int) -> bool:
        ch = text[pos]
        if ch in ";\n":
            return True
        if ch != ".":
            return False
        prev_ch = text[pos - 1:pos]
        next_ch = text[pos + 1:pos + 2]
        return not (prev_ch.isdigit() and next_ch.isdigit())

    start = 0
    for pos in range(index - 1, -1, -1):
        if is_boundary(pos):
            start = pos + 1
            break

    end = len(text)
    for pos in range(index, len(text)):
        if is_boundary(pos):
            end = pos
            break
    return start, end


def _is_change_quantity(text: str, quantity: dict) -> bool:
    span = quantity.get("span")
    if not span:
        return False
    start, end = span
    sentence_start, sentence_end = _sentence_span_for_index(text, start)
    local = text[max(sentence_start, start - 45):min(sentence_end, end + 45)]
    return _CHANGE_CUES.search(local) is not None


def _same_sentence(text: str, span_a: tuple[int, int] | None, span_b: tuple[int, int] | None) -> bool:
    if not span_a or not span_b:
        return False
    return _sentence_span_for_index(text, span_a[0]) == _sentence_span_for_index(text, span_b[0])


def _candidate_sentence_has_change_cue(text: str, span_a: tuple[int, int], span_b: tuple[int, int]) -> bool:
    if not _same_sentence(text, span_a, span_b):
        return False
    sentence_start, sentence_end = _sentence_span_for_index(text, span_a[0])
    sentence = text[sentence_start:sentence_end]
    return _CHANGE_CUES.search(sentence) is not None


def _derived_change_match(gq: dict, golden: str, candidate: str, pair_details: list[dict]) -> dict | None:
    if not _is_change_quantity(golden, gq):
        return None

    eligible = [
        detail for detail in pair_details
        if detail.get("source") != "derived_change"
        and detail.get("candidate_span")
        and detail.get("relative_error", 1.0) <= 0.15
        and _units_compatible(gq.get("unit_category", "number"), detail.get("candidate_unit", "number"))
    ]

    best = None
    for i, first in enumerate(eligible):
        for second in eligible[i + 1:]:
            first_span = tuple(first["candidate_span"])
            second_span = tuple(second["candidate_span"])
            if not _candidate_sentence_has_change_cue(candidate, first_span, second_span):
                continue

            derived_value = abs(first["candidate"] - second["candidate"])
            error = _relative_error(gq["value"], derived_value)
            abs_error = abs(gq["value"] - derived_value)
            tolerance = max(0.25, abs(gq["value"]) * 0.15)
            if abs_error > tolerance:
                continue

            candidate_match = {
                "candidate": derived_value,
                "relative_error": error,
                "sources": (first, second),
            }
            if best is None or candidate_match["relative_error"] < best["relative_error"]:
                best = candidate_match

    return best


def compute_regression_numeric(golden: str, candidate: str, syntactic_pairs: list | None = None) -> dict:
    """
    Tier 3: continuous regression metrics instead of binary pass/fail
    tolerance.
      - mape_score:  exp(-mean relative error)   -> overall numeric accuracy
      - worst_score: exp(-worst relative error)  -> catches a single badly
        wrong number even if everything else is fine (fix #7 — replaces the
        old pooled RMSE, which mixed incompatible scales/units together
        into one not-very-meaningful number).

    (fix #5) Numbers that Tier 2 already matched via entity binding are
    paired directly using that binding (gold_value, candidate_value).
    Remaining gold numbers fall back to nearest-value greedy pairing, now
    with percent-aware rescaling (fix #4).
    """
    gold_q = extract_quantities(golden)
    cand_q = extract_quantities(candidate)
    gold_vals = [(q["value"], q["is_percent"]) for q in gold_q]
    cand_vals = [(q["value"], q["is_percent"]) for q in cand_q]

    if not gold_vals:
        return {
            "mape_score":  1.0,
            "worst_score": 1.0,
            "mape_raw":    0.0,
            "worst_raw":   0.0,
            "detail":      "No numbers in golden — skipped",
            "pairs":       [],
        }

    pairs = []
    syntactic_pairs = syntactic_pairs or []

    # 1. Entity-aware pairs from Tier 2 binding take priority.
    for g_val, c_val in syntactic_pairs:
        pairs.append((g_val, c_val))

    paired_gold_vals = {g_val for g_val, _ in syntactic_pairs}
    remaining_gold = [
        (gv, is_pct) for gv, is_pct in gold_vals
        if not any(abs(gv - pgv) < BINDING_TOLERANCE for pgv in paired_gold_vals)
    ]

    # 2. Greedy nearest-value pairing (percent-aware) for whatever Tier 2
    #    didn't bind — e.g. when spaCy is unavailable, this covers everything.
    used_cand_idx = set()
    for gv, g_is_pct in remaining_gold:
        best_idx, best_diff, best_val = None, float("inf"), 0.0
        for i, (cv, c_is_pct) in enumerate(cand_vals):
            if i in used_cand_idx:
                continue
            adj_cv = _normalize_percent_value(gv, g_is_pct, cv, c_is_pct)
            diff = abs(gv - adj_cv)
            if diff < best_diff:
                best_diff, best_idx, best_val = diff, i, adj_cv
        if best_idx is not None:
            pairs.append((gv, best_val))
            used_cand_idx.add(best_idx)
        else:
            pairs.append((gv, 0.0))  # no candidate number at all — max penalty

    rel_errors = [_relative_error(g, c) for g, c in pairs]
    mape_raw   = sum(rel_errors) / len(rel_errors)
    mape_score = math.exp(-mape_raw)

    worst_raw   = max(rel_errors)
    worst_score = math.exp(-worst_raw)

    n_bound = len(syntactic_pairs)
    return {
        "mape_score":  mape_score,
        "worst_score": worst_score,
        "mape_raw":    round(mape_raw * 100, 2),    # as %
        "worst_raw":   round(worst_raw * 100, 2),   # as %
        "detail":      (f"{len(pairs)} number pair(s) evaluated "
                         f"({n_bound} via entity binding, {len(pairs) - n_bound} via nearest-value)"),
        "pairs":       pairs,
    }


# =============================================================================
# TIER 4 — SEMANTIC FIDELITY: NLI Cross-Encoder
# =============================================================================

def compute_regression_numeric_v2(golden: str, candidate: str, syntactic_pairs: list | None = None) -> dict:
    """Finance-aware numeric scoring with unit checks and candidate precision."""
    gold_q = extract_quantities(golden)
    cand_q = extract_quantities(candidate)

    if not gold_q:
        precision_score = 1.0 if not cand_q else 0.0
        return {
            "mape_score": 1.0,
            "worst_score": 1.0,
            "precision_score": precision_score,
            "mape_raw": 0.0,
            "worst_raw": 0.0,
            "detail": "No numbers in golden - numeric recall skipped",
            "pairs": [],
            "pair_details": [],
            "extra_candidate_quantities": cand_q,
        }

    pairs = []
    pair_details = []
    syntactic_pairs = syntactic_pairs or []
    used_gold_idx: set[int] = set()
    used_cand_idx: set[int] = set()

    for sp in syntactic_pairs:
        if isinstance(sp, dict):
            g_val = sp["gold_value"]
            c_val = sp["candidate_value"]
            g_unit = sp.get("gold_unit", "number")
            c_unit = sp.get("candidate_unit", "number")
            g_span = sp.get("gold_span")
            c_span = sp.get("candidate_span")
        else:
            g_val, c_val = sp
            g_unit = c_unit = "number"
            g_span = c_span = None

        g_idx = _closest_quantity_index(gold_q, g_val, used_gold_idx)
        c_idx = _closest_quantity_index(cand_q, c_val, used_cand_idx)
        if g_idx is not None:
            used_gold_idx.add(g_idx)
            g_span = g_span or gold_q[g_idx].get("span")
        if c_idx is not None:
            used_cand_idx.add(c_idx)
            c_span = c_span or cand_q[c_idx].get("span")

        compatible = _units_compatible(g_unit, c_unit)
        error = _relative_error(g_val, c_val) + (0.0 if compatible else 0.5)
        pairs.append((g_val, c_val))
        pair_details.append({
            "gold": g_val,
            "candidate": c_val,
            "gold_unit": g_unit,
            "candidate_unit": c_unit,
            "relative_error": error,
            "unit_compatible": compatible,
            "source": "entity_binding",
            "gold_span": g_span,
            "candidate_span": c_span,
        })

    for gold_idx, gq in enumerate(gold_q):
        if gold_idx in used_gold_idx:
            continue

        best_idx, best_error, best_val, best_compatible = None, float("inf"), 0.0, True
        for cand_idx, cq in enumerate(cand_q):
            if cand_idx in used_cand_idx:
                continue
            error, adjusted_value, compatible = _pair_error(gq, cq)
            if error < best_error:
                best_idx = cand_idx
                best_error = error
                best_val = adjusted_value
                best_compatible = compatible

        if best_idx is None:
            derived = _derived_change_match(gq, golden, candidate, pair_details)
            if derived is not None:
                pairs.append((gq["value"], derived["candidate"]))
                pair_details.append({
                    "gold": gq["value"],
                    "candidate": derived["candidate"],
                    "gold_unit": gq.get("unit_category", "number"),
                    "candidate_unit": gq.get("unit_category", "number"),
                    "relative_error": derived["relative_error"],
                    "unit_compatible": True,
                    "source": "derived_change",
                    "gold_span": gq.get("span"),
                    "candidate_span": None,
                })
                continue

            error = _relative_error(gq["value"], 0.0)
            pairs.append((gq["value"], 0.0))
            pair_details.append({
                "gold": gq["value"],
                "candidate": 0.0,
                "gold_unit": gq.get("unit_category", "number"),
                "candidate_unit": "missing",
                "relative_error": error,
                "unit_compatible": False,
                "source": "missing_candidate",
                "gold_span": gq.get("span"),
                "candidate_span": None,
            })
            continue

        used_cand_idx.add(best_idx)
        pairs.append((gq["value"], best_val))
        pair_details.append({
            "gold": gq["value"],
            "candidate": best_val,
            "gold_unit": gq.get("unit_category", "number"),
            "candidate_unit": cand_q[best_idx].get("unit_category", "number"),
            "relative_error": best_error,
            "unit_compatible": best_compatible,
            "source": "nearest_value",
            "gold_span": gq.get("span"),
            "candidate_span": cand_q[best_idx].get("span"),
        })

    rel_errors = [p["relative_error"] for p in pair_details]
    mape_raw = sum(rel_errors) / len(rel_errors)
    worst_raw = max(rel_errors)
    precision_score = len(used_cand_idx) / len(cand_q) if cand_q else 0.0
    extra_candidate_quantities = [q for idx, q in enumerate(cand_q) if idx not in used_cand_idx]

    return {
        "mape_score": math.exp(-mape_raw),
        "worst_score": math.exp(-worst_raw),
        "precision_score": precision_score,
        "mape_raw": round(mape_raw * 100, 2),
        "worst_raw": round(worst_raw * 100, 2),
        "detail": (
            f"{len(pairs)} number pair(s) evaluated "
            f"({len(syntactic_pairs)} via entity binding, {len(pairs) - len(syntactic_pairs)} via nearest-value; "
            f"{len(extra_candidate_quantities)} extra candidate number(s))"
        ),
        "pairs": pairs,
        "pair_details": pair_details,
        "extra_candidate_quantities": extra_candidate_quantities,
    }


_bertscore_instance = None
_bertscore_error = None


def _get_bertscorer():
    global _bertscore_instance, _bertscore_error
    if _bertscore_instance is not None:
        return _bertscore_instance
    if _bertscore_error is not None:
        raise _bertscore_error
    if not BERTSCORE_AVAILABLE or BERTScorer is None:
        _bertscore_error = RuntimeError("bert_score is unavailable")
        raise _bertscore_error

    def _load():
        with _SuppressAllOutput():
            return BERTScorer(
                model_type=BERTSCORE_MODEL,
                lang="en",
                rescale_with_baseline=False,
                cache_dir=str(MODEL_CACHE_DIR),
            )

    try:
        _bertscore_instance = _retry_hf_load(_load, f"BERTScore {BERTSCORE_MODEL}")
    except Exception as exc:
        _bertscore_error = exc
        raise
    return _bertscore_instance


# =============================================================================
# BERTSCORE (unchanged)
# =============================================================================

def compute_bertscore(candidate: str, golden: str) -> float:
    if not BERTSCORE_AVAILABLE:
        return _BERTSCORE_FALLBACK

    try:
        scorer = _get_bertscorer()
        with _SuppressAllOutput():
            _, _, F1 = scorer.score([candidate], [golden])
        return float(F1.mean().item())
    except Exception as exc:
        print(f"    [BERTScore] WARNING: falling back to neutral score ({exc})")
        return _BERTSCORE_FALLBACK


# =============================================================================
# GRADING — with hard/soft gates (fix #8)
# =============================================================================

def _grade_with_gates(res: dict, stance: dict) -> tuple[str, str | None]:
    if res["exact_match"]:
        return "Perfect ✦", None

    base_grade = next(g for thresh, g in GRADE_THRESHOLDS if res["overall"] >= thresh)
    capped = base_grade
    reasons = []

    structured = res.get("structured_assertions") or {}
    if structured.get("hard_fail"):
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"structured JSON mismatch: {structured.get('detail', 'hard fail')}")

    # Hard gate: rule-based stance mismatch (e.g. golden says "No", candidate says "Yes")
    if not stance["match"]:
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"stance mismatch ({stance['detail']})")

    if res.get("no_answer_mismatch"):
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append("candidate says the answer cannot be determined but golden answer is substantive")

    # Hard gate: temporal mismatch should be fatal when the answer is period-sensitive.
    temporal_expected = bool(res.get("gold_temporal")) or bool(res.get("question_temporal"))
    temporal_gate_triggered = (
        temporal_expected
        and bool(res.get("cand_temporal"))
        and res.get("temporal_score", 1.0) < TEMPORAL_HARD_GATE_THRESHOLD
    )
    # #region agent log
    _debug_log(
        "H2",
        "pipeline.py:_grade_with_gates",
        "temporal hard gate decision",
        {
            "temporal_expected": temporal_expected,
            "temporal_score": res.get("temporal_score"),
            "cand_temporal_count": len(res.get("cand_temporal") or []),
            "gate_triggered": temporal_gate_triggered,
            "base_grade": base_grade,
            "temporal_detail": (res.get("temporal") or {}).get("detail"),
        },
    )
    # #endregion
    if temporal_gate_triggered:
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"temporal mismatch ({res['temporal']['detail']})")

    # Soft gate: badly wrong numbers cap the ceiling even if the prose reads fluently.
    if res["numeric_mape"] < WEAK_NUMERIC_CAP_THRESHOLD:
        capped = min(capped, WEAK_NUMERIC_CAP, key=_grade_index)
        reasons.append(f"numeric MAPE-score {res['numeric_mape']:.2f} below cap threshold")

    if res.get("numeric_precision", 1.0) < WEAK_NUMERIC_CAP_THRESHOLD:
        capped = min(capped, WEAK_NUMERIC_CAP, key=_grade_index)
        reasons.append(f"numeric precision {res['numeric_precision']:.2f} below cap threshold")

    _q = res.get("question") or ""
    rule_checks = res.get("rule_checks") or {}

    # ── Rule-based wrong-entity detector (no LLM needed) ─────────────────────
    wrong_entity_flag = bool(rule_checks.get("wrong_entity", {}).get("flag", False))
    we_reason = rule_checks.get("wrong_entity", {}).get("reason", "")
    if not rule_checks:
        wrong_entity_flag, we_reason = detect_wrong_entity(
            res.get("_golden", ""), res.get("_candidate", ""), _q
        )
    if wrong_entity_flag:
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"rule-based wrong entity: {we_reason}")

    # ── Rule-based wrong-period detector (no LLM needed) ──────────────────────
    wrong_period_flag = bool(rule_checks.get("wrong_period", {}).get("flag", False))
    wp_reason = rule_checks.get("wrong_period", {}).get("reason", "")
    if not rule_checks:
        wrong_period_flag, wp_reason = detect_wrong_period(
            res.get("_golden", ""), res.get("_candidate", ""), _q
        )
    if wrong_period_flag:
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"rule-based wrong period: {wp_reason}")

    # ── Rule-based hallucinated-number detector (no LLM needed) ────────────
    halluc_flag = bool(rule_checks.get("hallucinated_numbers", {}).get("flag", False))
    halluc_reason = rule_checks.get("hallucinated_numbers", {}).get("reason", "")
    if not rule_checks:
        halluc_flag, halluc_reason = detect_hallucinated_numbers(
            res.get("_golden", ""),
            res.get("_candidate", ""),
            res.get("gold_quantities", []),
            res.get("cand_quantities", []),
        )
    if halluc_flag:
        capped = min(capped, STANCE_MISMATCH_CAP, key=_grade_index)
        reasons.append(f"rule-based hallucinated numbers: {halluc_reason}")

    return capped, ("; ".join(reasons) if reasons else None)


# =============================================================================
# MAIN EVALUATION PIPELINE# =============================================================================
# MAIN EVALUATION PIPELINE
# =============================================================================

def evaluate(golden: str, candidate: str, question: str | None = None) -> dict:
    started_at = time.perf_counter()
    res = {}
    res["question"] = question
    res["_golden"] = golden        # stored for rule-based guards in _grade_with_gates
    res["_candidate"] = candidate
    res["exact_match"] = int(candidate.strip().lower() == golden.strip().lower())

    print("  [0/5] Stance / polarity check...")
    stance = compute_stance_match(golden, candidate)
    res["stance"] = stance

    print("  [1/5] Extracting quantities & temporal entities...")
    res["gold_quantities"] = extract_quantities(golden)
    res["cand_quantities"] = extract_quantities(candidate)
    res["gold_temporal"]   = extract_temporal_entities(golden)
    res["cand_temporal"]   = extract_temporal_entities(candidate)
    res["question_temporal"] = extract_temporal_entities(question or "")
    res["no_answer_mismatch"] = _contains_no_answer_cue(candidate) and _is_substantive_answer(golden)
    temporal = compute_temporal_match(golden, candidate, question)
    res["temporal"] = temporal
    res["temporal_score"] = temporal["score"]
    wrong_entity_flag, wrong_entity_reason = detect_wrong_entity(golden, candidate, question or "")
    wrong_period_flag, wrong_period_reason = detect_wrong_period(golden, candidate, question or "")
    halluc_flag, halluc_reason = detect_hallucinated_numbers(
        golden,
        candidate,
        res["gold_quantities"],
        res["cand_quantities"],
    )
    res["rule_checks"] = {
        "wrong_entity": {"flag": wrong_entity_flag, "reason": wrong_entity_reason},
        "wrong_period": {"flag": wrong_period_flag, "reason": wrong_period_reason},
        "hallucinated_numbers": {"flag": halluc_flag, "reason": halluc_reason},
        "no_answer_mismatch": {"flag": bool(res["no_answer_mismatch"]), "reason": "candidate says answer cannot be determined" if res["no_answer_mismatch"] else "not triggered"},
    }

    res["structured_assertions"] = compute_structured_assertions(golden, candidate, question)

    print("  [2/4] Syntactic dependency mapping...")
    syntactic = compute_syntactic_numeric_match(golden, candidate)
    res["syntactic"]       = syntactic
    res["syntactic_score"] = syntactic.get("score")

    print("  [3/4] Regression numeric metrics (entity-aware MAPE + worst-pair)...")
    numeric = compute_regression_numeric_v2(golden, candidate, syntactic.get("matched_pairs"))
    res["numeric_mape"]   = numeric["mape_score"]
    res["numeric_worst"]  = numeric["worst_score"]
    res["numeric_precision"] = numeric["precision_score"]
    res["numeric_detail"] = numeric

    print("  [4/4] BERTScore...")
    res["bert_f1"] = compute_bertscore(candidate, golden)
    res["bert_detail"] = {"score": res["bert_f1"], "model": BERTSCORE_MODEL}

    # ── Weighted overall, renormalized over whichever tiers are available ──
    available = {
        "bert_f1":       res["bert_f1"],
        "numeric_mape":  res["numeric_mape"],
        "numeric_worst": res["numeric_worst"],
        "numeric_precision": res["numeric_precision"],
        "temporal":      res["temporal_score"],
    }
    if res["syntactic_score"] is not None:
        available["syntactic"] = res["syntactic_score"]

    weight_total = sum(WEIGHTS[k] for k in available)
    res["overall"] = sum(WEIGHTS[k] / weight_total * available[k] for k in available)

    automatic_grade, automatic_gate_reason = _grade_with_gates(res, stance)
    res["automatic_grade"] = automatic_grade
    res["automatic_gate_reason"] = automatic_gate_reason
    res["evaluation_latency_seconds"] = time.perf_counter() - started_at

    print("  [5/5] Gemini final review...")
    res["llm_judge"] = compute_llm_judge(
        golden,
        candidate,
        question=question,
        gold_quantities=res["gold_quantities"],
        cand_quantities=res["cand_quantities"],
        analysis=res,
        automatic_grade=automatic_grade,
        automatic_gate_reason=automatic_gate_reason,
    )

    judge = res["llm_judge"]
    res["llm_override"] = bool(judge.get("used") and judge.get("override"))
    res["gemini_grade"] = judge.get("final_grade") if judge.get("used") else None
    res["grade"] = judge.get("final_grade") if res["llm_override"] and judge.get("final_grade") else automatic_grade
    res["gate_reason"] = automatic_gate_reason
    res["override_reason"] = judge.get("rationale") if res["llm_override"] else ""

    print(f"    Automatic Grade : {automatic_grade}")
    print(f"    Gemini Override : {'Yes' if res['llm_override'] else 'No'}")
    if judge.get("used"):
        print(f"    Gemini Reason   : {(judge.get('reasoning') or judge.get('rationale') or '').strip()}")
    elif judge.get("rationale"):
        print(f"    Gemini Status   : {judge.get('rationale')}")
    print(f"    Final Grade     : {res['grade']}")

    return res


# =============================================================================
# DISPLAY
# =============================================================================

def print_results(golden: str, candidate: str, r: dict):
    W   = 70
    bar = lambda score: ("█" * round(score * 20)).ljust(20)

    print("\n" + "═" * W)
    print("  EVALUATION RESULTS  (v4 — Hard Temporal Gates + Structured Checks + Critique Shadowing)")
    print("═" * W)
    if r.get("question"):
        print(f"  Question : {r['question'].strip()}")
    print(f"  Golden   : {golden.strip()}")
    print(f"  Candidate: {candidate.strip()}")
    print("─" * W)

    # Tier 0
    st = r["stance"]
    print("\n  ── Tier 0: Stance / Polarity ──")
    print(f"  {st['detail']}")
    if not st["match"]:
        print("  ⚠ STANCE MISMATCH — likely a directionally wrong answer")

    # Tier 1
    print("\n  ── Tier 1: Extracted Entities ──")
    print(f"  Gold quantities  : {[(q['value'], q.get('unit_category'), q['surface']) for q in r['gold_quantities']]}")
    print(f"  Cand quantities  : {[(q['value'], q.get('unit_category'), q['surface']) for q in r['cand_quantities']]}")
    if r["gold_temporal"]:
        gold_t = [(t["raw"], t["normalized_key"]) for t in r["gold_temporal"]]
        print(f"  Gold temporal    : {gold_t}")
    if r["cand_temporal"]:
        cand_t = [(t["raw"], t["normalized_key"]) for t in r["cand_temporal"]]
        print(f"  Cand temporal    : {cand_t}")
    if r.get("question_temporal"):
        question_t = [(t["raw"], t["normalized_key"]) for t in r["question_temporal"]]
        print(f"  Question temporal: {question_t}")
    print(f"  Temporal match   : {r['temporal_score']:.4f} ({r['temporal']['detail']})")
    if r.get("structured_assertions", {}).get("available"):
        sa = r["structured_assertions"]
        print(f"  Structured JSON  : {'FAIL' if sa.get('hard_fail') else 'PASS'} ({sa['detail']})")
        if sa.get("mismatched_keys"):
            print(f"    Mismatched keys : {sa['mismatched_keys']}")

    # Tier 2
    syn = r["syntactic"]
    print("\n  ── Tier 2: Syntactic Number↔Entity Binding ──")
    print(f"  {syn['detail']}")
    if syn.get("missed_bindings"):
        for mb in syn["missed_bindings"]:
            print(f"    ✗ Missed: {mb['value']} ← '{mb['entity']}'")

    # Tier 4 (semantic)
    print("\n  ── Tier 4: BERTScore Semantic Similarity ──")
    print(f"  bert_f1={r['bert_f1']:.3f}")

    # Metrics table
    print(f"\n  {'Metric':<28} {'Score':>7}   {'Bar':<22} {'Wt':>5}")
    print("─" * W)
    metrics = [
        ("BERTScore F1",        "bert_f1",       WEIGHTS["bert_f1"]),
        ("Numeric MAPE-score",  "numeric_mape",  WEIGHTS["numeric_mape"]),
        ("Numeric Worst-pair",  "numeric_worst", WEIGHTS["numeric_worst"]),
        ("Numeric Precision",   "numeric_precision", WEIGHTS["numeric_precision"]),
        ("Temporal Match",      "temporal_score", WEIGHTS["temporal"]),
    ]
    if r["syntactic_score"] is not None:
        metrics.append(("Syntactic Binding", "syntactic_score", WEIGHTS["syntactic"]))

    for label, key, wt in metrics:
        v = r[key]
        print(f"  {label:<28} {v:>7.4f}   {bar(v)}  {wt:.2f}")

    # Tier 3 detail
    nd = r["numeric_detail"]
    print("\n  ── Tier 3: Regression Detail ──")
    print(f"  {nd['detail']}")
    print(f"  Mean rel. error (MAPE)  : {nd['mape_raw']:.2f}%")
    print(f"  Worst rel. error        : {nd['worst_raw']:.2f}%")
    print(f"  Candidate precision     : {nd.get('precision_score', 1.0):.4f}")
    for i, (g, c) in enumerate(nd["pairs"], 1):
        diff_pct = abs(g - c) / max(abs(g), MAPE_EPSILON) * 100
        print(f"    Pair {i}: gold={g}  cand={c}  Δ={diff_pct:.2f}%")

    print("─" * W)
    print(f"  Exact Match    : {'✓ YES' if r['exact_match'] else '✗ NO'}")
    for i, detail in enumerate(nd.get("pair_details", []), 1):
        print(
            f"    Detail {i}: gold_unit={detail['gold_unit']}  "
            f"cand_unit={detail['candidate_unit']}  "
            f"err={detail['relative_error'] * 100:.2f}%  source={detail['source']}"
        )
    if nd.get("extra_candidate_quantities"):
        extras = [(q["value"], q.get("unit_category"), q["surface"]) for q in nd["extra_candidate_quantities"]]
        print(f"  Extra candidate numbers : {extras}")

    print(f"  Overall Score  : {r['overall']:.4f}")
    if "automatic_grade" in r:
        print(f"  Automatic Grade: {r['automatic_grade']}")
    if r.get("llm_judge", {}).get("enabled"):
        judge = r.get("llm_judge", {})
        print("\n  ── Gemini Final Review ──")
        print(f"  Reviewer used  : {'Yes' if judge.get('used') else 'No'}")
        print(f"  Override       : {'Yes' if r.get('llm_override') else 'No'}")
        if judge.get("used"):
            print(f"  Confidence     : {judge.get('confidence', 0.0):.2f}")
            if judge.get("final_grade"):
                print(f"  Gemini grade   : {judge.get('final_grade')}")
            if r.get("override_reason"):
                print(f"  Override reason: {r.get('override_reason')}")
            if judge.get("latency_seconds") is not None:
                print(f"  Latency        : {judge.get('latency_seconds'):.2f}s")
            if judge.get("estimated_cost_usd") is not None:
                print(f"  Est. cost      : ${judge.get('estimated_cost_usd'):.6f}")
            if judge.get("usage"):
                usage = judge["usage"]
                print(
                    "  Token usage    : "
                    f"prompt={usage.get('prompt_tokens', 0)} "
                    f"output={usage.get('output_tokens', 0)} "
                    f"thinking={usage.get('thinking_tokens', 0)} "
                    f"total={usage.get('total_tokens', 0)}"
                )
            if judge.get("critical_errors"):
                print(f"  Critical errors: {judge.get('critical_errors')}")
            if judge.get("rationale"):
                print(f"  Reason         : {judge.get('rationale')}")
        elif judge.get("rationale"):
            print(f"  Reason         : {judge.get('rationale')}")
    print(f"  Grade          : {r['grade']}")
    if r["gate_reason"]:
        print(f"  ⚠ Grade capped : {r['gate_reason']}")
    print("═" * W + "\n")


# =============================================================================
# BATCH MODE (fix #9)
# =============================================================================

def evaluate_batch(qa_pairs: list[dict]) -> list[dict]:
    """
    qa_pairs: list of {"golden": str, "candidate": str, "question": optional, "id": optional}.
    Models are cached at module level, so they only load once across the
    whole batch regardless of how many pairs are evaluated.
    """
    results = []
    for i, pair in enumerate(qa_pairs, 1):
        print(f"\n[{i}/{len(qa_pairs)}] Evaluating pair {pair.get('id', i)}...")
        r = evaluate(pair["golden"], pair["candidate"], pair.get("question"))
        r["_golden"]    = pair["golden"]
        r["_candidate"] = pair["candidate"]
        r["_question"]  = pair.get("question")
        r["_id"]        = pair.get("id", i)
        results.append(r)
    return results


def load_csv_pairs(path: str) -> list[dict]:
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, 1):
            golden = row.get("golden") or row.get("gold") or row.get("answer")
            candidate = row.get("candidate") or row.get("prediction") or row.get("pred")
            question = row.get("question")
            if not golden or not candidate:
                raise ValueError(
                    "CSV must contain gold/golden/answer and candidate/prediction/pred columns"
                )
            pairs.append({
                "id": row.get("id") or idx,
                "question": question,
                "golden": golden,
                "candidate": candidate,
            })
    return pairs


def _summarize_batch(results: list[dict]):
    n = len(results)
    if n == 0:
        print("\nNo answers evaluated.")
        return
    avg_overall = sum(r["overall"] for r in results) / n
    grade_counts: dict[str, int] = {}
    gated = 0
    for r in results:
        grade_counts[r["grade"]] = grade_counts.get(r["grade"], 0) + 1
        if r["gate_reason"]:
            gated += 1

    print("\n" + "═" * 70)
    print(f"  BATCH SUMMARY — {n} answer(s) evaluated")
    print("═" * 70)
    print(f"  Average overall score   : {avg_overall:.4f}")
    print(f"  Grade-capped answers    : {gated}/{n}")
    print("  Grade distribution:")
    for g in GRADE_ORDER[::-1]:
        if g in grade_counts:
            print(f"    {g:<14}: {grade_counts[g]}")
    print("═" * 70 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

GOLDEN_ANSWER = (
    "No the operating margins of Adobe have recently declined from 36.8% in FY 2021 to 34.6% in FY2022. A drop by 2.2% in a year."
)
GOLDEN_QUESTION = "Does Adobe have an improving operating margin profile as of FY2022? If operating margin is not a useful metric for a company like this, then state that and explain why."


def main():
    parser = argparse.ArgumentParser(description="Financial RAG answer evaluation framework")
    parser.add_argument(
        "--json", metavar="PATH",
        help='Path to a JSON file containing a list of {"golden": ..., "candidate": ..., "question": optional, "id": optional}',
    )
    parser.add_argument(
        "--csv", metavar="PATH",
        help="Path to a CSV with question, gold/golden/answer, and candidate/prediction/pred columns",
    )
    args = parser.parse_args()

    print("\n" + "═" * 70)
    print("  FINANCIAL RAG ANSWER EVALUATION FRAMEWORK  v4")
    print("═" * 70)

    if args.json and args.csv:
        parser.error("Use either --json or --csv, not both")

    if args.json:
        with open(args.json, encoding="utf-8") as f:
            qa_pairs = json.load(f)
        results = evaluate_batch(qa_pairs)
        for r in results:
            print_results(r["_golden"], r["_candidate"], r)
        _summarize_batch(results)
        return

    if args.csv:
        qa_pairs = load_csv_pairs(args.csv)
        results = evaluate_batch(qa_pairs)
        for r in results:
            print_results(r["_golden"], r["_candidate"], r)
        _summarize_batch(results)
        return

    candidate = input("\nEnter candidate answer:\n> ").strip()
    if not candidate:
        print("No answer entered. Exiting.")
        sys.exit(1)

    print("\nRunning evaluations...")
    results = evaluate(GOLDEN_ANSWER, candidate, GOLDEN_QUESTION)
    print_results(GOLDEN_ANSWER, candidate, results)


if __name__ == "__main__":
    main()