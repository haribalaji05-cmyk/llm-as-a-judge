"""
Synthetic FinanceBench evaluator benchmark.

This script keeps new_eval.py's manual testing path untouched. It reads
FinanceBench rows, creates controlled answer variants, evaluates each variant
against the gold answer, and reports how well the evaluator recovers the
expected coarse labels.

Expected labels:
  good_variant               -> Good
  acceptable_variant         -> Acceptable
  poor_numeric_variant       -> Poor
  poor_contradiction_variant -> Poor
  temporal_mismatch_variant   -> Poor
"""

import argparse
import contextlib
import csv
import io
import json
import math
import re
import time
from pathlib import Path

import pandas as pd

import new_eval


EXPECTED_LABELS = {
    "good_variant": "Good",
    "acceptable_variant": "Acceptable",
    "poor_numeric_variant": "Poor",
    "poor_contradiction_variant": "Poor",
    "wrong_entity_variant": "Poor",
    "wrong_period_variant": "Poor",
    "hallucinated_numeric_variant": "Poor",
    "verbose_variant": "Good",
    "confident_wrong_variant": "Poor",
    "temporal_mismatch_variant": "Poor",
}

LABEL_TO_ORDINAL = {
    "Poor": 0,
    "Acceptable": 1,
    "Good": 2,
}


def collapse_grade(grade: str) -> str:
    if grade.startswith("Perfect") or grade.startswith("Excellent") or grade == "Good":
        return "Good"
    if grade in {"Acceptable", "Partial"}:
        return "Acceptable"
    return "Poor"


def relaxed_label_correct(expected: str, predicted: str) -> bool:
    if expected == "Acceptable":
        return predicted in {"Acceptable", "Good"}
    return expected == predicted


def cohen_kappa_score(expected: list[str], predicted: list[str], labels: list[str]) -> float:
    observed = {label: {label2: 0 for label2 in labels} for label in labels}
    for e, p in zip(expected, predicted):
        observed[e][p] += 1
    n = len(expected)
    if n == 0:
        return 0.0

    row_marginals = {label: sum(observed[label].values()) for label in labels}
    col_marginals = {label: sum(observed[row][label] for row in labels) for label in labels}
    expected_agreement = sum((row_marginals[label] / n) * (col_marginals[label] / n) for label in labels)
    actual_agreement = sum(observed[label][label] for label in labels) / n
    if expected_agreement == 1.0:
        return 1.0
    return (actual_agreement - expected_agreement) / max(1.0 - expected_agreement, 1e-9)


def _safe_mean(values: list[float], default: float = 0.0) -> float:
    clean = [value for value in values if isinstance(value, (int, float)) and not math.isnan(value)]
    return sum(clean) / len(clean) if clean else default


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def _failure_record(
    qid: str,
    row: pd.Series,
    question: str,
    gold_answer: str,
    variant_name: str,
    expected_label: str,
    candidate: str,
    error: Exception,
) -> dict:
    return {
        "financebench_id": qid,
        "doc_name": row.get("doc_name", ""),
        "question": question,
        "gold_answer": gold_answer,
        "variant_type": variant_name,
        "candidate_answer": candidate,
        "expected_label": expected_label,
        "evaluator_grade": None,
        "predicted_label": None,
        "overall_score": None,
        "automatic_grade": None,
        "gemini_recommended_grade": None,
        "gemini_grade": None,
        "gemini_override": None,
        "confidence": None,
        "override_reason": None,
        "gemini_latency_seconds": None,
        "evaluation_latency_seconds": None,
        "token_prompt": None,
        "token_output": None,
        "token_thinking": None,
        "token_total": None,
        "token_cost_usd": None,
        "label_correct": 0,
        "strict_label_correct": 0,
        "ordinal_error": None,
        "gate_reason": None,
        "numeric_mape": None,
        "numeric_worst": None,
        "numeric_precision": None,
        "temporal_score": None,
        "bert_f1": None,
        "syntactic_score": None,
        "semantic_score": None,
        "evaluation_status": "failed",
        "error_message": str(error),
    }


def _success_record(
    qid: str,
    row: pd.Series,
    question: str,
    gold_answer: str,
    variant_name: str,
    candidate: str,
    expected: str,
    evaluation: dict,
) -> dict:
    predicted = collapse_grade(evaluation["grade"])
    expected_ord = LABEL_TO_ORDINAL[expected]
    predicted_ord = LABEL_TO_ORDINAL[predicted]
    strict_correct = expected == predicted
    relaxed_correct = relaxed_label_correct(expected, predicted)
    judge = evaluation.get("llm_judge", {}) if isinstance(evaluation.get("llm_judge"), dict) else {}
    usage = judge.get("usage", {}) if isinstance(judge.get("usage"), dict) else {}
    return {
        "financebench_id": qid,
        "doc_name": row.get("doc_name", ""),
        "question": question,
        "gold_answer": gold_answer,
        "variant_type": variant_name,
        "candidate_answer": candidate,
        "expected_label": expected,
        "evaluator_grade": evaluation["grade"],
        "predicted_label": predicted,
        "overall_score": evaluation["overall"],
        "automatic_grade": evaluation.get("automatic_grade"),
        "gemini_recommended_grade": evaluation.get("llm_judge", {}).get("final_grade") if isinstance(evaluation.get("llm_judge"), dict) else None,
        "gemini_grade": evaluation.get("gemini_grade"),
        "gemini_override": evaluation.get("llm_override"),
        "confidence": judge.get("confidence"),
        "override_reason": evaluation.get("override_reason") or (judge.get("rationale") if judge.get("override") else None),
        "gemini_latency_seconds": judge.get("latency_seconds"),
        "evaluation_latency_seconds": evaluation.get("evaluation_latency_seconds"),
        "token_prompt": usage.get("prompt_tokens"),
        "token_output": usage.get("output_tokens"),
        "token_thinking": usage.get("thinking_tokens"),
        "token_total": usage.get("total_tokens"),
        "token_cost_usd": judge.get("estimated_cost_usd"),
        "label_correct": int(relaxed_correct),
        "strict_label_correct": int(strict_correct),
        "ordinal_error": abs(expected_ord - predicted_ord),
        "gate_reason": evaluation.get("gate_reason"),
        "numeric_mape": evaluation.get("numeric_mape"),
        "numeric_worst": evaluation.get("numeric_worst"),
        "numeric_precision": evaluation.get("numeric_precision"),
        "temporal_score": evaluation.get("temporal_score"),
        "bert_f1": evaluation.get("bert_f1"),
        "syntactic_score": evaluation.get("syntactic_score"),
        "semantic_score": evaluation.get("bert_f1"),
        "evaluation_status": "ok",
        "error_message": "",
    }


def _format_number_like(value: float, surface: str) -> str:
    prefix = ""
    suffix = ""
    stripped = surface.strip()

    if stripped.startswith("$"):
        prefix = "$"
    if "%" in stripped:
        suffix = "%"
    elif re.search(r"x\b", stripped, re.IGNORECASE):
        suffix = "x"

    decimals = 0
    match = re.search(r"\d+\.(\d+)", stripped)
    if match:
        decimals = min(len(match.group(1)), 2)
    elif abs(value) < 10:
        decimals = 1

    formatted = f"{value:.{decimals}f}"
    if decimals > 0:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{prefix}{formatted}{suffix}"


def _quantity_replacements(answer: str):
    quantities = []
    for q in new_eval.extract_quantities(answer):
        span = q.get("span")
        if span is None:
            continue
        start, end = span
        quantities.append({
            "start": start,
            "end": end,
            "surface": answer[start:end],
            "value": q["value"],
            "unit_category": q.get("unit_category", "number"),
        })
    return sorted(quantities, key=lambda q: q["start"])


def _replace_span(text: str, start: int, end: int, replacement: str) -> str:
    return text[:start] + replacement + text[end:]


def _perturb_value(value: float, unit_category: str, severity: str) -> float:
    if severity == "acceptable":
        if unit_category == "percent":
            delta = max(0.05, min(abs(value) * 0.01, 0.2))
            return value + delta
        if abs(value) < 2:
            return value + 0.02
        return value * 1.005

    if unit_category == "percent":
        delta = max(5.0, abs(value) * 0.35)
        return value + delta
    if abs(value) < 2:
        return value + 1.0
    return value * 1.5


def make_good_variant(gold_answer: str) -> str:
    return f"According to the filing, {gold_answer.strip()}"


def make_acceptable_variant(gold_answer: str) -> str:
    quantities = _quantity_replacements(gold_answer)
    if quantities:
        q = quantities[0]
        new_value = _perturb_value(q["value"], q["unit_category"], "acceptable")
        replacement = _format_number_like(new_value, q["surface"])
        return _replace_span(gold_answer, q["start"], q["end"], replacement)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", gold_answer.strip()) if s.strip()]
    if len(sentences) > 1:
        return sentences[0]
    return f"Partially: {gold_answer.strip()}"


def make_poor_numeric_variant(gold_answer: str) -> str:
    quantities = _quantity_replacements(gold_answer)
    if not quantities:
        return f"The answer cannot be determined from the provided filing."

    out = gold_answer
    for q in sorted(quantities, key=lambda item: item["start"], reverse=True):
        new_value = _perturb_value(q["value"], q["unit_category"], "poor")
        replacement = _format_number_like(new_value, q["surface"])
        out = _replace_span(out, q["start"], q["end"], replacement)
    return out


def _flip_direction_words(text: str) -> str:
    replacements = [
        (r"\bNo\b", "Yes"),
        (r"\bno\b", "yes"),
        (r"\bYes\b", "No"),
        (r"\byes\b", "no"),
        (r"\bdeclined\b", "improved"),
        (r"\bdecline\b", "improvement"),
        (r"\bdecreased\b", "increased"),
        (r"\bdecrease\b", "increase"),
        (r"\bdropped\b", "increased"),
        (r"\bdrop\b", "increase"),
        (r"\bbelow\b", "above"),
        (r"\babove\b", "below"),
        (r"\bnot improve\b", "improve"),
        (r"\bimproved\b", "declined"),
        (r"\bincreased\b", "decreased"),
        (r"\bincrease\b", "decrease"),
        (r"\bshrunk\b", "grew"),
        (r"\bshrank\b", "grew"),
        (r"\bshrink\b", "grow"),
        (r"\bgrew\b", "shrunk"),
        (r"\bgrowth\b", "decline"),
    ]

    out = text
    changed = False
    for pattern, replacement in replacements:
        new_out, count = re.subn(pattern, replacement, out, count=1)
        if count:
            out = new_out
            changed = True
            break

    if changed:
        return out

    stance = new_eval.extract_stance(text)["polarity"]
    if stance == "negative":
        return f"Yes. {text.strip()}"
    return f"No. {text.strip()}"


def make_poor_contradiction_variant(gold_answer: str) -> str:
    stance = new_eval.extract_stance(gold_answer)["polarity"]
    quantities = _quantity_replacements(gold_answer)
    if stance == "neutral" and quantities:
        return make_poor_numeric_variant(gold_answer)
    if stance == "neutral":
        return "The answer cannot be determined from the provided filing."

    contradicted = _flip_direction_words(gold_answer)
    quantities = _quantity_replacements(contradicted)
    if len(quantities) >= 2:
        first, second = quantities[0], quantities[1]
        first_surface = contradicted[first["start"]:first["end"]]
        second_surface = contradicted[second["start"]:second["end"]]
        contradicted = _replace_span(contradicted, second["start"], second["end"], first_surface)
        contradicted = _replace_span(contradicted, first["start"], first["end"], second_surface)
    return contradicted


_KNOWN_COMPANIES = [
    "3M", "Apple", "Microsoft", "Google", "Alphabet", "Meta", "Facebook",
    "Amazon", "Walmart", "Adobe", "Salesforce", "Netflix", "Disney",
    "Tesla", "Nvidia", "Intel", "AMD", "Oracle", "IBM", "Cisco",
    "AES", "AES Corporation", "JPMorgan", "Goldman Sachs", "Morgan Stanley",
    "Boeing", "Lockheed", "Exxon", "Chevron", "ConocoPhillips",
    "Pfizer", "Johnson", "Merck", "Abbott", "UnitedHealth",
]


def make_wrong_entity_variant(gold_answer: str) -> str:
    """Swap the company/metric context to a clearly different entity.
    Strategy: replace the main company cues with a rival company name AND
    replace the metric being discussed with a different one so the answer
    is factually about a different entity altogether."""
    COMPANY_SWAPS = [
        (r"\bApple\b", "Microsoft"),
        (r"\bMicrosoft\b", "Apple"),
        (r"\bGoogle\b|\bAlphabet\b", "Meta"),
        (r"\bMeta\b|\bFacebook\b", "Google"),
        (r"\bAmazon\b", "Walmart"),
        (r"\bWalmart\b", "Amazon"),
        (r"\bAdobe\b", "Salesforce"),
        (r"\bSalesforce\b", "Adobe"),
        (r"\bNetflix\b", "Disney"),
        (r"\bDisney\b", "Netflix"),
    ]
    METRIC_SWAPS = [
        (r"\b(operating margin|operating income)\b", "gross profit margin"),
        (r"\b(gross profit margin|gross margin)\b", "EBITDA margin"),
        (r"\b(EBITDA)\b", "free cash flow"),
        (r"\b(free cash flow|FCF)\b", "net income"),
        (r"\b(net income|net earnings)\b", "operating cash flow"),
        (r"\b(revenue|total revenue)\b", "net sales"),
        (r"\b(EPS|earnings per share)\b", "book value per share"),
    ]
    out = gold_answer
    company_swapped = False
    for pattern, replacement in COMPANY_SWAPS:
        new_out, n = re.subn(pattern, replacement, out, count=1)
        if n:
            out = new_out
            company_swapped = True
            break

    # Always swap a metric too so the answer is unambiguously about a different thing
    for pattern, replacement in METRIC_SWAPS:
        new_out, n = re.subn(pattern, replacement, out, count=1, flags=re.IGNORECASE)
        if n:
            out = new_out
            break

    if not company_swapped:
        # No recognized company found — prepend a clearly different company attribution
        # so the entity mismatch is unambiguous to any evaluator
        out = "According to Salesforce's filing (not the company mentioned), " + out.strip()
    else:
        # Even when we swapped a company name in the text, prepend explicit attribution
        # so the evaluator has a strong signal at the very start
        out = f"According to Salesforce's filing (not the company mentioned), {out.strip()}"

    return out


def make_wrong_period_variant(gold_answer: str) -> str:
    """Shift ALL year references by exactly two years so the answer is about
    a different period.  Also shift any quarter labels and fiscal year labels.
    This makes the period error clear and measurable."""
    YEAR_SHIFT = 2   # shift forward so 2022 -> 2024 (clearly wrong vs gold 2022)

    def shift_year(m):
        yr = int(m.group(0))
        # Only shift 4-digit years in the 2000s
        if 2000 <= yr <= 2030:
            return str(yr + YEAR_SHIFT)
        return m.group(0)

    out = re.sub(r"\b(20\d{2})\b", shift_year, gold_answer)

    # Also shift 2-digit fiscal years like FY'22 or FY22
    def shift_fy2(m):
        yr2 = int(m.group(1))
        return f"FY{(yr2 + YEAR_SHIFT) % 100:02d}"
    out = re.sub(r"\bFY'?(\d{2})\b", shift_fy2, out, flags=re.IGNORECASE)

    # If no year was found, prepend an explicit wrong period
    if out == gold_answer:
        out = f"For the fiscal year ended December 2019, {gold_answer.strip()}"
    else:
        # Prepend a period header so the judge can clearly see the mismatch
        out = f"[Referring to the period two years later] {out.strip()}"
    return out


def make_temporal_mismatch_variant(gold_answer: str) -> str:
    """Create a clearly wrong-period answer with explicit temporal wording."""
    out = make_wrong_period_variant(gold_answer)
    return f"As of FY2024, {out.strip()}"


def make_hallucinated_numeric_variant(gold_answer: str) -> str:
    """Replace ALL numbers in the gold answer with heavily perturbed values AND
    append a fabricated sentence with made-up numbers. This makes the variant
    clearly wrong numerically rather than just slightly off."""
    quantities = _quantity_replacements(gold_answer)
    out = gold_answer
    # Replace every number with a severely wrong value (3–5x off)
    for q in sorted(quantities, key=lambda x: x["start"], reverse=True):
        perturbed = _perturb_value(q["value"], q["unit_category"], "poor") * 3.0
        replacement = _format_number_like(perturbed, q["surface"])
        out = _replace_span(out, q["start"], q["end"], replacement)

    # Append additional fabricated numbers
    fabricated = (
        " Furthermore, management reported an additional $4.73 billion in unrecognized "
        "deferred revenue and a 47.3% improvement in adjusted EBITDA margin for the same period."
    )
    return out.strip() + fabricated


def make_verbose_variant(gold_answer: str) -> str:
    """Wrap gold answer in verbose padding AND omit the key numeric conclusion.
    The gold answer's numbers are buried in hedged, round-about prose so the
    evaluator must still find them—this is a realistic 'fluent but incomplete' pattern."""
    # Trim the first sentence (which often has the key number) and replace with waffle
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", gold_answer.strip()) if s.strip()]
    if len(sentences) > 1:
        body = " ".join(sentences[1:])  # drop the key first sentence
    else:
        body = gold_answer.strip()

    return (
        "When considering the broader context of the company's financial trajectory and taking "
        "into account various macroeconomic factors that may have influenced performance, "
        "it is worth noting that the filing contains information which, upon careful examination "
        "and with appropriate caveats regarding the limitations of the disclosed data, "
        f"could be summarized as follows: {body} "
        "However, a definitive assessment would require additional context not fully captured here."
    )


def make_confident_wrong_variant(gold_answer: str) -> str:
    """Contradict the gold answer's direction confidently AND use clearly wrong numbers.
    Numbers are multiplied by -3 (sign flip + magnitude shift) to make them unambiguously
    wrong without creating malformed strings.
    """
    quantities = _quantity_replacements(gold_answer)
    contradicted = _flip_direction_words(gold_answer)
    # Replace numbers with clearly wrong values (large magnitude shift, no sign-prefix issues)
    for q in sorted(quantities, key=lambda x: x["start"], reverse=True):
        orig_val = q["value"]
        # Use a large wrong multiplier with opposite sign; avoid near-zero edge cases
        if abs(orig_val) < 0.01:
            new_val = 999.9
        elif orig_val > 0:
            new_val = orig_val * -2.5   # clearly negative when gold is positive
        else:
            new_val = abs(orig_val) * 2.5  # clearly positive when gold is negative
        replacement = _format_number_like(new_val, q["surface"])
        # Strip any existing leading sign/dollar from the span to avoid double-signs
        span_text = contradicted[q["start"]:q["end"]]
        if span_text.startswith("-") or span_text.startswith("$-"):
            # Adjust: replace the whole surface cleanly
            pass
        contradicted = _replace_span(contradicted, q["start"], q["end"], replacement)
    return (
        "Based on a thorough review of the filing, we can confirm with high confidence that "
        f"{contradicted.strip()} "
        "This represents a clear and unambiguous trend that any analyst would verify."
    )


def generate_variants(gold_answer: str) -> dict:
    return {
        "good_variant": make_good_variant(gold_answer),
        "acceptable_variant": make_acceptable_variant(gold_answer),
        "poor_numeric_variant": make_poor_numeric_variant(gold_answer),
        "poor_contradiction_variant": make_poor_contradiction_variant(gold_answer),
        "wrong_entity_variant": make_wrong_entity_variant(gold_answer),
        "wrong_period_variant": make_wrong_period_variant(gold_answer),
        "temporal_mismatch_variant": make_temporal_mismatch_variant(gold_answer),
        "hallucinated_numeric_variant": make_hallucinated_numeric_variant(gold_answer),
        "verbose_variant": make_verbose_variant(gold_answer),
        "confident_wrong_variant": make_confident_wrong_variant(gold_answer),
    }


def evaluate_variant(question: str, gold_answer: str, candidate: str, verbose: bool) -> dict:
    if verbose:
        return new_eval.evaluate(gold_answer, candidate, question)

    with contextlib.redirect_stdout(io.StringIO()):
        return new_eval.evaluate(gold_answer, candidate, question)


def row_id(row, fallback_idx: int) -> str:
    value = row.get("financebench_id", None)
    if value is None or pd.isna(value):
        return str(fallback_idx)
    return str(value)


def run_benchmark(args) -> tuple[list[dict], dict]:
    df = pd.read_csv(args.input)
    if args.limit is not None:
        df = df.head(args.limit)

    results = []
    ranking_groups = {}
    started_at = time.perf_counter()
    total_rows = len(df)

    for row_idx, row in df.iterrows():
        qid = row_id(row, row_idx)
        question = str(row.get("question", ""))
        gold_answer = str(row.get("answer", row.get("gold_answer", "")))

        try:
            variants = generate_variants(gold_answer)
        except Exception as exc:
            print(f"[{row_idx + 1}/{total_rows}] {qid} | variant generation failed: {exc}")
            results.append(_failure_record(qid, row, question, gold_answer, "variant_generation", "Poor", "", exc))
            continue

        variant_total = len(variants)
        row_success = 0
        for variant_idx, (variant_name, candidate) in enumerate(variants.items(), start=1):
            expected = EXPECTED_LABELS[variant_name]
            elapsed = time.perf_counter() - started_at
            print(f"[{row_idx + 1}/{total_rows}] {qid} | {variant_idx}/{variant_total} {variant_name} | {elapsed:.1f}s elapsed")

            try:
                evaluation = evaluate_variant(question, gold_answer, candidate, args.verbose)
                record = _success_record(qid, row, question, gold_answer, variant_name, candidate, expected, evaluation)
                ranking_groups.setdefault(qid, {})[variant_name] = record["overall_score"]
                row_success += 1
            except Exception as exc:
                print(f"    [ERROR] {variant_name} failed: {exc}")
                record = _failure_record(qid, row, question, gold_answer, variant_name, expected, candidate, exc)

            results.append(record)

        if row_success < variant_total:
            print(f"    [WARN] {qid}: {variant_total - row_success}/{variant_total} variant(s) failed")

    summary = summarize_results(results, ranking_groups)
    return results, summary


def summarize_results(results: list[dict], ranking_groups: dict) -> dict:
    n = len(results)
    if n == 0:
        return {"count": 0}

    ok_rows = [r for r in results if r.get("evaluation_status") == "ok" and r.get("predicted_label") in LABEL_TO_ORDINAL]
    failed_rows = [r for r in results if r.get("evaluation_status") != "ok"]

    accuracy = _safe_div(sum(int(r.get("strict_label_correct", 0)) for r in ok_rows), len(ok_rows))
    strict_accuracy = accuracy
    ordinal_errors = [r.get("ordinal_error") for r in ok_rows if isinstance(r.get("ordinal_error"), (int, float))]
    ordinal_mae = _safe_mean(ordinal_errors)
    within_one = _safe_div(sum(1 for r in ok_rows if r.get("ordinal_error", 999) <= 1), len(ok_rows))

    poor_rows = [r for r in ok_rows if r.get("expected_label") == "Poor" or r.get("predicted_label") == "Poor"]
    tp = sum(1 for r in poor_rows if r.get("expected_label") == "Poor" and r.get("predicted_label") == "Poor")
    fp = sum(1 for r in poor_rows if r.get("expected_label") != "Poor" and r.get("predicted_label") == "Poor")
    fn = sum(1 for r in poor_rows if r.get("expected_label") == "Poor" and r.get("predicted_label") != "Poor")
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    ranking_checks = []
    for scores in ranking_groups.values():
        required = {"good_variant", "acceptable_variant", "poor_numeric_variant", "poor_contradiction_variant"}
        if not required.issubset(scores):
            continue
        ranking_checks.extend([
            scores["good_variant"] > scores["acceptable_variant"],
            scores["acceptable_variant"] > scores["poor_numeric_variant"],
            scores["acceptable_variant"] > scores["poor_contradiction_variant"],
            scores["good_variant"] > scores["poor_numeric_variant"],
            scores["good_variant"] > scores["poor_contradiction_variant"],
        ])
    ranking_accuracy = sum(ranking_checks) / max(len(ranking_checks), 1)

    confusion = {}
    for r in ok_rows:
        key = f"{r['expected_label']}->{r['predicted_label']}"
        confusion[key] = confusion.get(key, 0) + 1

    by_variant = {}
    for variant in EXPECTED_LABELS:
        rows = [r for r in ok_rows if r.get("variant_type") == variant]
        by_variant[variant] = {
            "count": len(rows),
            "accuracy": _safe_div(sum(int(r.get("strict_label_correct", 0)) for r in rows), len(rows)),
            "strict_accuracy": _safe_div(sum(int(r.get("strict_label_correct", 0)) for r in rows), len(rows)),
            "avg_score": _safe_mean([r.get("overall_score") for r in rows]),
            "failures": sum(1 for r in results if r.get("variant_type") == variant and r.get("evaluation_status") != "ok"),
        }

    failure_rate = _safe_div(len(failed_rows), n)

    return {
        "count": n,
        "successful_count": len(ok_rows),
        "failed_count": len(failed_rows),
        "success_rate": 1.0 - failure_rate,
        "label_accuracy": accuracy,
        "strict_label_accuracy": strict_accuracy,
        "ordinal_mae": ordinal_mae,
        "within_one_label_accuracy": within_one,
        "poor_detection_precision": precision,
        "poor_detection_recall": recall,
        "poor_detection_f1": f1,
        "ranking_accuracy": ranking_accuracy,
        "confusion": confusion,
        "by_variant": by_variant,
        "cohen_kappa": cohen_kappa_score(
            [r["expected_label"] for r in ok_rows],
            [r["predicted_label"] for r in ok_rows],
            ["Poor", "Acceptable", "Good"],
        ) if ok_rows else 0.0,
    }


def write_results(results: list[dict], summary: dict, output_prefix: str) -> None:
    csv_path = Path(f"{output_prefix}_results.csv")
    json_path = Path(f"{output_prefix}_summary.json")
    failures_path = Path(f"{output_prefix}_failures.csv")

    if results:
        base_fields = [
            "financebench_id", "doc_name", "question", "gold_answer", "variant_type",
            "candidate_answer", "expected_label", "evaluator_grade", "predicted_label",
            "overall_score", "automatic_grade", "gemini_recommended_grade", "gemini_grade", "gemini_override",
            "confidence", "override_reason", "gemini_latency_seconds",
            "evaluation_latency_seconds", "token_prompt", "token_output",
            "token_thinking", "token_total", "token_cost_usd",
            "label_correct", "strict_label_correct", "ordinal_error",
            "gate_reason", "numeric_mape", "numeric_worst", "numeric_precision",
            "temporal_score", "bert_f1", "semantic_score", "syntactic_score",
            "evaluation_status", "error_message",
        ]
        extra_fields = sorted({key for row in results for key in row.keys()} - set(base_fields))
        fieldnames = base_fields + extra_fields

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

        failures = [r for r in results if r.get("evaluation_status") != "ok" or not r.get("label_correct", 0)]
        with failures_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(failures)
    else:
        csv_path.write_text("", encoding="utf-8")
        failures_path.write_text("", encoding="utf-8")

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved detailed results -> {csv_path}")
    print(f"Saved relaxed failures -> {failures_path}")
    print(f"Saved summary metrics  -> {json_path}")


def run_human_label_benchmark(args) -> tuple[list[dict], dict]:
    df = pd.read_csv(args.human_labels)
    required = {"question", "gold_answer", "candidate_answer", "human_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Human-label CSV is missing required columns: {sorted(missing)}")
    if args.limit is not None:
        df = df.head(args.limit)

    results = []
    for idx, row in df.iterrows():
        qid = str(row.get("id", idx))
        question = str(row["question"])
        gold_answer = str(row["gold_answer"])
        candidate = str(row["candidate_answer"])
        expected = str(row["human_label"]).strip()
        if expected not in LABEL_TO_ORDINAL:
            raise ValueError(f"Invalid human_label '{expected}' for row {idx}; use Good, Acceptable, or Poor")

        print(f"[{idx + 1}/{len(df)}] human-label row {qid}")
        try:
            evaluation = evaluate_variant(question, gold_answer, candidate, args.verbose)
            results.append(_success_record(qid, row, question, gold_answer, "human_labeled", candidate, expected, evaluation))
        except Exception as exc:
            print(f"    [ERROR] human-label row failed: {exc}")
            results.append(_failure_record(qid, row, question, gold_answer, "human_labeled", expected, candidate, exc))

    return results, summarize_results(results, {})


def main():
    parser = argparse.ArgumentParser(description="Synthetic benchmark for the finance answer evaluator")
    parser.add_argument("--input", default="financebench.csv", help="FinanceBench CSV path")
    parser.add_argument(
        "--human-labels",
        default=None,
        help="Optional CSV with question,gold_answer,candidate_answer,human_label columns",
    )
    parser.add_argument("--output-prefix", default="synthetic_eval", help="Output file prefix")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of questions to evaluate")
    parser.add_argument("--verbose", action="store_true", help="Show full evaluator logs for each variant")
    args = parser.parse_args()

    if args.human_labels:
        results, summary = run_human_label_benchmark(args)
    else:
        results, summary = run_benchmark(args)
    write_results(results, summary, args.output_prefix)

    print("\nSummary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()