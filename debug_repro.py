import os
os.environ["LLM_JUDGE"] = "0"
os.environ["DEBUG_RUN_ID"] = "post-fix"

from llm_judge import pipeline as p

QUESTION = "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"
GOLD = "$1577.00"

cases = [
    ("good_variant", "According to the filing, $1577.00", "Good"),
    ("wrong_period_variant", "For the fiscal year ended December 2019, $1577.00", "Poor"),
    ("question_2022", "If we exclude M&A in 2022, the consumer segment shrunk by 0.9% organically.", "Good"),
]

q2022 = "If we exclude the impact of M&A, which segment has dragged down 3M's overall growth in 2022?"
gold2022 = "The consumer segment shrunk by 0.9% organically."

for name, candidate, expected in cases:
    q = q2022 if name == "question_2022" else QUESTION
    g = gold2022 if name == "question_2022" else GOLD
    print(f"\n=== {name} ===")
    try:
        r = p.evaluate(g, candidate, q)
        print(f"grade={r['grade']} temporal_score={r['temporal_score']} gate={r.get('gate_reason')}")
    except Exception as exc:
        print(f"FAILED: {exc}")
