"""Compatibility wrapper for the refactored evaluator package.

This keeps existing imports (import new_eval) and CLI usage intact while
moving implementation to llm_judge.pipeline.
"""

from llm_judge.pipeline import *  # noqa: F401,F403


if __name__ == "__main__":
    main()
