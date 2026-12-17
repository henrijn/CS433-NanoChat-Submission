"""
SFT selection filter: keep math conversations whose final answer is negative.

GSM8K answers are never negative, so after SFT and RL the model writes `#### 56` for "What is 42 minus 98?" even
right after the calculator printed -56 (0/25 negative-answer arithmetic problems after SFT, 1/25 after RL, on the
validation suite). The catalog has a few examples with a negative final answer (77 GSM-type MetaMathQA responses,
3 GSM8K train problems); this filter selects them so that SFT can repeat them. Rule-based, no model: data_flops = 0.
"""

import math

from tasks.eval_suite import extract_math_answer, parse_number


def _assistant_text(doc):
    msg = doc["messages"][-1]["content"]
    if isinstance(msg, str):
        return msg
    return "".join(p["text"] for p in msg if p.get("type") == "text")


def negative_answer(doc, record):
    """True if the final answer of the assistant turn (as the evaluation extracts it) is a negative number."""
    val = parse_number(extract_math_answer(_assistant_text(doc)))
    return val is not None and math.isfinite(val) and val < 0
