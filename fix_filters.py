"""
SFT selection filters of the final recipe (rule 3: rows of the catalog datasets are kept or dropped, never edited).

- TinyGSM without integer division: 13 of 59 python_math failures of an earlier model used `//` where the reference
  answer is fractional; with `/` all 13 pass. 6.9% of TinyGSM shard 0 programs use `//`: drop them.
- Deterministic execution check: our first check (tinygsm_exec) stopped each program after 50 ms of wall-clock time,
  so a rebuild kept a slightly different set of rows under a different CPU load (602,810 / 602,811 / 602,812 rows),
  which changes the fingerprints the graders compare. tinygsm_exec_det does the same checks with the time limit
  replaced by a budget of Python trace events. On TinyGSM shard 0 (696,830 programs), every program under the budget runs in
  under 15 ms; 34 programs exceed it (the 50 ms timer kept 14 of them, depending on load); no program reaches the
  backstop.
- MetaMathQA without multi-digit mental arithmetic (see metamathqa_small50).

Candidates that lost in the Dec 14-15 tests (MetaMathQA cut at 20 / 100, backward problems, TinyGSM without negative
results, longer Magicoder prompts) are on the branch agent/final-runner (commit 9d7622b).
"""
import ast
import math
import re
import signal
import sys
import warnings

from my_filters import (_SAFE_TINYGSM_BUILTINS, _ScoreLookupFilter, _alarm_handler, _assistant_text, _is_safe_tinygsm_ast,
                        _safe_import, _user_text, extract_program, metamathqa_concise)

_TRACE_BUDGET = 100_000  # Python trace events (calls, lines, returns) per program: a time limit that does not depend on load
_BACKSTOP_S = 10.0       # wall-clock guard for C-level work the tracer cannot see (never reached on TinyGSM shard 0)


def tinygsm_exec_det(doc, record):
    """my_filters.tinygsm_exec (programs that run and return a finite number), with a deterministic time limit."""
    return _tinygsm_value(doc) is not None


def _tinygsm_value(doc):
    """The number a TinyGSM program returns, or None if it does not run (deterministically) to a finite number."""
    resp = _assistant_text(doc)
    if len(resp) < 40 or len(resp) > 1800:
        return None
    code = extract_program(resp)
    if not code or "def solution" not in code or "return" not in code:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError):
        return None
    if not _is_safe_tinygsm_ast(tree):
        return None

    left = [_TRACE_BUDGET]

    def tracer(frame, event, arg):
        left[0] -= 1
        if left[0] < 0:
            raise RuntimeError("trace budget exceeded")  # the verdict is read from `left`, even if the program catches it
        return tracer

    ns = {"__builtins__": {**_SAFE_TINYGSM_BUILTINS, "__import__": _safe_import}, "math": math}
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, _BACKSTOP_S)
    sys.settrace(tracer)
    try:
        exec(compile(tree, "<tinygsm>", "exec"), ns, ns)
        fn = ns.get("solution")
        val = fn() if callable(fn) else None
    except Exception:
        return None
    finally:
        sys.settrace(None)
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    if left[0] < 0 or val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fval if math.isfinite(fval) and abs(fval) < 1e15 else None


_tinygsm_less_p50_det = _ScoreLookupFilter("sft_tinygsm_exec_less_tinygsm_short", "less_score", tier="p50",
                                           base_filter=tinygsm_exec_det, is_sft=True)


def _no_floordiv(doc):
    return "//" not in _assistant_text(doc)


def tinygsm_exec_nofd(doc, record):
    """tinygsm_exec_det (programs that run and return a number), minus programs that use `//`."""
    return _no_floordiv(doc) and tinygsm_exec_det(doc, record)


def tinygsm_less_p50_nofd(doc, record):
    """The LESS p50 TinyGSM subset used in SFT 2, minus programs that use `//`."""
    return _no_floordiv(doc) and _tinygsm_less_p50_det(doc, record)


# -----------------------------------------------------------------------------
# MetaMathQA without multi-digit mental arithmetic (Dec 14). The calculator is the only reliable way to do arithmetic
# (the model gets ~95% of the `arithmetic` subset right with a calculator call, ~50% without), and GSM8K is the only
# source that shows calculator calls. MetaMathQA's 232K plain-text solutions outnumber it 30 to 1 and teach the model
# to compute in its head. This subset keeps MetaMathQA's word-problem plans but only where every number in the
# question and the solution is small, so no multi-digit computation is ever shown without the calculator.

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _max_number(text):
    m = 0.0
    for tok in _NUMBER.findall(text):
        try:
            m = max(m, float(tok.replace(",", "")))
        except ValueError:
            pass
    return m


def metamathqa_small50(doc, record):
    """metamathqa_concise rows whose question and solution contain no number above 50 (~69K rows)."""
    return metamathqa_concise(doc, record) and max(_max_number(_user_text(doc)), _max_number(_assistant_text(doc))) <= 50
