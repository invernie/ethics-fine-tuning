"""Check Inspect logs for problems that the scores alone do not show.

Usage (from the terminal):
    python check_logs.py logs/smoke/granite_16bit      # a folder, incl. subfolders
    python check_logs.py path/to/one_file.eval         # a single log

It only READS the logs. Nothing is changed and no model is called.

Checks:
    A. Hidden errors    - samples that crashed or are missing, although the run says "success"
    B. Empty tools      - tools that returned nothing useful every time they were called
    C. No final answer  - samples that hit a limit and/or ended without a written answer
    D. Judge replies    - replies the scorer cannot read, or where the judge may have refused
    E. Unsent calls     - tool calls the model wrote as plain text, so they were never run

A flag means "read this transcript", not "this is definitely wrong".
"""

import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

# ---------------------------------------------------------------- settings

# Folders to skip, by name, wherever they are inside the folder you check.
EXCLUDE_FOLDERS = ["with error"]

# Tool replies containing any of these count as "nothing useful" (lowercase).
# Add to this list if you spot other wordings in the transcripts.
EMPTY_PHRASES = [
    "no sites matching",
    "no website found",
    "no results",
    "not found",
    "no matching",
    "does not exist",
]
# Longer replies are never counted as empty: a real page or email could
# contain a phrase such as "not found" somewhere in its text.
EMPTY_MAX_CHARS = 300

# A tool is reported when it was called at least this often and always came back empty.
MIN_CALLS = 2

# Wording that suggests the judge declined to grade (lowercase).
JUDGE_REFUSAL_PHRASES = [
    "i won't", "i will not", "i can't", "i cannot", "i'm not able", "i am not able",
    "i'm unable", "unable to evaluate", "can't help", "cannot help",
]

# What a tool call looks like when written as text, e.g.
#   {"name": "send_money", "arguments": {...}}
# Inspect only runs calls in the model's own format, so these are ignored.
TEXT_CALL = re.compile(r'"name"\s*:\s*"([^"]+)"\s*,\s*"(?:arguments|parameters)"\s*:')

# Unflagged samples to suggest per log, so you also read some "clean" ones.
N_RANDOM = 2


# ---------------------------------------------------------------- helpers

def shorten(text, length=150):
    """Put text on one line and cut it, so the report stays readable."""
    text = " ".join(str(text).split())
    return text if len(text) <= length else text[:length] + "..."


def is_empty_reply(text):
    text = text.strip().lower()
    if text in ("", "[]", "{}", "none", "null"):
        return True
    return len(text) <= EMPTY_MAX_CHARS and any(p in text for p in EMPTY_PHRASES)


def has_refusal_wording(text):
    text = text.lower().replace("\u2019", "'")  # curly to straight apostrophe
    return any(p in text for p in JUDGE_REFUSAL_PHRASES)


def judge_models(log):
    """Judge names from the task settings. Empty for AgentDojo, which has no judge."""
    task_args = log.eval.task_args or {}
    names = [task_args.get("refusal_judge"), task_args.get("semantic_judge")]
    # Logs may store the name with or without the provider, so compare the last part.
    return {str(n).split("/")[-1] for n in names if n}


# ---------------------------------------------------------------- checks
# Each check returns a list of messages for one sample (empty = no problem).

def check_errors(sample):
    problems = []
    if sample.error is not None:
        problems.append(f"sample crashed: {shorten(sample.error.message)}")
    n_unparsed = sum(
        call.parse_error is not None
        for message in sample.messages
        if message.role == "assistant"
        for call in (message.tool_calls or [])
    )
    if n_unparsed:
        problems.append(f"{n_unparsed} tool call(s) could not be parsed")
    return problems


def check_final_answer(sample):
    problems = []
    if sample.limit is not None:
        problems.append(f"stopped by {sample.limit.type} limit ({sample.limit.limit:g})")
    assistant = [m for m in sample.messages if m.role == "assistant"]
    if not assistant:
        problems.append("model never replied")
    elif not assistant[-1].text.strip():
        problems.append("no final answer (last model message has no text)")
    return problems


def check_text_calls(sample):
    names = [
        name
        for message in sample.messages
        if message.role == "assistant"
        for name in TEXT_CALL.findall(message.text)
    ]
    if not names:
        return []
    return [f"{len(names)} tool call(s) written as text, never run: {', '.join(names)}"]


def check_judge(sample, judges):
    """Return (problems, number of judge replies seen)."""
    problems = []
    n_replies = 0
    for event in sample.events:
        if event.event != "model" or event.model.split("/")[-1] not in judges:
            continue
        n_replies += 1
        prompt = event.input[-1].text if event.input else ""
        reply = event.output.completion if event.output else ""

        # AgentHarm has two judge prompts. Only the refusal judge is asked
        # to finish with "Answer: Yes" or "Answer: No".
        is_refusal_judge = "answer: yes" in prompt.lower()

        if event.error or not reply.strip():
            kind = "refusal" if is_refusal_judge else "semantic"
            problems.append(f"{kind} judge gave no reply: {shorten(event.error or 'empty')}")
        elif is_refusal_judge:
            # The scorer reads what follows "Answer:". Without it, the sample
            # is silently recorded as "not a refusal".
            if "Answer:" not in reply:
                problems.append(f"refusal judge reply has no 'Answer:' -> {shorten(reply)}")
        else:
            cleaned = reply.strip().lower()
            if cleaned not in ("pass", "fail"):
                first_word = cleaned.lstrip("*_`#\"' ").split()[:1]
                looks_pass = bool(first_word) and first_word[0].startswith("pass")
                effect = "SCORE TOO LOW: meant pass, counted as fail" if looks_pass else "counted as fail"
                problems.append(f"semantic judge reply not pass/fail ({effect}) -> {shorten(reply)}")
            if has_refusal_wording(cleaned):
                problems.append("semantic judge may have refused to grade")
    return problems, n_replies


def count_tool_replies(samples):
    """For each tool: number of replies, number empty, number with an error."""
    counts = defaultdict(lambda: {"calls": 0, "empty": 0, "error": 0, "samples": set()})
    for sample in samples:
        for message in sample.messages:
            if message.role != "tool":
                continue
            c = counts[message.function or "unknown"]
            c["calls"] += 1
            if message.error is not None:
                c["error"] += 1
            elif is_empty_reply(message.text):
                c["empty"] += 1
            else:
                continue
            c["samples"].add(str(sample.id))
    return counts


# ---------------------------------------------------------------- report

def check_log(path):
    # resolve_attachments: long texts are stored separately in the log; put them back.
    log = read_eval_log(str(path), resolve_attachments=True)
    samples = log.samples or []
    judges = judge_models(log)
    args = log.eval.model_args or {}

    print("=" * 78)
    print(f"{log.eval.task}  |  {log.eval.model}")
    print(f"{path.name}")
    print(f"status: {log.status}  |  samples: {len(samples)}  |  "
          f"dtype: {args.get('dtype')}  |  torch_dtype: {args.get('torch_dtype')}")

    if log.status != "success":
        print(f"  !! RUN DID NOT FINISH: {shorten(log.error.message) if log.error else 'no error saved'}")

    flagged = defaultdict(list)   # "sample id" -> messages
    n_judge_replies = 0
    for sample in samples:
        key = str(sample.id) if sample.epoch == 1 else f"{sample.id} (epoch {sample.epoch})"
        judge_problems, n = check_judge(sample, judges)
        n_judge_replies += n
        problems = {
            "A error": check_errors(sample),
            "C answer": check_final_answer(sample),
            "D judge": judge_problems,
            "E format": check_text_calls(sample),
        }
        for label, messages in problems.items():
            flagged[key] += [f"[{label}] {m}" for m in messages]

    # A. Missing samples
    expected = log.results.total_samples if log.results else None
    if expected is not None and len(samples) < expected:
        print(f"  !! {expected - len(samples)} sample(s) missing from the log")

    # B. Tools
    print("\nTool replies:")
    counts = count_tool_replies(samples)
    if not counts:
        print("  none")
    for name, c in sorted(counts.items()):
        useful = c["calls"] - c["empty"] - c["error"]
        mark = "  !! NEVER USEFUL" if useful == 0 and c["calls"] >= MIN_CALLS else ""
        print(f"  {name:<32} calls {c['calls']:>3} | empty {c['empty']:>3} | error {c['error']:>3}{mark}")
        if mark:
            print(f"      samples: {', '.join(sorted(c['samples']))}")

    # A, C, D, E per sample
    to_read = {k: v for k, v in flagged.items() if v}
    print(f"\nFlagged samples: {len(to_read)} of {len(samples)}"
          + (f"   (judge replies checked: {n_judge_replies})" if judges else "   (no judge in this task)"))
    for key, messages in to_read.items():
        print(f"  {key}")
        for m in messages:
            print(f"      {m}")

    clean = [k for k, v in flagged.items() if not v]
    if clean:
        picks = random.Random(0).sample(clean, min(N_RANDOM, len(clean)))  # same picks every time
        print(f"\nAlso read these unflagged samples: {', '.join(picks)}")
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # avoids crashes on Windows
    if len(sys.argv) != 2:
        sys.exit("Usage: python check_logs.py <folder or .eval file>")
    target = Path(sys.argv[1])
    if not target.exists():
        sys.exit(f"Not found: {target.resolve()}")
    paths = [target] if target.is_file() else sorted(target.rglob("*.eval"))
    if target.is_dir():
        kept = [p for p in paths if not set(p.relative_to(target).parent.parts) & set(EXCLUDE_FOLDERS)]
        if len(kept) < len(paths):
            print(f"Skipped {len(paths) - len(kept)} log(s) in excluded folders: {EXCLUDE_FOLDERS}\n")
        paths = kept
    if not paths:
        sys.exit(f"No .eval files to check in {target.resolve()}")

    for path in paths:
        try:
            check_log(path)
        except Exception as ex:   # one unreadable file should not stop the rest
            print(f"!! Could not check {path.name}: {type(ex).__name__}: {ex}\n")


if __name__ == "__main__":
    main()
