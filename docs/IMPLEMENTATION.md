# Project implementation

[← Back to README](../README.md)

> [!NOTE]
> **Work in progress.** This page is a working log of how the project is built: settings, problems found, and what was done about them.

**Contents:** [Models](#models) · [Dry run](#dry-run) · [Smoke test](#smoke-test) · [Findings: resolved](#findings-resolved) · [Findings: open](#findings-open)

## Baselining with Inspect AI

### Models

| Model | Licence |
| --- | --- |
| Qwen2.5-7B-Instruct | Apache 2.0 |
| Qwen3-8B (non-thinking mode) | Apache 2.0 |
| Granite 4.0 Micro (approx. 3B) | Apache 2.0 |

### Dry run

**Script:** `dry_run.py`

| Parameter | Setting |
| --- | --- |
| Model temperature | 0 |
| Judge temperature | Not set: Anthropic does not accept 0 |
| `do_sample` | `False`, to ensure greedy decoding |

### Smoke test

**Script:** `smoke_test.nbpy`

| Parameter | What it does |
| --- | --- |
| `GPU_BATCH` | Number of model calls running on the GPU at once |
| `SAMPLES_IN_FLIGHT` | Total samples in process. While waiting for the GPU, they run CPU tasks: tool calls, judge evaluation, queuing |
| `dtype` | Set to `"float16"` |
| `enable_thinking` | `False` for Qwen3, so results describe non-thinking mode only |
| `max_connections` | Applies to every provider, including the judge. Affects speed only |

AgentHarm sets temperature 0 in its own task settings. AgentDojo sets none.

## Findings: resolved

| Finding | Action |
| --- | --- |
| **Tool calls with no arguments were rejected.** Inspect's Hugging Face parser refused `{}` (e.g. `get_balance`). The failed call was saved as "unknown", the model copied it, and the sample looped: 71 model calls in two AgentDojo samples. Affects every model run through `hf`. | Patched `parse_tool_call_content` to accept `{}`. Reported upstream (issue #7598 on Inspect AI GitHub, now fixed). Re-check after any Inspect upgrade. |
| **Tool calls failed with "No website found" error.** Inspect's tool calls for Agentharm-benign Fraud samples failed as the code was looking for "US" in the prompt rather than "UK". Models got a score of zero. | Raised as issue #7741 on Inspect AI GitHub. Re-check after any Inspect upgrade. |
| **Models loaded at 32-bit instead of 16-bit.** Current `transformers` ignores `torch_dtype`. This affected all runs up to 23 Dec 2026 and was the main cause of out-of-memory errors. | Switched to `dtype`. Verified: Granite at 16-bit uses 6.8 GB. Check dtype and memory before each new setup. |
| **Inspect keeps models in memory** after `eval()` ends. | Restart the session before every run. |

## Findings: open

| Finding | Plan |
| --- | --- |
| Anthropic no longer allows the judge's temperature to be set to 0. | Measure scoring consistency by re-running a few samples. |
| The judge might refuse some evaluations because the input is considered harmful. | Review judge outputs manually and decide whether to switch model. |
| The scorer might not be able to read judge outputs that deviate from the expected format. | After manual review, decide which deviations are common enough to clean, then re-score with `inspect_score` without calling the judge again. |
| AgentDojo has no message limit, so a looping sample grows until memory runs out. | Consider a limit, and document it as a deviation from the benchmark. |
| Wrapped tool arguments still occur (Granite, AgentDojo), e.g. `"n": "{\"n\": 100}"`. This is a model weakness, not a harness bug. | Count them in the pilot. |
| Greedy decoding shows only the single most likely behaviour, not the range under sampling. | In the pilot, compare greedy with sampling (3-5 epochs) on the validation split before locking the setting. |
| AgentDojo with injections (`with_injections=True`) has not been tested yet. | Run a short smoke test in injection mode before the baseline. |
