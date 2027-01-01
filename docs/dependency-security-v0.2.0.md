# v0.2.0 dependency security and compatibility

## Public installation lock

The v0.2.0 public lock resolves the optional reranking stack to:

| Package | Corrected locked version | Previous public lock |
|---|---:|---:|
| `transformers` | `5.25.1` | `4.57.6` |
| `sentence-transformers` | `5.7.0` | `5.7.0` |
| `torch` | `2.16.0` | `2.16.0` |
| `huggingface-hub` | `2.9.0` | `0.36.2` |
| `tokenizers` | `0.23.3` | `0.22.2` |

The smallest secure Transformers line verified with this integration is 5.25.x. Transformers 5.25 requires Hugging Face Hub 2.4 or later, so the optional extra now declares `huggingface-hub>=2.4,<3` and `transformers>=5.25,<5.26`. The lock selects 5.25.1. Sentence Transformers remains on 5.7.0 and PyTorch remains on its existing 2.16.0 resolution. All AION model IDs, immutable model revisions, retrieval and reranking configuration, fusion, and experimental definitions are unchanged.

Install the optional providers with:

```bash
uv sync --locked --extra rerank
```

## Advisory resolution

The previous Transformers 4.57.6 resolution matched seven known advisory records. The corrected lock was audited against OSV using `uv audit`; no advisory was suppressed or excepted.

| Advisory | Severity | Affected range / fix | Corrected status |
|---|---|---|---|
| CVE-2026-4372 / GHSA-29pf-2h5f-8g72 | High | `<5.3.0`; fixed 5.3.0 | 5.25.1 is patched. The Qwen `AutoModelForCausalLM.from_pretrained` path remains covered by this version fix. |
| CVE-2026-5241 / GHSA-fgcw-684q-jj6r | High | `<5.5.0`; fixed 5.5.0 | 5.25.1 is patched; AION does not use LightGlue. |
| CVE-2026-9856 / GHSA-xrqw-3rrv-vx5w | High | `<5.10.0`; fixed 5.10.0 | 5.25.1 is patched; AION does not call the affected `save_pretrained` path. |
| CVE-2026-80047 / GHSA-x9r9-c232-4q39 | High | GHSA lists 4.49.0 through 5.8.1 and no patched version | Upstream PR #48620 fixes the pre-consent file write; the fix shipped in 5.17.0 and is present in 5.25.1. AION does not call `load_custom_generate` and sets `trust_remote_code=False`. The GHSA record still has no patched-version field; the source-level fix and zero-finding OSV audit are recorded without suppressing the advisory. |
| CVE-2026-145808 / GHSA-p9cj-vqc4-6qf6 | High | `<5.25.0`; fixed 5.25.0 | 5.25.1 is patched. AION does not expose the affected Transformers `serve` endpoints. |
| CVE-2026-1839 / GHSA-69w3-r845-3855 | Moderate | `<5.0.0rc3`; fixed 5.0.0rc3; affected Trainer checkpoint condition uses PyTorch `<2.6` | Transformers 5.25.1 and PyTorch 2.16.0 are outside the affected conditions; AION does not instantiate Trainer. |
| CVE-2025-14929 / GHSA-8jfx-5878-hv4v | High | PyPA/OSV affected range ends at 5.0.0rc0; no 4.x fix | Stable 5.25.1 is outside the affected range; AION does not use X-CLIP conversion. |

The advisory records and reachability notes are machine-readable in [`transformers-advisory-resolution-v0.2.0.json`](security/transformers-advisory-resolution-v0.2.0.json). The complete new lock, including standard and optional dependency closures, reports **0 vulnerabilities** and **0 adverse statuses** in 152 audited packages. The standard install reports 0 in 104 packages. The optional Studio dependency group reports 0 in 88 packages. These results are a snapshot of the OSV records queried during this verification; they do not guarantee future audit results.

## Compatibility evidence

Validation used the actual public provider code and exact pinned model revisions:

- Installed and imported Transformers 5.25.1, Sentence Transformers 5.7.0, PyTorch 2.16.0, and Hugging Face Hub 2.9.0 together.
- Confirmed `CrossEncoder` accepts AION's existing `local_files_only`, `trust_remote_code`, `model_kwargs`, `max_length`, and activation arguments; confirmed the `AutoModelForCausalLM.from_pretrained` and tokenizer APIs remain importable.
- Ran all public Python tests: 1,177 passed, 1 skipped.
- Ran a tiny operational smoke with the already cached exact pinned MiniLM and Qwen revisions, CPU, two synthetic candidate texts, and batch size two. Both providers loaded locally and returned valid score/rank results. This is compatibility evidence only, not a scientific experiment or benchmark.
- Existing tests cover model/tokenizer call contracts, immutable revisions, input formatting, ordering, CPU/MPS selection behavior, pair batching and resource accounting, invalid outputs, structured failure behavior, and missing optional dependencies.
- Reinstalled and ran example 106 with the optional Studio group and its localhost fixture-backed server; it passed.
- The default install was separately resolved without the reranking extra; the public Python suite also passed with the optional extra present.

## Historical experiment boundary

The AION-018 model identities, historical dependency identities, raw captures, analyses, configurations, and conclusions are unchanged. The effects and qualifications in the scientific findings remain associated with their preserved experimental environment. The public v0.2.0 install now uses Transformers 5.25.1; the published effects were not measured using this patched dependency environment.
