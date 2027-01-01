# AION Phase 2 scientific findings

## Scope and validity

The frozen H/X campaign captured all 2,016 assignments and is **partially scientifically valid**. Three of the six prespecified primary contrasts have valid observed results. One comparison is invalid because of an experimental wrapper defect; two NFCorpus comparisons were unavailable because acquisition rights were unresolved. Invalid and unavailable comparisons are retained as conservative p=1 entries in the six-member Holm family; they are not observed tests. The protocol is not complete.

## Valid observed primary comparisons

| Contrast | Population | Effect (95% interval) | Holm p | Interpretation |
|---|---:|---:|---:|---|
| Final-packet complete support: R4 reranked dense − R2 dense | 240 HotpotQA questions | +7.08 percentage points (+2.08, +12.08) | .0467 | Supported increase in evidence recovery; practical-value criterion not met |
| Answer token F1: D4 reranked evidence − D3 dense evidence | 240 HotpotQA questions | +8.83 points (+3.99, +13.78) | .0021 | Higher token agreement under the common prompt actually executed; prompt deviation and practical-value limits apply |
| Complete admitted support: autonomous A4 − fixed dense A1 | 80 C-ready HotpotQA questions | −42.50 percentage points (−53.75, −31.25) | .00006 | Supported deterioration for this implemented policy and setting |

The H R4−R2 paired outcomes were 29 gains, 199 ties and 12 losses. The point estimate is above zero, but the lower interval bound is below the frozen +5 percentage-point practical threshold.

## Costs and limitations

Observed R4 incremental latency was 28.72 seconds per question (95% interval 27.42–30.05), including 19.62 seconds of model loading. Removing loading arithmetically leaves 9.10 seconds (8.48–9.78), still above the five-second practical limit. This is descriptive attribution, not a measurement of an optimized warm model.

The D4−D3 point estimate is distinct from its conservative unknown-reference sensitivity analysis: effect envelope [+0.0842, +0.0925], bootstrap interval envelope [+0.0354, +0.1422], raw p upper bound .00154 and six-family adjusted upper bound .0077. The executed D prompt omitted clauses from the approved prompt, so inference is limited to the common prompt actually used. The approved practical-value criterion was not met.

All 240 D1 outputs were unresolved. This establishes abstention under the executed prompt/schema, not a lack of knowledge in the pretrained model; this design does not isolate retrieval access from model knowledge. Unresolved outputs are not scored as correct.

## Invalid and unavailable comparisons

- **A4−A3:** invalid as an estimate of the intended deterministic routing policy because a wrapper defect prevented the intended hybrid path on 65 A3 questions. The as-executed failures are preserved but are not treated as valid zero-recovery outcomes.
- **Comparative authored X:** invalid because evidence admission failed for 63 assignments, one additional assignment was affected by the hybrid wrapper defect, seven A4 responses completed directly without retrieval, and one outcome was unavailable by design. The cases are small-cell, AI-assisted challenges, not a population sample or independent human annotation.
- **NFCorpus:** both planned primary contrasts are unavailable. No NFCorpus dataset or relevance judgments are distributed here.

The A4−A1 result is a valid H-only contrast at the frozen production synthesis-admission endpoint; the actual H A4 traces did not select hybrid. The broader finding is not that autonomous research systems generally underperform.

## Interpretation boundary

The campaign demonstrates functional capture and accounting, plus one valid retrieval improvement, one valid negative strategy comparison and one valid answer-generation comparison under a disclosed prompt deviation. It does not establish general autonomous-policy improvement, practical reranking value, all six primary contrasts, external validity or a result generalizable across systems. Independent AI-assisted review recalculated preserved records; this was not external experimental replication or independent human semantic annotation.
