# ArcClip evaluation protocol (revision 57)

Status: **NOT_EVALUATED**. This document fixes the evaluation design before any test data are
collected. It supersedes `protocol.md` and `annotation_guide.md` (October 2026), whose research-question
numbering and clip-selection rule differ. Nothing here is a result.

## Research questions

* **RQ1 — selection and evidence.** Does identifier-constrained selection yield structurally valid
  setup–payoff arcs more often than generated timestamps, and, on annotated permitted data, arcs that meet
  the acceptance criteria below?
* **RQ2 — context.** Do up to three neighbouring segments per side (M1) improve translation over
  target-only requests (M0)?
* **RQ3 — glossary.** Does a curated glossary (M2) add a benefit for names and terms over M1?
* **RQ4 — resources.** How long does each stage take on the tested machine, and what latency and memory
  does translation need per model and device?

## Sources, permission and sampling

1. Twelve sources from at least three creators. Each creator or rights holder gives written permission for
   local processing, human annotation and rating, and the publication of short examples. The permission is
   stored with the source record; no source is used on an operator declaration alone.
2. Sources are grouped by broadcast (`source_group_id`): re-uploads, clips and collaboration views of one
   broadcast share a group. Three development and nine test sources are assigned by group, so no group
   crosses splits. Claims about unseen speakers require creator-held-out test sources.
3. One 15–30 min sample per source is fixed before any inference (default rule: minutes 5–25 of sources of
   at least 25 min; record any other rule and its date before inference).
4. Members-only and other paid content is excluded unless the permission covers it explicitly.

## RQ1: arc annotation and acceptance

**Annotation.** Two bilingual (Japanese–English) annotators independently read each sample with audio and
mark every acceptable arc: start, setup, payoff and end, each at an utterance boundary of the reference
transcript. An acceptable arc is a short (30–90 s), self-contained exchange in which a setup is followed by
a payoff that a viewer can follow without outside context. Several arcs per sample and story-free samples
are allowed. Disagreements are adjudicated in a third pass; adjudicated arcs are the reference.

**Agreement.** F1 between the two annotators' arcs at a temporal intersection over union (IoU) ≥ 0.5,
with one-to-one matching.

**Narrative completeness (1–5), rated per automatic arc by both annotators.**

| Score | Anchor |
|---|---|
| 5 | Setup and payoff are both inside the clip; the exchange is understandable without outside context; no unrelated material at either end |
| 4 | Complete and understandable; minor trimming would improve it |
| 3 | Understandable only with some outside context, or the payoff is weak or partly cut |
| 2 | Setup or payoff missing or cut; hard to follow |
| 1 | No exchange (lyrics, noise, greetings, unrelated talk) |

**Evidence support.** For each claim (story text of an arc, summary point, posting title or caption), the
annotators judge citation recall and precision in the sense of Gao et al. (EMNLP 2023): recall holds when
the cited segments together support the claim; a cited segment is irrelevant when it neither supports the
claim alone nor is needed together with the others.

**Acceptance.** An automatic arc is accepted when (i) it satisfies Eq. (1) of the paper (selector v6:
s ≤ a < p ≤ e, E = {a, p} ⊆ [s, e], 30–90 s); (ii) it matches an adjudicated arc at IoU ≥ 0.5 (one-to-one,
greedy by the selector's score); (iii) both annotators rate its completeness ≥ 4; and (iv) its evidence
has full recall and no irrelevant segment.

**Measures, per selector version.** Structural validity rate; accepted arcs per hour of sample; coverage
(share of adjudicated arcs matched); mean completeness; editing time, defined as the logged wall time to
bring a candidate to publishable bounds and text (or to reject it).

**Baselines.** (a) Fixed 60 s windows with 30 s hop, scored on matching, coverage and completeness only;
(b) the timestamp-generating prompt of the paper's ablation, scored like the selector.

**Error codes.** lyrics or singing read as speech; role-play read as biography; ambiguous subject;
hallucinated or garbled ASR; instructions embedded in the transcript followed by the model; other.

## RQ2 and RQ3: translation

1. **Clip list.** Annotators select at most three 30–90 s clips per test source, independently of the
   selector, before any translation. The list is frozen and passed to the runner with
   `vtubeclip experiment --frozen-clips CSV` (columns `source_id, clip_id, start_s, end_s, annotator_id,
   selection_origin`), so translation scores never depend on selector success.
2. **Modes.** M0, M1 and M2 translate the identical target segments with identical ASR, model digest,
   decoding settings and formatter.
3. **Glossary.** Entries come only from development material and record their provenance. Held-out test
   targets must contain glossary terms. Term adherence is scored by exact match of the preferred English
   (after case folding) and confirmed by the raters; the model's own list of applied terms is not used.
4. **References.** Japanese reference transcripts and English reference subtitles are produced from the
   audio by bilingual translators (not post-edited from system output), as timed subtitle files with a
   documented alignment to the target segments.
5. **Automatic metrics.** CER on the reference transcript after Unicode NFKC normalisation and removal of
   whitespace and punctuation (corpus-level). chrF++ through SacreBLEU (`chrF2++`, signature stored) on the
   raw model text in frozen clip order; failed translations count as empty output. SubER on the formatted
   subtitles against the reference subtitle files.
6. **Primary endpoint.** Paired per-source difference in chrF++ (M1 − M0 for RQ2, M2 − M1 for RQ3) with a
   95% bootstrap interval that resamples source groups (10,000 resamples). Results per source are reported.
7. **Human rating.** Two bilingual raters, blind to mode (shuffled opaque item IDs), each item shown with
   the same clip video and audio and the same neighbouring Japanese context. Faithfulness and fluency on
   1–5 scales (anchors below); counts of term errors, additions and omissions. Agreement: quadratic-weighted
   Cohen's kappa on items rated by both.

| Score | Faithfulness | Fluency |
|---|---|---|
| 5 | all meaning kept, nothing added | natural English |
| 4 | minor nuance lost | minor awkwardness |
| 3 | some meaning lost or added | understandable but unnatural |
| 2 | major meaning error | hard to read |
| 1 | wrong or untranslated | unreadable |

8. **Analyses.** Omitted subjects; dialogue borrowed from neighbouring segments; names and titles; a
   corrected-transcript condition (translation of the reference transcript) that separates ASR errors from
   translation errors.

## RQ4: resources

Stage wall times from the runtime log; the fixed-workload replay of `revision57/experiments/B2_config_benchmark`
(cold and warm passes, latency percentiles, model load, device-wide GPU memory and the Ollama process
working set) on every model and device configuration used.

## Reporting rules

No value is filled in without measurement: missing references, ratings or failed runs are reported as
counts and `NOT_EVALUATED`. Failures, retries and excluded items are reported with their causes.
Synthetic fixtures are never used as observations.
