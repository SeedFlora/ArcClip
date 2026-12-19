"""A5 / Task 2: assistant review of the 160 automatic M1 outputs (full-stream run).

Counts what the stored review records say (70 material corrections, 90 retained),
splits them by review pass and clip, and checks the application against the
project review.json.

The original review did NOT record a structured error category per correction;
it recorded one free-text reason per segment plus a one-line summary
("borrow upcoming utterances, reverse the intended subject, or treat ambiguous
titles/names literally"). This script therefore derives an INDICATIVE category
for each of the 70 reasons with explicit, deterministic keyword rules (below).
The rules were written by the analysing AI assistant after reading the reasons;
the result is a single-annotator, post-hoc grouping, not a recorded label and
not an error rate.

A model-independent indicator of "borrowed" context is also computed: for every
automatic output, the highest character-level similarity (difflib ratio, lower-
cased) to the automatic output of any of the three preceding or three following
targets of the same clip.

Read-only; writes corrections.json next to this script. English text excerpts
are not copied; examples are paraphrased by hand in EXAMPLES below.
Run:  py -3 a5_corrections.py [--root <PROJECT_ROOT>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL = "video_e5d8005471cdccc8_850a0554"

# Keyword rules over the recorded free-text reason (case-insensitive).
RULES = {
    "borrowed_from_neighbouring_context": r"borrow|repeats a later|from later|later (utterance|remark|statement)|upcoming",
    "reversed_or_wrong_subject_or_addressee": (
        r"second-person|first-person|interlocutor|self-insult|collective|\bgroup\b|male person|"
        r"the speaker alone|speaker's|announcing her own|potential viewers|the user means|unsupported you|"
        r"addresses people|is her own|\bsubject is\b"
    ),
    "name_or_title_rendered_literally_or_wrongly": (
        r"\btitle\b|\bnamed\b|search (string|result|hits)|(?<!self-)\bname\b"
    ),
}
# Reviewed-text evidence that also indicates a name/title problem: an explicit
# "[name unclear]"/"[title unclear]" marker, or a quoted capitalised title of at
# most two words (e.g. a song or search term restored as a quoted title).
NAME_MARKERS = r"\[(name|title) unclear\]|\"[A-Z][\w-]*(?: [A-Z][\w-]*)?\""
PRIORITY = list(RULES) + ["other"]
OTHER_SUBTYPES = {
    "literal_idiom_or_colloquialism": r"idiom|literal|colloquial|homophone|not physical|not a physically",
    "malformed_or_unclear_asr_or_lyric": r"malformed|unclear|missing object|fragment|repeated syllables",
    "modality_or_certainty_changed": r"tentative|modality|hypothesis|incipient|suspicion|as fact",
    "invented_or_unsupported_content": r"invent|adds an unsupported|added|unsupported|omits|loses the contrast",
}

# Hand-written, de-identified paraphrases (no names, no transcript text), keyed by
# the segment number whose recorded reason they paraphrase.
EXAMPLES = {
    "borrowed_from_neighbouring_context": {
        "segment_number": 394,
        "paraphrase": (
            "While recalling a concert, the streamer first describes only her vague expectations before arriving; "
            "the automatic M1 output for that segment already stated the surprise about the performers not talking, "
            "which is said only in later segments. The reviewer replaced it with a rendering of the expectation alone."
        ),
    },
    "reversed_or_wrong_subject_or_addressee": {
        "segment_number": 1306,
        "paraphrase": (
            "In a recommendation addressed to potential viewers (roughly: watch it if you can stomach intense scenes "
            "and feel up to it), the automatic output turned the condition into a first-person statement about the "
            "streamer's own well-being; the reviewer restored the second-person condition."
        ),
    },
    "name_or_title_rendered_literally_or_wrongly": {
        "segment_number": 229,
        "paraphrase": (
            "While the streamer searched a song list for a song whose one-word title is an English loanword, the "
            "automatic outputs translated the search results literally (as spray products, theatre plays, or a person "
            "owning several kinds of rays); the reviewer rendered them as quoted search hits."
        ),
    },
    "other": {
        "segment_number": 555,
        "paraphrase": (
            "A colloquial expression for getting angry while watching a show was rendered literally as watching "
            "'while cutting'; the reviewer replaced it with the idiomatic meaning."
        ),
    },
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(segment_id: str) -> int:
    return int(segment_id.rsplit("s", 1)[1])


def classify(reason: str, reviewed: str) -> list[str]:
    labels = [name for name, rx in RULES.items() if re.search(rx, reason, flags=re.I)]
    if re.search(NAME_MARKERS, reviewed, flags=re.I) and "name_or_title_rendered_literally_or_wrongly" not in labels:
        labels.append("name_or_title_rendered_literally_or_wrongly")
    return labels or ["other"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    validation = root / "outputs" / "validation"
    project = root / "outputs" / FULL
    qa_path = validation / "more-clips-subtitle-actual-qa.json"
    proposals_path = validation / "more-clips-subtitle-review.json"
    applied_path = validation / "more-clips-review-applied.json"
    app_qa_path = validation / "more-clips-review-application-qa.json"
    review_path = project / "review.json"
    clips_path = project / "clips.json"
    qa, proposals, applied, app_qa = read(qa_path), read(proposals_path), read(applied_path), read(app_qa_path)
    review, clips = read(review_path), read(clips_path)
    rows = qa["corrections"]
    material = [r for r in rows if r["apply"]]
    retained = [r for r in rows if not r["apply"]]

    # Consistency with the project's stored review edits.
    stored_edits = {
        sid: text
        for per_clip in review["translation_edits"]["context"].values()
        for sid, text in (per_clip.get("translations", per_clip)).items()
    }
    applied_match = {r["segment_id"]: r["reviewed_en"] for r in material} == stored_edits

    # Per clip.
    clip_of = {sid: c["clip_id"] for c in clips for sid in c["segment_ids"]}
    per_clip = []
    for c in clips:
        ids = set(c["segment_ids"])
        per_clip.append(
            {
                "clip_id": c["clip_id"],
                "source_interval_s": [c["start_s"], c["end_s"]],
                "targets": len(ids),
                "material_corrections": sum(r["segment_id"] in ids for r in material),
                "retained": sum(r["segment_id"] in ids for r in retained),
            }
        )

    # Retained-decision reasons: specific vs. the generic batch reason.
    generic = Counter(r["reason"] for r in retained).most_common(1)[0]

    # Indicative categories.
    classified = []
    for r in material:
        labels = classify(r["reason"], r["reviewed_en"])
        primary = next(p for p in PRIORITY if p in labels)
        subtypes = (
            [name for name, rx in OTHER_SUBTYPES.items() if re.search(rx, r["reason"], flags=re.I)]
            if primary == "other"
            else []
        )
        classified.append(
            {
                "segment_id": r["segment_id"],
                "segment_number": number(r["segment_id"]),
                "clip_id": clip_of[r["segment_id"]],
                "labels": labels,
                "primary": primary,
                "other_subtypes": subtypes,
                "proposal_source": r["proposal_source"],
                "reviewed_text_has_uncertainty_marker": bool(re.search(r"\[[^\]]*unclear[^\]]*\]", r["reviewed_en"], re.I)),
                "automatic_chars": len(r["automatic_en"]),
                "reviewed_chars": len(r["reviewed_en"]),
                "automatic_vs_reviewed_similarity": round(
                    SequenceMatcher(None, r["automatic_en"].lower(), r["reviewed_en"].lower()).ratio(), 3
                ),
                "raw_model_uncertainty_note_present": bool(r["raw_uncertainty_note"]),
                "reason_sha256_12": hashlib.sha256(r["reason"].encode()).hexdigest()[:12],
            }
        )
    primary_counts = Counter(c["primary"] for c in classified)
    label_counts = Counter(label for c in classified for label in c["labels"])
    multi = sum(len(c["labels"]) > 1 for c in classified)
    other_sub = Counter(s for c in classified for s in c["other_subtypes"])

    # Model-independent duplication indicator among automatic outputs (all 160).
    # The Japanese source similarity of the same pair separates legitimate
    # repetition (the streamer repeats herself) from a translation that copies a
    # neighbour although the sources differ. Japanese text is not written out.
    auto = {r["segment_id"]: r["automatic_en"] for r in rows}
    source = {r["segment_id"]: r["text_ja"] for r in rows}
    corrected_ids = {m["segment_id"] for m in material}
    dup_rows = []
    for c in clips:
        ids = c["segment_ids"]
        for i, sid in enumerate(ids):
            best, best_sid = 0.0, None
            for j in range(max(0, i - 3), min(len(ids), i + 4)):
                if j == i:
                    continue
                ratio = SequenceMatcher(None, auto[sid].lower(), auto[ids[j]].lower()).ratio()
                if ratio > best:
                    best, best_sid = ratio, ids[j]
            ja_ratio = None if best_sid is None else SequenceMatcher(None, source[sid], source[best_sid]).ratio()
            dup_rows.append(
                {
                    "segment_id": sid,
                    "max_similarity_to_neighbour_automatic_output": round(best, 3),
                    "most_similar_neighbour": best_sid,
                    "neighbour_offset": None if best_sid is None else ids.index(best_sid) - i,
                    "japanese_source_similarity_of_same_pair": None if ja_ratio is None else round(ja_ratio, 3),
                    "materially_corrected": sid in corrected_ids,
                    "neighbour_materially_corrected": best_sid in corrected_ids,
                }
            )

    def dup_count(threshold, ja_below=None):
        hits = [
            d
            for d in dup_rows
            if d["max_similarity_to_neighbour_automatic_output"] >= threshold
            and (ja_below is None or d["japanese_source_similarity_of_same_pair"] < ja_below)
        ]
        pairs = {tuple(sorted((d["segment_id"], d["most_similar_neighbour"]))) for d in hits}
        return {
            "english_similarity_threshold": threshold,
            "japanese_similarity_below": ja_below,
            "automatic_outputs": len(hits),
            "distinct_pairs": len(pairs),
            "of_which_materially_corrected": sum(d["materially_corrected"] for d in hits),
            "pairs_with_at_least_one_side_corrected": sum(
                any(x in corrected_ids for x in pair) for pair in pairs
            ),
            "exact_english_duplicates": sum(d["max_similarity_to_neighbour_automatic_output"] == 1.0 for d in hits),
        }

    auto_chars = sum(c["automatic_chars"] for c in classified)
    rev_chars = sum(c["reviewed_chars"] for c in classified)
    result = {
        "script": str(Path(__file__).resolve()),
        "inputs": {
            str(p): sha256(p)
            for p in (qa_path, proposals_path, applied_path, app_qa_path, review_path, clips_path)
        },
        "review_origin": qa["review_origin"],
        "human_bilingual_reference": qa["human_bilingual_reference"],
        "audiovisual_review_performed": qa["audiovisual_review_performed"],
        "measurement_policy_recorded": qa["measurement_policy"],
        "counts": {
            "automatic_m1_outputs_reviewed": len(rows),
            "material_corrections": len(material),
            "retained_automatic": len(retained),
            "material_share_pct": round(100 * len(material) / len(rows), 2),
            "recorded_material_correction_count": qa["material_correction_count"],
            "recorded_retained_automatic_count": qa["retained_automatic_count"],
            "decision_values": dict(Counter(r["decision"] for r in rows)),
        },
        "review_passes": {
            "pass1_source_only_proposals": {
                "file": str(proposals_path),
                "proposed_corrections": proposals["proposed_correction_count"],
                "automatic_translation_available_at_review": proposals["automatic_translation_available_at_review"],
                "recorded_interpretation_confidence": dict(
                    Counter(c["text_interpretation_confidence"] for c in proposals["corrections"])
                ),
                "confidence_is_calibrated": False,
            },
            "pass2_comparison_with_actual_automatic_output": {
                "file": str(qa_path),
                "pass1_proposals_applied": qa["existing_proposals_applied_count"],
                "pass1_proposals_not_applied_automatic_retained": qa["existing_proposals_retained_count"],
                "additional_corrections_without_pass1_proposal": qa["additional_material_correction_count"],
                "decisions_hard_coded_in": str(validation / "_review_story_translations.py"),
            },
            "cross_tab_proposal_source_by_apply": {
                f"{k[0]}|apply={k[1]}": v
                for k, v in Counter((r["proposal_source"], r["apply"]) for r in rows).items()
            },
        },
        "retained_reason_types": {
            "generic_batch_reason_count": generic[1],
            "generic_batch_reason": generic[0],
            "segment_specific_reason_count": len(retained) - generic[1],
        },
        "application_check": {
            "stored_project_review_edits": len(stored_edits),
            "stored_edits_equal_material_corrections": applied_match,
            "application_qa_status": app_qa["status"],
            "application_qa_checks": app_qa["checks"],
            "raw_automatic_unchanged_recorded": applied["raw_automatic_unchanged"],
        },
        "per_clip": per_clip,
        "categories_indicative": {
            "recorded_as_structured_field": False,
            "recorded_summary_sentence": qa["observed_automatic_output_issues"],
            "method": "deterministic keyword rules over each recorded reason (see RULES in script); primary label by priority "
            + " > ".join(PRIORITY)
            + "; single AI annotator, post hoc, not validated",
            "rules": RULES,
            "name_marker_rule_on_reviewed_text": NAME_MARKERS,
            "primary_counts": {p: primary_counts.get(p, 0) for p in PRIORITY},
            "label_counts_multilabel": dict(label_counts),
            "corrections_with_more_than_one_label": multi,
            "other_subtype_counts_multilabel": dict(other_sub),
            "examples_paraphrased": EXAMPLES,
            "per_correction": classified,
        },
        "edit_shape": {
            "reviewed_texts_with_bracketed_uncertainty_marker": sum(c["reviewed_text_has_uncertainty_marker"] for c in classified),
            "material_corrections_whose_raw_output_had_model_uncertainty_note": sum(
                c["raw_model_uncertainty_note_present"] for c in classified
            ),
            "automatic_chars_of_70": auto_chars,
            "reviewed_chars_of_70": rev_chars,
            "median_automatic_vs_reviewed_similarity": statistics.median(
                c["automatic_vs_reviewed_similarity"] for c in classified
            ),
            "reviewed_shorter_than_automatic": sum(c["reviewed_chars"] < c["automatic_chars"] for c in classified),
            "reviewed_longer_than_automatic": sum(c["reviewed_chars"] > c["automatic_chars"] for c in classified),
        },
        "neighbour_duplication_indicator": {
            "definition": "max difflib ratio between a target's automatic M1 text and the automatic text of any of the 3 preceding/3 following targets in the same clip (lower-cased); the Japanese source ratio of the same pair is reported to separate genuine repetition",
            "en_ge_0.8": dup_count(0.8),
            "en_ge_0.8_and_ja_lt_0.5": dup_count(0.8, 0.5),
            "en_ge_0.6": dup_count(0.6),
            "en_ge_0.6_and_ja_lt_0.5": dup_count(0.6, 0.5),
            "per_target": dup_rows,
        },
        "figure3_cue": {
            "segment_id": "video_e5d8005471cdccc8_850a0554:s0000150",
            "decision": next(r for r in rows if number(r["segment_id"]) == 150)["decision"],
            "apply": next(r for r in rows if number(r["segment_id"]) == 150)["apply"],
            "pass1_proposal_existed": next(r for r in rows if number(r["segment_id"]) == 150)["proposed_en"] is not None,
            "recorded_uncertainty": "pronoun in the ASR may be an ASR error; no audio verification",
        },
    }
    out = HERE / "corrections.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("counts", "retained_reason_types")}, indent=1))
    print("applied match:", applied_match, len(stored_edits))
    print("primary:", result["categories_indicative"]["primary_counts"], "multi:", multi)
    print("labels:", dict(label_counts), "other sub:", dict(other_sub))
    print("edit shape:", result["edit_shape"])
    ind = result["neighbour_duplication_indicator"]
    for key in ("en_ge_0.8", "en_ge_0.8_and_ja_lt_0.5", "en_ge_0.6", "en_ge_0.6_and_ja_lt_0.5"):
        print("dup", key, ind[key])
    for d in dup_rows:
        if d["max_similarity_to_neighbour_automatic_output"] >= 0.6:
            print("  ", number(d["segment_id"]), number(d["most_similar_neighbour"]), d["max_similarity_to_neighbour_automatic_output"],
                  d["japanese_source_similarity_of_same_pair"], d["materially_corrected"], d["neighbour_materially_corrected"])
    for c in classified:
        print(c["segment_number"], c["primary"], c["labels"], c["other_subtypes"])


if __name__ == "__main__":
    main()
