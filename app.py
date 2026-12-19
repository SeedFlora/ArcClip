"""Streamlit review interface; CLI and UI use the same persisted pipeline artifacts."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from vtubeclip.cache import read_json, stable_hash
from vtubeclip.config import ROOT, Config, load_config
from vtubeclip.pipeline import (
    editorialize_project,
    export_project,
    preview_clip,
    process_video,
    save_editorial_review,
    save_review,
    translate_project,
)
from vtubeclip.schemas import Clip, Transcript, TranslationSet

st.set_page_config(page_title="VTubeClip Local", layout="wide")
st.title("VTubeClip Local")
st.caption(
    "Draft klip dengan cerita, judul, caption, dan subtitle Jepang → Inggris. Tinjau dialog serta batas klip sebelum digunakan."
)
if "project" not in st.session_state and (ROOT / "outputs" / "last_project.json").is_file():
    st.session_state["project"] = read_json(ROOT / "outputs" / "last_project.json")["project"]


def report_error(error):
    st.error(f"{type(error).__name__}: {error}")


def local_path(text: str) -> Path | None:
    return Path(text.strip().strip('"')).resolve() if text.strip() else None


def active_config() -> Config:
    return Config.model_validate(st.session_state.get("config", load_config("laptop").model_dump()))


def show_local_video(path: str | Path):
    path = Path(path)
    if not path.is_file():
        st.info("File preview tidak lagi tersedia. Siapkan kembali preview klip.")
    elif path.stat().st_size > 200 * 1024**2:
        st.info(f"Video melebihi 200 MB. Gunakan pemutar video eksternal untuk membuka file ini: {path}")
    else:
        st.video(str(path))


def run_action(fn, label):
    if st.session_state.get("processing"):
        st.warning("Proses masih berjalan. Tunggu sampai tahap selesai.")
        return None
    st.session_state["processing"] = True
    try:
        with st.status(label, expanded=True) as status:
            result = fn()
            status.update(label="Selesai", state="complete")
            return result
    except Exception as error:
        report_error(error)
        return None
    finally:
        st.session_state["processing"] = False


import_tab, process_tab, review_tab, research_tab = st.tabs(
    ["1. Import & Pengaturan", "2. Proses", "3. Review & Ekspor", "4. Research"]
)

with import_tab:
    profile = st.selectbox(
        "Profil perangkat",
        ["laptop", "cpu"],
        help="CPU memakai profil manual. Sistem tidak mengganti backend/model secara diam-diam.",
    )
    base = load_config(profile)
    with st.form("import_settings"):
        path_text = st.text_input(
            "Path video lokal (disarankan untuk file besar)", placeholder=r"E:\Video\stream Jepang.mp4"
        )
        upload = st.file_uploader("Atau impor file kecil", type=["mp4", "mkv", "webm", "mov"])
        title = st.text_input("Judul")
        creator = st.text_input("Kreator")
        creator_display_name = st.text_input(
            "Nama tampil kreator untuk judul/caption",
            help="Opsional, misalnya Creator. Dipakai sebagai atribusi dalam judul/caption.",
        )
        source_url = st.text_input("URL sumber (metadata opsional)")
        permission_note = st.text_area("Catatan izin penggunaan")
        permission = st.checkbox("Saya menyatakan bahwa pemrosesan video ini diizinkan")
        st.caption("Pernyataan ini dicatat; aplikasi tidak memverifikasi hak hukum.")
        llm_model = st.text_input("Model Ollama lokal", value=base.llm.model)
        asr_model = st.text_input("Model ASR atau folder model lokal", value=base.asr.model)
        glossary_text = st.text_input("Path glossary CSV (opsional; M2 memerlukannya)")
        mode = st.selectbox("Mode terjemahan", ["auto", "segment", "context", "context_glossary"])
        audio_track = st.number_input("Indeks track audio (mulai 0)", min_value=0, value=0)
        top_k = st.number_input("Maksimum klip", min_value=1, max_value=3, value=3)
        col1, col2 = st.columns(2)
        minimum = col1.number_input("Durasi minimum klip (detik)", min_value=1.0, value=30.0)
        maximum = col2.number_input("Durasi maksimum klip (detik)", min_value=1.0, value=90.0)
        saved = st.form_submit_button("Simpan input & pengaturan")
    if saved:
        try:
            if not permission or not permission_note.strip():
                raise ValueError("Catatan dan pernyataan izin wajib diisi")
            path = local_path(path_text)
            if path is None and upload:
                # Stream to disk rather than creating another full-file bytes copy.
                folder = ROOT / "data" / "input"
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=folder, prefix="import_", suffix=Path(upload.name).suffix, delete=False
                ) as target:
                    for chunk in iter(lambda: upload.read(1024 * 1024), b""):
                        target.write(chunk)
                    path = Path(target.name)
            if path is None or not path.is_file():
                raise ValueError("Video lokal belum tersedia")
            base.llm.model = llm_model.strip()
            base.asr.model = asr_model.strip()
            base.highlight.top_k = int(top_k)
            # Revalidate the pair together, allowing a valid new range without transient assignment errors.
            settings = base.model_dump()
            settings["highlight"].update(min_seconds=minimum, max_seconds=maximum)
            base = Config.model_validate(settings)
            st.session_state["config"] = base.model_dump()
            st.session_state["input"] = {
                "input": str(path),
                "title": title,
                "creator": creator,
                "creator_display_name": creator_display_name.strip() or None,
                "source_url": source_url or None,
                "permission_note": permission_note,
                "permission_confirmed": permission,
                "audio_track": int(audio_track),
                "mode": None if mode == "auto" else mode,
                "glossary": str(local_path(glossary_text)) if glossary_text.strip() else None,
            }
            st.success("Input tersimpan. Jalankan tahap pada area Proses.")
        except Exception as error:
            report_error(error)
    if st.button("Periksa instalasi & aset (doctor)"):
        from vtubeclip.doctor import doctor

        result = run_action(lambda: doctor(active_config()), "Memeriksa instalasi")
        if result:
            st.json(result)

with process_tab:
    st.write(
        "Progress menampilkan tahap yang benar-benar mulai/selesai. Durasi inferensi bergantung pada perangkat dan panjang dialog."
    )
    resume = st.checkbox("Resume cache yang cocok", value=True)
    skip_render = st.checkbox("Tunda render untuk review terlebih dahulu", value=True)
    if st.button("Proses video", disabled=not bool(st.session_state.get("input"))):
        values = dict(st.session_state["input"])
        values["input"] = Path(values["input"])
        values["glossary"] = Path(values["glossary"]) if values["glossary"] else None
        project = run_action(
            lambda: process_video(
                config=active_config(),
                resume=resume,
                render=not skip_render,
                progress=lambda stage, state, detail: st.write(f"{stage}: {state} {detail}"),
                **values,
            ),
            "Memproses video",
        )
        if project:
            st.session_state["project"] = str(project)
            # Update before constructing the keyed widget; its old value would
            # otherwise replace the newly completed project on the same rerun.
            st.session_state["project_path"] = str(project)
    project_text = st.text_input(
        "Project untuk resume/review", value=st.session_state.get("project", ""), key="project_path"
    )
    if project_text:
        st.session_state["project"] = project_text
        project = local_path(project_text)
        if project and project.is_dir():
            statuses = [read_json(p) for p in project.glob("status/*.json")]
            if not statuses:
                statuses = [read_json(p) for p in project.glob("stage_cache/*/*/status.json")]
            if statuses:
                st.dataframe(pd.DataFrame(statuses), hide_index=True)
            runtime = project / "runtime.jsonl"
            if runtime.exists():
                st.dataframe(pd.read_json(runtime, lines=True), hide_index=True)

with review_tab:
    project = local_path(st.session_state.get("project", ""))
    if not project or not (project / "clips.json").exists():
        st.info("Proses video atau isi path project pada area Proses.")
    else:
        try:
            video = read_json(project / "video.json")
            transcript = Transcript.model_validate(read_json(project / "transcript.json"))
            clips = [Clip.model_validate(x) for x in read_json(project / "clips.json")]
            st.caption(f"Project: {project}")
            if (project / "summary.md").exists():
                with st.expander("Ringkasan draft beserta evidence"):
                    st.markdown((project / "summary.md").read_text(encoding="utf-8"))
            available_modes = [p.stem for p in (project / "translations").glob("*.json")]
            selected_mode = st.selectbox("Subtitle otomatis", available_modes or ["context"])
            translation_file = project / "translations" / f"{selected_mode}.json"
            translations = (
                TranslationSet.model_validate(read_json(translation_file))
                if translation_file.exists()
                else None
            )
            texts = {t.segment_id: t.text_en for t in translations.translations} if translations else {}
            review = (
                read_json(project / "review.json")
                if (project / "review.json").exists()
                else {"clips": {}, "transcript": {}}
            )
            editorial_records = (
                read_json(project / "editorial.json") if (project / "editorial.json").exists() else []
            )
            editorials = {item["clip_id"]: item for item in editorial_records}
            editorial_edits = review.get("editorial_edits", {})

            def candidate_title(candidate):
                automatic = editorials.get(candidate.clip_id, {})
                edited = editorial_edits.get(candidate.clip_id, {})
                return edited.get("title_id") or automatic.get("title_id") or candidate.title_en

            if not clips:
                st.warning(
                    "Tidak ada kandidat valid. Periksa audit highlight dan dialog; aplikasi tidak mengarang kandidat."
                )
            else:
                editorial_settings = (
                    read_json(project / "editorial_settings.json")
                    if (project / "editorial_settings.json").exists()
                    else {}
                )
                display_name = st.text_input(
                    "Nama tampil kreator pada posting",
                    value=editorial_settings.get("creator_display_name") or video.get("creator", ""),
                    key=f"editorial_creator:{project}",
                    help="Atribusi yang kamu berikan untuk judul/caption, misalnya Creator.",
                )
                if st.button("Generate judul, caption & inti cerita"):
                    generated = run_action(
                        lambda: editorialize_project(
                            project, creator_display_name=display_name.strip() or None, resume=resume
                        ),
                        "Menyusun cerita, judul, dan caption dari dialog klip",
                    )
                    if generated is not None:
                        st.rerun()
                selection = st.selectbox(
                    "Kandidat klip",
                    range(len(clips)),
                    format_func=lambda i: (
                        f"{candidate_title(clips[i])} ({clips[i].start_s:.1f}–{clips[i].end_s:.1f}s)"
                    ),
                )
                clip = clips[selection]
                st.write(f"{clip.category} · skor rubric heuristik {clip.rubric_score}/5")
                st.write(clip.selection_reason)
                if clip.review_flags:
                    st.warning("needs_review: " + ", ".join(clip.review_flags))
                saved = review.get("clips", {}).get(clip.clip_id, {})
                editorial = editorials.get(clip.clip_id)
                if editorial:
                    human_editorial = editorial_edits.get(clip.clip_id, {})
                    posting = {**editorial, **human_editorial}
                    st.markdown(f"**Inti klip:** {posting['essence_id']}")
                    reviewed_hash = human_editorial.get("automatic_editorial_hash")
                    if reviewed_hash and reviewed_hash != stable_hash(editorial):
                        st.warning(
                            "Koreksi judul/caption berasal dari draft sebelumnya. Tinjau lagi setelah regenerasi cerita."
                        )
                    if editorial.get("needs_review"):
                        st.warning(
                            "Judul/caption perlu review: "
                            + (editorial.get("review_note") or "Periksa kesesuaian dengan dialog.")
                        )
                    segment_by_id = {s.segment_id: s for s in transcript.segments}
                    start, end = saved.get("start_s", clip.start_s), saved.get("end_s", clip.end_s)
                    stale = [
                        sid
                        for sid in posting.get("evidence_segment_ids", [])
                        if sid not in segment_by_id
                        or segment_by_id[sid].start_s < start
                        or segment_by_id[sid].end_s > end
                    ]
                    if stale:
                        st.warning(
                            "Batas edit membuang evidence cerita. Tinjau kembali judul/caption agar cocok dengan klip: "
                            + ", ".join(stale)
                        )
                    st.caption(
                        "Draft posting berdasarkan dialog. Evidence: "
                        + ", ".join(posting.get("evidence_segment_ids", []))
                    )
                    revision = stable_hash(posting)[:12]
                    widget_prefix = f"editorial:{project}:{clip.clip_id}:{revision}"
                    with st.form(f"editorial_review:{project}:{clip.clip_id}"):
                        posting_title = st.text_input(
                            "Judul klip (Indonesia)", value=posting["title_id"], key=widget_prefix + ":title"
                        )
                        posting_caption = st.text_area(
                            "Caption posting (Indonesia)",
                            value=posting["caption_id"],
                            key=widget_prefix + ":caption",
                        )
                        posting_essence = st.text_area(
                            "Inti cerita klip",
                            value=posting["essence_id"],
                            key=widget_prefix + ":essence",
                        )
                        save_posting = st.form_submit_button("Simpan koreksi judul/caption")
                    if save_posting:
                        try:
                            save_editorial_review(
                                project,
                                clip.clip_id,
                                posting_title,
                                posting_caption,
                                posting_essence,
                            )
                            st.success(
                                "Koreksi posting tersimpan terpisah dan berlaku untuk semua mode subtitle."
                            )
                            st.rerun()
                        except Exception as error:
                            report_error(error)
                else:
                    st.info("Generate judul/caption untuk memperjelas siapa, kejadian, dan inti klip.")
                preview_key = f"preview:{project}:{clip.clip_id}:{saved.get('start_s', clip.start_s)}:{saved.get('end_s', clip.end_s)}"
                if st.button("Siapkan preview klip", key=f"prepare:{preview_key}"):
                    prepared = run_action(
                        lambda: preview_clip(
                            project,
                            clip.clip_id,
                            saved.get("start_s", clip.start_s),
                            saved.get("end_s", clip.end_s),
                        ),
                        "Menyiapkan preview terbatas",
                    )
                    if prepared:
                        st.session_state[preview_key] = str(prepared)
                if st.session_state.get(preview_key):
                    show_local_video(st.session_state[preview_key])
                else:
                    st.info(
                        "Siapkan preview klip untuk meninjau batas; sumber besar tidak dimuat penuh ke browser."
                    )
                segments = transcript.segments
                ids = [s.segment_id for s in segments]
                with st.form(f"review_{clip.clip_id}_{selected_mode}"):
                    saved_start = next(
                        (
                            s.segment_id
                            for s in segments
                            if abs(s.start_s - saved.get("start_s", clip.start_s)) < 0.001
                        ),
                        clip.start_segment_id,
                    )
                    saved_end = next(
                        (
                            s.segment_id
                            for s in segments
                            if abs(s.end_s - saved.get("end_s", clip.end_s)) < 0.001
                        ),
                        clip.end_segment_id,
                    )
                    start_id = st.selectbox(
                        "Segmen awal (snap ke awal ujaran)", ids, index=ids.index(saved_start)
                    )
                    end_id = st.selectbox(
                        "Segmen akhir (snap ke akhir ujaran)", ids, index=ids.index(saved_end)
                    )
                    edited_texts = (
                        review.get("translation_edits", {})
                        .get(selected_mode, {})
                        .get(clip.clip_id, saved.get("translations", {}))
                    )
                    rows = [
                        {
                            "segment_id": s.segment_id,
                            "start_s": s.start_s,
                            "end_s": s.end_s,
                            "text_ja": review.get("transcript", {}).get(s.segment_id, s.text_ja),
                            "text_en": edited_texts.get(s.segment_id, texts.get(s.segment_id, "")),
                            "review_flags": ", ".join(s.review_flags),
                        }
                        for s in segments
                        if s.start_s < saved.get("end_s", clip.end_s)
                        and s.end_s > saved.get("start_s", clip.start_s)
                    ]
                    edited = st.data_editor(
                        pd.DataFrame(rows),
                        hide_index=True,
                        disabled=["segment_id", "start_s", "end_s", "review_flags"],
                        width="stretch",
                    )
                    save = st.form_submit_button("Simpan koreksi manusia terpisah")
                if save:
                    en = {
                        r["segment_id"]: r["text_en"]
                        for r in edited.to_dict("records")
                        if r["text_en"].strip()
                    }
                    ja = {r["segment_id"]: r["text_ja"] for r in edited.to_dict("records")}
                    save_review(project, clip.clip_id, start_id, end_id, en, ja, mode=selected_mode)
                    st.success("Koreksi tersimpan di review.json; draft otomatis tetap tersedia.")
                if translations:
                    needs_review = [
                        t.model_dump()
                        for t in translations.translations
                        if t.uncertainty_note and t.segment_id in clip.segment_ids
                    ]
                    if needs_review:
                        st.warning("Terjemahan memiliki catatan ketidakpastian")
                        st.dataframe(pd.DataFrame(needs_review), hide_index=True)
            glossary_path = local_path(st.session_state.get("input", {}).get("glossary") or "")
            full_video = st.checkbox("Subtitle seluruh video (bertahap dan bisa resume)")
            if st.button("Terjemahkan / lengkapi segmen pada batas edit"):
                run_action(
                    lambda: translate_project(
                        project, mode=selected_mode, glossary=glossary_path, all_segments=full_video
                    ),
                    "Menerjemahkan target",
                )
            if st.button("Ekspor MP4, SRT, ASS & metadata"):
                result = run_action(lambda: export_project(project, mode=selected_mode), "Merender ekspor")
                if result is not None:
                    st.success(f"{len(result)} klip diekspor")
            for folder in [
                project / "exports_reviewed" / selected_mode,
                project / "exports" / selected_mode,
                project / "full_video" / selected_mode,
            ]:
                for quality in folder.glob("**/quality_report.json"):
                    with st.expander(str(quality.parent.relative_to(project))):
                        st.json(read_json(quality))
                        subbed = quality.parent / "clip_subbed.mp4"
                        if subbed.exists():
                            show_local_video(subbed)
                        for name in (
                            "clip.mp4",
                            "clip_subbed.mp4",
                            "subtitles.en.srt",
                            "subtitles.en.ass",
                            "subtitles.ja.srt",
                            "metadata.json",
                            "quality_report.json",
                            "title.txt",
                            "caption.txt",
                            "editorial.json",
                            "posting.md",
                        ):
                            path = quality.parent / name
                            if path.exists() and path.stat().st_size < 200 * 1024**2:
                                with path.open("rb") as handle:
                                    st.download_button(
                                        name, handle, file_name=f"{quality.parent.name}_{name}", key=str(path)
                                    )
        except Exception as error:
            report_error(error)

with research_tab:
    st.write(
        "Eksperimen memakai klip yang dibekukan satu kali. M0/M1/M2 berbagi ASR, model, decoding, target, timing, dan formatter. Fixture sintetis ditolak."
    )
    manifest_text = st.text_input(
        "Path manifest penelitian", value=str(ROOT / "data" / "manifests" / "manifest.template.csv")
    )
    config_text = st.text_input("Konfigurasi research", value=str(ROOT / "configs" / "research.yaml"))
    glossary_text = st.text_input("Glossary terkurasi yang sudah dibekukan")
    if st.button("Jalankan M0/M1/M2"):
        from vtubeclip.experiment import run_experiment

        result = run_action(
            lambda: run_experiment(
                local_path(manifest_text),
                load_config(local_path(config_text)),
                glossary=local_path(glossary_text),
            ),
            "Menjalankan eksperimen",
        )
        if result:
            st.session_state["experiment"] = str(result)
    experiment_text = st.text_input("Path hasil eksperimen", value=st.session_state.get("experiment", ""))
    references_text = st.text_input("CSV referensi manusia (opsional)")
    ratings_text = st.text_input("CSV penilaian manusia (opsional)")
    if st.button("Evaluasi hasil tersedia"):
        from vtubeclip.evaluation import evaluate_experiment

        result = run_action(
            lambda: evaluate_experiment(
                local_path(experiment_text),
                references=local_path(references_text),
                ratings=local_path(ratings_text),
            ),
            "Menghitung metrik nyata",
        )
        if result:
            st.json(result)
    experiment = local_path(experiment_text)
    if experiment and experiment.is_dir():
        for filename in (
            "system_outputs.csv",
            "metrics.csv",
            "runtime.csv",
            "error_cases.csv",
            "paired_comparisons.csv",
            "manifest.csv",
            "clip_manifest.csv",
        ):
            path = experiment / filename
            if path.exists():
                with st.expander(filename, expanded=filename == "metrics.csv"):
                    try:
                        st.dataframe(pd.read_csv(path, keep_default_na=False), hide_index=True)
                    except pd.errors.EmptyDataError:
                        st.info("Belum ada baris hasil")
        for picture in experiment.glob("**/*.png"):
            st.image(str(picture), caption=picture.stem)
        st.caption(
            "Referensi dan penilaian yang belum diisi tetap NOT_EVALUATED/N/A. Skor tidak diisi otomatis."
        )
