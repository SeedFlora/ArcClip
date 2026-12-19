"""SYNTHETIC timeline smoke tests; not Japanese ASR or research evidence."""

import json
import re
import subprocess
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from vtubeclip import media


def test_probe_rejects_no_audio_without_ffmpeg(monkeypatch, tmp_path):
    source = tmp_path / "SYNTHETIC.mp4"
    source.write_bytes(b"SYNTHETIC")
    monkeypatch.setattr(media, "executable", lambda _: "SYNTHETIC_ffprobe")
    monkeypatch.setattr(
        media,
        "run_command",
        lambda *a, **k: SimpleNamespace(stdout=json.dumps({"streams": [{"codec_type": "video"}]})),
    )
    with pytest.raises(media.MediaError, match="tidak memiliki audio"):
        media.probe_media(source)


def test_media_guard_rejects_source_overwrite(tmp_path):
    source = tmp_path / "SYNTHETIC.mp4"
    source.write_bytes(b"SYNTHETIC")
    with pytest.raises(media.MediaError, match="unchanged"):
        media.extract_audio(source, source, end_s=1)
    with pytest.raises(media.MediaError, match="unchanged"):
        media.render_clip(source, source, 0, 1)
    with pytest.raises(media.MediaError, match="unchanged"):
        media.render_youtube_variant(source, tmp_path / "captions.ass", source, preset="shorts")
    with pytest.raises(media.MediaError, match="Unknown"):
        media.render_youtube_variant(
            source, tmp_path / "captions.ass", tmp_path / "out.mp4", preset="invented"
        )


@pytest.mark.media
def test_nonzero_timestamp_unicode_clip_sync_and_no_audio(tmp_path):
    source = tmp_path / "SYNTHETIC テスト clip's.mkv"
    ffmpeg = media.executable("ffmpeg")
    # An audio pulse and a white video frame occur at exactly source 1.0–1.2s.
    media.run_command(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=25:d=4",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=if(between(t\,1\,1.2)\,0.6*sin(2*PI*440*t)\,0):s=16000:d=4",
            "-vf",
            "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,1,1.2)'",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-output_ts_offset",
            "5",
            str(source),
        ]
    )
    info = media.probe_media(source)
    assert info["source_offset_s"] == pytest.approx(5, abs=0.05)
    assert info["duration_s"] == pytest.approx(4, abs=0.05)
    audio = media.extract_audio(source, tmp_path / "asr.wav", source_offset_s=5, end_s=4)
    with wave.open(str(audio), "rb") as handle:
        signal = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        assert handle.getnchannels() == 1 and handle.getframerate() == 16000
        assert handle.getnframes() / 16000 == pytest.approx(4, abs=0.01)
    assert np.max(np.abs(signal[:16000])) < 100
    assert np.max(np.abs(signal[16000:19000])) > 1000
    output = media.render_clip(source, tmp_path / "render テスト's.mp4", 0.5, 2.5, source_offset_s=5)
    assert media.verify_media(output, 2)["duration_s"] == pytest.approx(2, abs=0.1)
    preview = media.render_clip(source, tmp_path / "preview.mp4", 0.5, 2.5, preview=True)
    preview_info = media.verify_media(preview, 2)
    assert preview_info["frame_rate"] == pytest.approx(30)
    assert preview_info["width"] == 160  # Preview does not upscale smaller sources.
    clipped_audio = media.extract_audio(output, tmp_path / "clipped.wav", end_s=2)
    with wave.open(str(clipped_audio), "rb") as handle:
        signal = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    assert np.max(np.abs(signal[: int(0.4 * 16000)])) < 100
    assert np.max(np.abs(signal[int(0.55 * 16000) : int(0.65 * 16000)])) > 1000
    frames = []
    for time_s in (0.3, 0.6):
        result = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-ss",
                str(time_s),
                "-i",
                str(output),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
            shell=False,
        )
        frames.append(np.frombuffer(result.stdout, dtype=np.uint8).mean())
    assert frames[0] < 5 and frames[1] > 240
    no_audio = tmp_path / "SYNTHETIC silent.mp4"
    media.run_command(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=s=160x90:d=1",
            "-an",
            "-c:v",
            "libx264",
            str(no_audio),
        ]
    )
    with pytest.raises(media.MediaError, match="tidak memiliki audio"):
        media.probe_media(no_audio)


@pytest.mark.media
def test_shorter_audio_is_padded_to_video_duration(tmp_path):
    source = tmp_path / "SYNTHETIC short audio.mkv"
    media.run_command(
        [
            media.executable("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=s=160x90:r=25:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1:sample_rate=16000",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(source),
        ]
    )
    output = media.extract_audio(source, tmp_path / "padded.wav", end_s=3)
    with wave.open(str(output), "rb") as handle:
        assert handle.getnframes() / 16000 == pytest.approx(3, abs=0.01)
        data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    assert np.max(np.abs(data[32000:])) == 0


@pytest.mark.media
def test_youtube_native_canvases_preserve_60fps_audio_and_foreground_edges(tmp_path):
    from vtubeclip.cache import file_sha256
    from vtubeclip.config import SubtitleConfig
    from vtubeclip.subtitles import SubtitleBundle, SubtitleCue, write_creator_ass

    source = tmp_path / "SYNTHETIC creator's source.mp4"
    media.run_command(
        [
            media.executable("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=60:d=0.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.8",
            "-vf",
            "drawbox=x=0:y=0:w=40:h=ih:color=red:t=fill,drawbox=x=280:y=0:w=40:h=ih:color=green:t=fill",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ]
    )
    original_hash = file_sha256(source)
    bundle = SubtitleBundle(
        [SubtitleCue("synthetic.en.1", "synthetic", 0, 0.8, "Synthetic creator captions", 0, 0.8)], [], {}
    )
    for preset, width, height, font, margin in (
        ("landscape", 1920, 1080, 60, 75),
        ("shorts", 1080, 1920, 72, 320),
    ):
        ass = write_creator_ass(
            bundle,
            tmp_path / f"{preset}.ass",
            SubtitleConfig(font_size=font, margin_v=margin),
            width=width,
            height=height,
        )
        output = media.render_youtube_variant(source, ass, tmp_path / f"{preset}.mp4", preset=preset)
        info = media.verify_media(output, 0.8)
        assert (info["width"], info["height"]) == (width, height)
        assert info["frame_rate"] == pytest.approx(60)
        assert {s["codec_name"] for s in info["streams"]} == {"h264", "aac"}
        assert next(s for s in info["streams"] if s["codec_type"] == "video")["pix_fmt"] == "yuv420p"
        content = output.read_bytes()
        assert content.index(b"moov") < content.index(b"mdat")
        decoded = subprocess.run(
            [
                media.executable("ffmpeg"),
                "-v",
                "error",
                "-ss",
                "0.2",
                "-i",
                str(output),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
            shell=False,
        )
        pixels = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(height, width, 3)
        # Colored source edges survive on the sharp foreground in both presets.
        y = height // 2
        left = pixels[y, 50].astype(int)
        right = pixels[y, width - 50].astype(int)
        assert left[0] > 180 and left[1] < 50 and left[2] < 50
        assert right[1] > 80 and right[0] < 50 and right[2] < 50
        assert file_sha256(source) == original_hash


def _decoded_video(path):
    result = subprocess.run(
        [
            media.executable("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
        shell=False,
    )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, 90, 160)


def _decoded_audio(path):
    result = subprocess.run(
        [
            media.executable("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-",
        ],
        capture_output=True,
        check=True,
        shell=False,
    )
    return np.frombuffer(result.stdout, dtype="<i2")


@pytest.mark.media
@pytest.mark.parametrize("container,audio_codec", [("mkv", "pcm_s16le"), ("mp4", "aac")])
@pytest.mark.parametrize("origin", [0, 5])
@pytest.mark.parametrize("start,end", [(0.375, 3.125), (10.375, 13.125)])
def test_input_seek_matches_full_decode_for_fractional_late_cuts_and_delayed_audio(
    tmp_path,
    monkeypatch,
    origin,
    start,
    end,
    container,
    audio_codec,
):
    from vtubeclip.cache import file_sha256

    source = tmp_path / f"SYNTHETIC delayed origin{origin}.{container}"
    # Every third second has a short white flash and an audio pulse. The
    # selected second audio track starts 0.7s later; the first track is silent.
    media.run_command(
        [
            media.executable("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=25:d=16",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=mono:d=16",
            "-itsoffset",
            "0.7",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=0.01*sin(2*PI*220*t)+if(lt(mod(t+0.7\,3)\,0.2)\,0.6*sin(2*PI*440*t)\,0):s=48000:d=15.3",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-vf",
            "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='lt(mod(t,3),0.2)'",
            "-c:v",
            "libx264",
            "-g",
            "50",
            "-keyint_min",
            "50",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            audio_codec,
            "-output_ts_offset",
            str(origin),
            str(source),
        ]
    )
    digest = file_sha256(source)
    info = media.probe_media(source, audio_track=1)
    # AAC encoder priming is up to one 1024-sample packet at 48kHz; normalized
    # video event timing below uses the actual probed container origin.
    assert info["source_offset_s"] == pytest.approx(origin, abs=0.03)
    assert info["audio_start_s"] - info["video_start_s"] == pytest.approx(0.7, abs=0.03)
    actual_run = media.run_command
    decode_counts = {}

    def traced_render(args, **kwargs):
        args = list(args)
        if "-vf" in args and args[-1].endswith(".partial.mp4"):
            label = "reference" if "reference.partial.mp4" in args[-1] else "seek"
            if label == "reference" and "-ss" in args:
                seek_index = args.index("-ss")
                del args[seek_index : seek_index + 2]
            args[args.index("-loglevel") + 1] = "verbose"
            result = actual_run(args, **kwargs)
            counts = re.findall(r"Input stream #0:0.*?(\d+) frames decoded", result.stderr)
            if counts:
                decode_counts[label] = int(counts[-1])
            return result
        return actual_run(args, **kwargs)

    monkeypatch.setattr(media, "run_command", traced_render)
    optimized = media.render_clip(
        source, tmp_path / "seek.mp4", start, end, audio_track=1, source_offset_s=origin
    )
    reference = media.render_clip(
        source, tmp_path / "reference.mp4", start, end, audio_track=1, source_offset_s=origin
    )
    optimized_info = media.verify_media(optimized, end - start)
    reference_info = media.verify_media(reference, end - start)
    assert optimized_info["duration_s"] == pytest.approx(reference_info["duration_s"], abs=0.001)
    fast_frames, reference_frames = _decoded_video(optimized), _decoded_video(reference)
    assert np.array_equal(fast_frames, reference_frames)
    fast_audio, reference_audio = _decoded_audio(optimized), _decoded_audio(reference)
    assert fast_audio.shape == reference_audio.shape
    assert np.array_equal(fast_audio, reference_audio)
    # A pulse survives with the chosen delayed track and matches the flash's
    # normalized source event at 3s (early cut) or 12s (late cut).
    onset = np.flatnonzero(np.abs(fast_audio.astype(np.int32)) > 1000)[0] / 48000
    event_s = (3 if start < 1 else 12) + info["video_start_s"] - info["source_offset_s"] - start
    assert onset == pytest.approx(event_s, abs=0.025)
    white_frames = np.flatnonzero(fast_frames.mean(axis=(1, 2)) > 240)
    assert white_frames[0] / 25 == pytest.approx(event_s, abs=0.05)
    if start > 10:
        assert set(decode_counts) == {"seek", "reference"}
        assert decode_counts["seek"] <= decode_counts["reference"] - 100
    assert file_sha256(source) == digest
