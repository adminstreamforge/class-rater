import numpy as np
import pytest

from rater.media import MediaError, extract_audio, extract_frames, load_wav, probe


def test_probe_reads_duration_and_audio(synth_video, silent_video):
    info = probe(synth_video)
    assert 19.5 < info.duration_s < 20.5 and info.width == 640 and info.has_audio
    assert probe(silent_video).has_audio is False


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "x.mp4"; bad.write_text("not a video")
    with pytest.raises(MediaError):
        probe(bad)


def test_extract_audio_is_16k_mono(synth_video, tmp_path):
    a = load_wav(extract_audio(synth_video, tmp_path / "a.wav"))
    assert a.dtype == np.float32 and 19.0 < len(a) / 16000 < 20.5 and np.abs(a).max() > 0.05


def test_extract_frames_thins_keyframes(synth_video, tmp_path):
    frames = extract_frames(synth_video, tmp_path / "f", every_s=6.0, width=320)
    ts = [f.t for f in frames]
    assert 3 <= len(frames) <= 4
    assert all(b - a >= 5.9 for a, b in zip(ts, ts[1:]))


def test_extract_frames_caps_count(synth_video, tmp_path):
    assert len(extract_frames(synth_video, tmp_path / "g", every_s=0.1, width=160, max_frames=5)) == 5
