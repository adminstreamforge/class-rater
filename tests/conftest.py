import subprocess
from pathlib import Path

import pytest


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory) -> Path:
    """20 s test pattern with a 440 Hz tone, keyframe every 2 s."""
    p = tmp_path_factory.mktemp("media") / "synth.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "20", "-c:v", "libx264", "-g", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return p


@pytest.fixture(scope="session")
def silent_video(tmp_path_factory) -> Path:
    """10 s video with no audio stream at all."""
    p = tmp_path_factory.mktemp("media") / "noaudio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "10", "-c:v", "libx264", "-g", "10",
            "-pix_fmt", "yuv420p", "-an", str(p))
    return p
