"""Download every model once and prove each runs on the mock class. Prints timings only."""
import subprocess, sys, tempfile, time, wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "mock" / "mock_class.mp4"


def load_audio(mp4: Path) -> np.ndarray:
    wav = Path(tempfile.mkdtemp()) / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def main() -> None:
    audio = load_audio(MOCK)
    t = time.time()
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
    _, info0 = m.transcribe(audio, vad_filter=True, language=None, language_detection_segments=3)
    segs, info = m.transcribe(audio, vad_filter=True, word_timestamps=True, beam_size=1)
    segs = list(segs)
    print(f"whisper: detect={info0.language} lang={info.language} p={info.language_probability:.2f} segs={len(segs)} "
          f"words={sum(len(s.words or []) for s in segs)} {time.time()-t:.1f}s")

    t = time.time()
    import sherpa_onnx
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("csukuangfj/speaker-embedding-models", "wespeaker_en_voxceleb_resnet34_LM.onnx")
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=p, num_threads=2, debug=False, provider="cpu")
    assert cfg.validate(), "speaker config invalid"
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    st = ex.create_stream(); st.accept_waveform(sample_rate=16000, waveform=audio[: 16000 * 3]); st.input_finished()
    emb = np.array(ex.compute(st))
    print(f"speaker: dim={emb.shape[0]} {time.time()-t:.1f}s")

    t = time.time()
    import cv2
    yp = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    det = cv2.FaceDetectorYN.create(yp, "", (320, 320), 0.6, 0.3, 5000)
    img = np.zeros((540, 960, 3), np.uint8); det.setInputSize((960, 540)); _, faces = det.detect(img)
    print(f"yunet: cv2={cv2.__version__} faces_on_black={0 if faces is None else len(faces)} {time.time()-t:.1f}s")

    t = time.time()
    from fastembed import TextEmbedding
    te = TextEmbedding("BAAI/bge-small-en-v1.5")
    v = np.array(list(te.embed(["how was your day", "for homework solve these puzzles"])))
    print(f"fastembed: shape={v.shape} {time.time()-t:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
