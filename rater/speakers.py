"""Who is speaking: the dominant voice is the teacher; long other-voice clusters are media."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .media import SR
from .types import Segment

MIN_EMBED_S = 0.5
MAX_EMBED_S = 6.0
MIN_EMBEDDINGS = 3
SPEAKER_REPO = "csukuangfj/speaker-embedding-models"


def speaker_model_path(name: str = "wespeaker_en_voxceleb_resnet34_LM.onnx") -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(SPEAKER_REPO, name)


class SpeakerEmbedder:
    def __init__(self, model_path: str, threads: int = 2):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=threads, debug=False, provider="cpu")
        if not cfg.validate():
            raise ValueError(f"Invalid speaker model: {model_path}")
        self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        st = self._ex.create_stream()
        st.accept_waveform(sample_rate=SR, waveform=np.ascontiguousarray(samples, dtype=np.float32))
        st.input_finished()
        return np.asarray(self._ex.compute(st), dtype=np.float32)


def embed_segments(audio: np.ndarray, segments: list[Segment], embedder: SpeakerEmbedder) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for i, s in enumerate(segments):
        if s.duration < MIN_EMBED_S:
            continue
        mid, half = (s.start + s.end) / 2, min(s.duration, MAX_EMBED_S) / 2
        chunk = audio[max(0, int((mid - half) * SR)): int((mid + half) * SR)]
        if len(chunk) >= int(MIN_EMBED_S * SR * 0.9):
            out[i] = embedder.embed(chunk)
    return out


def assign_roles(segments: list[Segment], embeddings: dict[int, np.ndarray],
                 teacher_sim: float = 0.7, cluster_threshold: float = 0.45) -> None:
    """Cluster voices; the cluster with the most speech is the teacher. A segment outside that cluster
    still counts as teacher when it is very close to the teacher's average voice (rescues short, noisy
    snippets). Thresholds are tuned against the Zoom speaker labels (scripts/validate_speakers.py)."""
    for s in segments:
        s.role = "unknown"
    idx = sorted(embeddings)
    if len(idx) < MIN_EMBEDDINGS:
        return
    from sklearn.cluster import AgglomerativeClustering

    X = np.stack([embeddings[i] for i in idx]).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=cluster_threshold).fit_predict(X)
    dur: dict[int, float] = defaultdict(float)
    for i, lab in zip(idx, labels):
        dur[lab] += segments[i].duration
    teacher = max(dur, key=dur.get)
    centroid = X[labels == teacher].mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    sims = X @ centroid
    media = set()
    for lab in set(labels) - {teacher}:
        d = [segments[i].duration for i, l2 in zip(idx, labels) if l2 == lab]
        if sum(d) >= 60 and float(np.median(d)) >= 4.0:
            media.add(lab)
    for i, lab, sim in zip(idx, labels, sims):
        segments[i].role = "teacher" if lab == teacher or sim >= teacher_sim else ("media" if lab in media else "child")
