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


def embed_segments(audio: np.ndarray, segments: list[Segment], embedder: SpeakerEmbedder,
                   on_progress=None) -> dict[int, np.ndarray]:
    """on_progress(fraction) is called every 20 segments: a long class takes minutes here, and a page that hears
    nothing that long was reset on the host before its report arrived."""
    out: dict[int, np.ndarray] = {}
    for i, s in enumerate(segments):
        if on_progress and i % 20 == 0:
            on_progress(i / max(len(segments), 1))
        if s.duration < MIN_EMBED_S:
            continue
        mid, half = (s.start + s.end) / 2, min(s.duration, MAX_EMBED_S) / 2
        chunk = audio[max(0, int((mid - half) * SR)): int((mid + half) * SR)]
        if len(chunk) >= int(MIN_EMBED_S * SR * 0.9):
            out[i] = embedder.embed(chunk)
    return out


def _otsu(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted Otsu cut on 1-D similarities. Returns (threshold, gap between the two group means)."""
    best, thr, gap = -1.0, float(np.median(x)), 0.0
    for t in np.linspace(float(x.min()), float(x.max()), 200)[1:-1]:
        lo = x < t
        wl, wh = float(w[lo].sum()), float(w[~lo].sum())
        if wl == 0 or wh == 0:
            continue
        ml, mh = np.average(x[lo], weights=w[lo]), np.average(x[~lo], weights=w[~lo])
        v = wl * wh * (mh - ml) ** 2
        if v > best:
            best, thr, gap = v, float(t), float(mh - ml)
    return thr, gap


def assign_roles(segments: list[Segment], embeddings: dict[int, np.ndarray],
                 cluster_threshold: float = 0.5, min_gap: float = 0.15) -> None:
    """Label segments teacher / child / media / unknown.

    1. Cluster the voices; the cluster with the most speech seeds the teacher's voice.
    2. Other voices speaking in long unbroken runs are a played video (media).
    3. Each segment's similarity to the teacher's voice is split into two groups with a cut chosen per class
       (Otsu), re-estimating the teacher voice twice. If the two groups are not clearly apart (gap < min_gap),
       there is effectively one voice and everything is teacher.
    Validated against Zoom speaker labels in scripts/validate_speakers.py (docs/speaker-validation.md)."""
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
    media = _media_clusters(segments, idx, labels, teacher)
    keep = np.array([lab not in media for lab in labels])
    w = np.array([segments[i].duration for i in idx])
    centroid = X[labels == teacher].mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-12
    thr, gap = -1.0, 0.0
    for step in range(3):                   # refine the teacher voice; judge separation only on the final split
        sims = X @ centroid
        thr, gap = _otsu(sims[keep], w[keep]) if keep.sum() >= 2 else (-1.0, 0.0)
        m = (sims >= thr) & keep
        if step == 2 or not m.any():
            break
        centroid = (X[m] * w[m, None]).sum(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-12
    if gap < min_gap:
        thr = -1.0                          # one voice: everything that isn't media is the teacher
    for i, lab, sim in zip(idx, labels, sims):
        segments[i].role = "media" if lab in media else ("teacher" if sim >= thr else "child")


MEDIA_MIN_S = 60.0       # a played video has at least a minute of one other voice ...
MEDIA_RUN_P90_S = 30.0   # ... speaking in long unbroken runs (samples: media 48-79 s; children <= 9 s; teacher bits <= 13 s)


def _media_clusters(segments: list[Segment], idx: list[int], labels, teacher) -> set:
    """Non-teacher voices that talk in long runs without anyone else in between: video narration, not children."""
    order = sorted(range(len(idx)), key=lambda k: segments[idx[k]].start)
    runs: dict = defaultdict(list)
    cur, run = None, 0.0
    for k in order:
        lab, d = labels[k], segments[idx[k]].duration
        if lab == cur:
            run += d
        else:
            if cur is not None:
                runs[cur].append(run)
            cur, run = lab, d
    if cur is not None:
        runs[cur].append(run)
    return {lab for lab, rs in runs.items()
            if lab != teacher and sum(rs) >= MEDIA_MIN_S and float(np.percentile(rs, 90)) >= MEDIA_RUN_P90_S}
