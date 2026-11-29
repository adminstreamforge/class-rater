"""Turn transcript + frames + audio into the 23 rubric signals, each with evidence."""
from __future__ import annotations

import numpy as np

from . import prosody
from .semantic import SemanticMatcher
from .textsig import hits, lesson_start_min, names_addressed, quote
from .types import Evidence, FrameInfo, Segment, Signal, Transcript, fmt_ts

SIGNAL_NAMES = ("open_greeting", "open_child_turns", "open_rapport", "lesson_start_min",
                "turn_switches_pm", "child_talk_share", "names_addressed", "questions_pm", "answered_q_rate", "child_spread",
                "praise_pm", "pitch_var_st", "loudness_var_db", "teacher_wpm",
                "homework", "close_recap", "close_goodbye",
                "teacher_face_pct", "camera_off_pct", "face_luma", "face_sharpness", "dead_air_pct", "audio_clip_pct")
OPEN_S, RAPPORT_S, RECAP_S, BYE_S, HOMEWORK_S = 360.0, 480.0, 600.0, 300.0, 900.0
SPEECH = ("teacher", "child", "unknown")      # phrase signals: whoever said it (voice split is approximate), not media
DEAD_AIR_S = 20.0
ANSWER_WITHIN_S = 8.0


def turns(segments: list[Segment], gap_s: float = 1.5) -> list[Segment]:
    """Merge consecutive same-speaker segments (teacher/child only) into turns."""
    out: list[Segment] = []
    for s in sorted((s for s in segments if s.role in ("teacher", "child")), key=lambda s: s.start):
        if out and out[-1].role == s.role and s.start - out[-1].end <= gap_s:
            out[-1] = Segment(out[-1].start, s.end, f"{out[-1].text} {s.text}", s.role)
        else:
            out.append(Segment(s.start, s.end, s.text, s.role))
    return out


def _ev(found, n: int = 3) -> list[Evidence]:
    return [e for _, e in found[:n]]


def compute_signals(tr: Transcript, frames: list[FrameInfo], audio: np.ndarray,
                    semantic: SemanticMatcher | None = None) -> dict[str, Signal]:
    segs = sorted(tr.segments, key=lambda s: s.start)
    cov_min = max(tr.covered_s / 60.0, 1e-9)
    v: dict[str, Signal] = {n: Signal(n, None) for n in SIGNAL_NAMES}
    v["audio_clip_pct"] = Signal("audio_clip_pct", prosody.clip_fraction(audio) if len(audio) else None)
    _presence(v, frames, segs)
    if not segs:
        if len(audio) and tr.covered_s > 0:      # audio but nobody speaking is all dead air
            v["dead_air_pct"] = Signal("dead_air_pct", 1.0, [Evidence(None, "no speech found in the audio")])
        return v
    t0, t_end = segs[0].start, segs[-1].end
    teacher = [s for s in segs if s.role == "teacher"]
    tn = turns(segs)

    def sem(kind: str, a: float | None = None, b: float | None = None) -> set[int]:
        return semantic.match_indices(segs, kind, t_from=a, t_to=b) if semantic else set()

    # Opening & rapport
    g = hits(segs, "greeting", roles=SPEECH, t_from=t0, t_to=t0 + OPEN_S)
    v["open_greeting"] = Signal("open_greeting", float(len(g)), _ev(g))
    oc = [t for t in tn if t.role == "child" and t0 <= t.start <= t0 + OPEN_S]
    v["open_child_turns"] = Signal("open_child_turns", float(len(oc)), [Evidence(t.start, quote(t.text, 40)) for t in oc[:2]])
    r = hits(segs, "rapport", roles=SPEECH, t_from=t0, t_to=t0 + RAPPORT_S, extra=sem("rapport", t0, t0 + RAPPORT_S))
    v["open_rapport"] = Signal("open_rapport", float(len(r)), _ev(r))
    ls, ls_ev = lesson_start_min(segs, t0)
    v["lesson_start_min"] = Signal("lesson_start_min", ls, ls_ev)

    # Individual attention & interaction (needs the voice split)
    if teacher and any(t.role == "child" for t in tn):
        switches = sum(1 for a, b in zip(tn, tn[1:]) if a.role != b.role)
        v["turn_switches_pm"] = Signal("turn_switches_pm", switches / cov_min)
        td = sum(s.duration for s in teacher)
        cd = sum(s.duration for s in segs if s.role == "child")
        v["child_talk_share"] = Signal("child_talk_share", cd / max(td + cd, 1e-9))
        qs = [k for k, t in enumerate(tn) if t.role == "teacher" and "?" in t.text]
        if len(qs) >= 3:
            ans = [k for k in qs if k + 1 < len(tn) and tn[k + 1].role == "child"
                   and tn[k + 1].start - tn[k].end <= ANSWER_WITHIN_S]
            v["answered_q_rate"] = Signal("answered_q_rate", len(ans) / len(qs),
                                          [Evidence(tn[k].start, f"{quote(tn[k].text, 40)} → {quote(tn[k + 1].text, 25)}")
                                           for k in ans[:2]])
        blocks = {int(s.start // 300) for s in segs}
        child_blocks = {int(t.start // 300) for t in tn if t.role == "child"}
        v["child_spread"] = Signal("child_spread", len(child_blocks & blocks) / max(len(blocks), 1))

    if teacher:
        n, ev = names_addressed(segs)
        v["names_addressed"] = Signal("names_addressed", float(n), ev[:4])
        q = [s for s in teacher if "?" in s.text]
        v["questions_pm"] = Signal("questions_pm", len(q) / cov_min, [Evidence(s.start, quote(s.text)) for s in q[:2]])
        # Warmth & energy
        p = hits(segs, "praise", roles=SPEECH)
        v["praise_pm"] = Signal("praise_pm", len(p) / cov_min, _ev(p, 2))
        words = sum(len(s.text.split()) for s in teacher)
        tmin = sum(s.duration for s in teacher) / 60.0
        v["teacher_wpm"] = Signal("teacher_wpm", words / tmin if tmin > 0.5 else None)
        v["pitch_var_st"] = Signal("pitch_var_st", prosody.pitch_var_st(audio, segs))
        v["loudness_var_db"] = Signal("loudness_var_db", prosody.loudness_var_db(audio, segs))
        # Closing & homework
        # Phrase-only: the embedding model scores in-class "let us solve a puzzle" above real homework lines.
        # Only the last 15 minutes: "did you do the homework?" at the start is review, not setting homework.
        hw = hits(segs, "homework", roles=SPEECH, t_from=t_end - HOMEWORK_S)
        v["homework"] = Signal("homework", float(len(hw)), _ev(hw))
        rc = hits(segs, "recap", roles=SPEECH, t_from=t_end - RECAP_S)
        v["close_recap"] = Signal("close_recap", float(len(rc)), _ev(rc, 2))
        gb = hits(segs, "goodbye", roles=SPEECH, t_from=t_end - BYE_S)
        v["close_goodbye"] = Signal("close_goodbye", float(len(gb)), _ev(gb, 2))

    v["dead_air_pct"] = _dead_air(tr, segs)
    return v


def _dead_air(tr: Transcript, segs: list[Segment]) -> Signal:
    gaps: list[tuple[float, float]] = []
    for a, b in tr.covered:
        cursor = a
        for s in (s for s in segs if a <= s.start <= b):
            if s.start - cursor > DEAD_AIR_S:
                gaps.append((cursor, s.start - cursor))
            cursor = max(cursor, s.end)
        if b - cursor > DEAD_AIR_S:
            gaps.append((cursor, b - cursor))
    dead = sum(g for _, g in gaps)
    gaps.sort(key=lambda g: -g[1])
    return Signal("dead_air_pct", dead / max(tr.covered_s, 1e-9),
                  [Evidence(t, f"{g:.0f} s of silence") for t, g in gaps[:2]])


def _presence(v: dict[str, Signal], frames: list[FrameInfo], segs: list[Segment]) -> None:
    if not frames:
        return
    spans = [(s.start - 1.0, s.end + 1.0) for s in segs if s.role == "teacher"]
    during = [f for f in frames if any(a <= f.t <= b for a, b in spans)] if spans else []
    pool = during if len(during) >= 10 else frames
    v["teacher_face_pct"] = Signal("teacher_face_pct", sum(f.face_full or f.face_thumb for f in pool) / len(pool))
    runs: list[tuple[float, float]] = []
    start = prev = None
    for f in frames:
        if f.kind == "camera_off":
            start = f.t if start is None else start
            prev = f.t
        elif start is not None:
            runs.append((start, prev))
            start = None
    if start is not None:
        runs.append((start, prev))
    runs.sort(key=lambda r: r[0] - r[1])
    off = sum(f.kind == "camera_off" for f in frames)
    v["camera_off_pct"] = Signal("camera_off_pct", off / len(frames),
                                 [Evidence(a, f"camera-off until {fmt_ts(b)}" if b > a else "camera-off") for a, b in runs[:2]])
    lum = [f.face_luma for f in frames if f.face_luma is not None]
    shp = [f.face_sharpness for f in frames if f.face_sharpness is not None]
    v["face_luma"] = Signal("face_luma", float(np.median(lum)) if len(lum) >= 3 else None)
    v["face_sharpness"] = Signal("face_sharpness", float(np.median(shp)) if len(shp) >= 3 else None)
