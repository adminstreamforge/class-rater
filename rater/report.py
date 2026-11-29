"""Turn an Assessment into readable, evidence-backed output (HTML for the app, JSON for download)."""
from __future__ import annotations

import html
import math
from dataclasses import asdict

from .rubric import CRITERIA, Assessment
from .types import FrameInfo, Segment, Signal, fmt_ts

DESCRIBE = {
    "open_greeting": "{v:.0f} greeting(s) in the first 6 minutes",
    "open_child_turns": "{v:.0f} child turn(s) in the first 6 minutes",
    "open_rapport": "{v:.0f} rapport or introduction moment(s) before the lesson",
    "lesson_start_min": "chess content started {v:.1f} min into the class",
    "turn_switches_pm": "{v:.1f} teacher↔child turn switches per minute",
    "child_talk_share": "children spoke {p} of the talk time",
    "names_addressed": "{v:.0f} different children called by name",
    "questions_pm": "{v:.1f} questions per minute from the teacher",
    "answered_q_rate": "{p} of the teacher's questions got a child's answer within 8 s",
    "child_spread": "children spoke in {p} of 5-minute stretches",
    "praise_pm": "{v:.2f} specific praise phrases per minute",
    "pitch_var_st": "voice pitch varied by {v:.1f} semitones (liveliness)",
    "loudness_var_db": "voice loudness varied by {v:.1f} dB",
    "teacher_wpm": "teacher spoke at {v:.0f} words per minute",
    "homework": "{v:.0f} homework mention(s)",
    "close_recap": "{v:.0f} recap phrase(s) in the last 10 minutes",
    "close_goodbye": "{v:.0f} goodbye phrase(s) in the last 5 minutes",
    "teacher_face_pct": "teacher's face visible in {p} of frames while teaching",
    "camera_off_pct": "a camera-off tile showed in {p} of frames",
    "face_luma": "face brightness {v:.0f}/255",
    "face_sharpness": "face sharpness score {v:.0f}",
    "dead_air_pct": "{p} of the class was silences longer than 20 s",
    "audio_clip_pct": "{p} of the audio was clipped",
}
ZERO = {"homework": "No homework set at the end of the class",
        "open_greeting": "No greeting heard in the first 6 minutes",
        "open_rapport": "No rapport-building or introductions before the lesson",
        "close_goodbye": "No proper goodbye in the last 5 minutes",
        "close_recap": "No recap of the lesson at the end",
        "names_addressed": "Children were not called on by name"}
TIPS = {
    "open_greeting": "Open with a warm greeting for each child as they join.",
    "open_child_turns": "Get every child talking in the first few minutes before starting the lesson.",
    "open_rapport": "Spend the first minutes on rapport: ask about their day and give new joiners time to introduce themselves.",
    "lesson_start_min": "Don't jump straight into revision: build rapport first.",
    "turn_switches_pm": "Make it a conversation: ask, wait for an answer, respond, and move to the next child.",
    "child_talk_share": "Let the children talk more: have them explain their moves aloud.",
    "names_addressed": "Call on children individually by name so everyone is included.",
    "questions_pm": "Ask more questions during the lesson instead of explaining continuously.",
    "answered_q_rate": "After a question, pause and invite a specific child to answer.",
    "child_spread": "Keep the children involved throughout, not only at the start.",
    "praise_pm": "Praise specific good moves (\"Well done, that fork wins the queen!\").",
    "pitch_var_st": "Use a more energetic, pleasant tone: vary your voice to keep children engaged.",
    "loudness_var_db": "Add energy and emphasis to your voice on key moments.",
    "teacher_wpm": "Keep a lively pace in your explanations.",
    "homework": "Give homework at the end (for example puzzles to solve before the next class).",
    "close_recap": "End with a short recap of what was learned today.",
    "close_goodbye": "Close properly: recap, homework, and a warm goodbye to each child.",
    "teacher_face_pct": "Keep your camera on and your face visible while teaching.",
    "camera_off_pct": "Avoid turning the camera off during the class.",
    "face_luma": "Sit somewhere with more light on your face.",
    "face_sharpness": "Improve video clarity (lighting, camera focus, or a simpler virtual background).",
    "dead_air_pct": "Avoid long silences: talk through what the children are doing.",
    "audio_clip_pct": "Lower the microphone gain: the audio is distorting.",
}
RATING_COLOR = {"Excellent": "#059669", "Good": "#2563eb", "Average": "#d97706", "Poor": "#dc2626",
                "Not rated": "#6b7280"}


def _fmt(name: str, v: float) -> str:
    p = f"{v * 100:.0f}%" if name != "audio_clip_pct" else f"{v * 100:.2f}%"
    return DESCRIBE[name].format(v=v, p=p)


def _line(name: str, sig: Signal, score: float | None) -> str:
    mark = "✅" if score is not None and score >= 2.5 else ("⚠️" if score is not None and score <= 1.5 else "•")
    text = ZERO[name] if sig.value == 0 and name in ZERO else _fmt(name, float(sig.value))
    ev = "; ".join(f"{fmt_ts(e.t)} {e.text}".strip() for e in sig.evidence[:2])
    return f"{mark} {text[0].upper() + text[1:]}" + (f" — {ev}" if ev else "")


def bullets(key: str, signals: dict[str, Signal], a: Assessment, cal: dict) -> list[str]:
    """Up to four evidence lines for one criterion: its two strongest and two weakest scored signals."""
    names = [n for n in CRITERIA[key][2] if signals.get(n) and signals[n].value is not None]
    scored = sorted((n for n in names if a.signal_scores.get(n) is not None), key=lambda n: -a.signal_scores[n])
    if not scored:
        return ["• Not enough evidence in this recording to judge this."]
    pick = scored[:2] + [n for n in scored[2:][-2:] if n not in scored[:2]]
    return [_line(n, signals[n], a.signal_scores[n]) for n in pick[:4]]


def tips(a: Assessment, signals: dict[str, Signal], n: int = 3) -> list[str]:
    """The weakest scored signals turned into advice, at most one per criterion so tips don't repeat each other."""
    crit_of = {s: k for k, (_, _, sigs) in CRITERIA.items() for s in sigs}
    ranked = sorted((s for s in a.signal_scores if a.signal_scores[s] is not None and s in TIPS),
                    key=lambda s: a.signal_scores[s])
    out, used = [], set()
    for s in ranked:
        if a.signal_scores[s] >= 2.5 or len(out) == n:
            break
        if crit_of.get(s) not in used:
            out.append(TIPS[s])
            used.add(crit_of.get(s))
    return out or ["Keep doing what works: no clear weak spot stood out."]


def headline(a: Assessment) -> str:
    present = {k: v for k, v in a.criteria.items() if v is not None}
    if not present:
        return "Not enough evidence to compare criteria."
    best, worst = max(present, key=present.get), min(present, key=present.get)
    if best == worst:
        return f"Only {CRITERIA[best][0]} could be judged ({present[best]:.1f}/4)."
    return (f"Strongest: {CRITERIA[best][0]} ({present[best]:.1f}/4). "
            f"Biggest gap: {CRITERIA[worst][0]} ({present[worst]:.1f}/4).")


def timeline_svg(segments: list[Segment], frames: list[FrameInfo], duration_s: float, markers: dict[str, float]) -> str:
    mins = max(1, math.ceil(duration_s / 60))
    W, H = 720, 120
    bw = W / mins
    t, c, m = [0.0] * mins, [0.0] * mins, [0.0] * mins
    for s in segments:
        bucket = {"teacher": t, "child": c, "media": m}.get(s.role)
        if bucket is not None:
            bucket[min(mins - 1, int(s.start // 60))] += s.duration
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
             f'aria-label="Who spoke each minute" style="width:100%;max-width:{W}px">']
    for k in range(mins):
        y = 80.0
        for val, col in ((t[k], "#3b82f6"), (c[k], "#f59e0b"), (m[k], "#9ca3af")):
            h = 70 * min(val, 60) / 60
            if h:
                parts.append(f'<rect x="{k * bw:.1f}" y="{y - h:.1f}" width="{max(bw - 1, 1):.1f}" height="{h:.1f}" fill="{col}"/>')
                y -= h
    for f in frames:
        if f.kind == "camera_off":
            parts.append(f'<rect x="{f.t / 60 * bw:.1f}" y="86" width="{max(bw * 0.1, 1):.1f}" height="8" fill="#ef4444"/>')
    for label, ts in markers.items():
        x = ts / 60 * bw
        right = x > W - 60                  # keep labels near the right edge inside the chart
        anchor = ' text-anchor="end"' if right else ""
        parts.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="96" stroke="#10b981" stroke-dasharray="3 2"/>'
                     f'<text x="{x - 2 if right else x + 2:.1f}" y="10" font-size="10" fill="#10b981"{anchor}>'
                     f'{html.escape(label)}</text>')
    for k in range(0, mins, 10):
        parts.append(f'<text x="{k * bw:.1f}" y="112" font-size="10" fill="#6b7280">{k} min</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_html(a: Assessment, signals: dict[str, Signal], cal: dict, segments: list[Segment],
                frames: list[FrameInfo], duration_s: float, notes: list[str]) -> str:
    e = html.escape
    color = RATING_COLOR[a.rating]
    score = f"{a.score:.1f}/4" if math.isfinite(a.score) else "n/a"
    out = ['<div style="font-family:system-ui,sans-serif;line-height:1.5">',
           f'<div style="border-left:6px solid {color};padding:8px 14px;margin-bottom:12px">'
           f'<div style="font-size:28px;font-weight:700;color:{color}">{e(a.rating)}</div>'
           f'<div>Score {score} · {e(a.confidence)} confidence</div><div>{e(headline(a))}</div></div>']
    for key, (label, weight, _) in CRITERIA.items():
        s = a.criteria.get(key)
        bar = (f'<span style="display:inline-block;width:{s * 25:.0f}px;height:8px;background:{color};'
               f'border-radius:4px;vertical-align:middle"></span>') if s is not None else ""
        out.append(f'<h3 style="margin:14px 0 4px">{e(label)} <small>({weight:.0%})</small> '
                   f'<span style="font-weight:400">{"" if s is None else f"{s:.1f}/4"}</span> {bar}</h3><ul>')
        out += [f"<li>{e(b)}</li>" for b in bullets(key, signals, a, cal)]
        out.append("</ul>")
    out.append("<h3>What would raise this rating</h3><ol>" + "".join(f"<li>{e(x)}</li>" for x in tips(a, signals)) + "</ol>")
    markers = {}
    for name, label in (("open_greeting", "greeting"), ("homework", "homework"), ("close_goodbye", "goodbye")):
        ev = signals[name].evidence if name in signals else []
        if ev and ev[0].t is not None:
            markers[label] = ev[0].t
    out.append("<h3>Timeline</h3><p><small>Blue: teacher speaking · amber: children · grey: played media · "
               "red: camera-off tile · green: key moments</small></p>")
    out.append(timeline_svg(segments, frames, duration_s, markers))
    out.append('<details style="margin-top:12px"><summary>All measured signals vs typical values in the labelled samples</summary>'
               '<table style="border-collapse:collapse;font-size:13px"><tr><th align="left">Signal</th><th>This class</th>'
               "<th>Poor</th><th>Average</th><th>Good</th><th>Excellent</th><th>Used in score</th></tr>")

    def cell(v) -> str:
        return "–" if v is None else f"{v:.2f}"

    for n, sig in signals.items():
        c = cal["signals"].get(n, {})
        typ = c.get("typical", {})
        out.append(f"<tr><td>{e(n)}</td><td align='right'>{cell(sig.value)}</td>"
                   + "".join(f"<td align='right'>{cell(typ.get(r))}</td>" for r in ("Poor", "Average", "Good", "Excellent"))
                   + f"<td align='center'>{'yes' if c.get('scored') else 'shown only'}</td></tr>")
    out.append("</table></details>")
    if notes:
        out.append("<h3>Reliability notes</h3><ul>" + "".join(f"<li>{e(x)}</li>" for x in notes) + "</ul>")
    out.append("</div>")
    return "".join(out)


def to_json(a: Assessment, signals: dict[str, Signal], notes: list[str]) -> dict:
    d = asdict(a)
    d["score"] = a.score if math.isfinite(a.score) else None
    d["signals"] = {n: {"value": s.value, "evidence": [asdict(x) for x in s.evidence]} for n, s in signals.items()}
    d["notes"] = notes
    return d
