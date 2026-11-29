"""Turn an Assessment into readable, evidence-backed output (HTML for the app, JSON for download)."""
from __future__ import annotations

import base64
import html
import math
import re
from dataclasses import asdict, dataclass, field

from .rubric import CRITERIA, Assessment, rate
from .types import RATINGS, FrameInfo, Segment, Signal, fmt_ts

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
ROLE_COLOR = {"teacher": "#3b82f6", "child": "#f59e0b", "media": "#9ca3af"}
CAMERA_OFF_COLOR, MOMENT_COLOR = "#ef4444", "#10b981"
AXIS_COLOR = "#7c818b"      # timeline text and axis: about 4:1 contrast on both white and Streamlit's dark background

LABEL = {   # short names for the signals table
    "open_greeting": "Greetings, first 6 min",
    "open_child_turns": "Child turns, first 6 min",
    "open_rapport": "Rapport moments before the lesson",
    "lesson_start_min": "Minutes until chess starts",
    "turn_switches_pm": "Teacher↔child switches per min",
    "child_talk_share": "Children's share of talk",
    "names_addressed": "Children called by name",
    "questions_pm": "Teacher questions per min",
    "answered_q_rate": "Questions a child answered",
    "child_spread": "5-min stretches with children talking",
    "praise_pm": "Specific praise per min",
    "pitch_var_st": "Voice pitch variation (semitones)",
    "loudness_var_db": "Voice loudness variation (dB)",
    "teacher_wpm": "Teacher words per min",
    "homework": "Homework mentions",
    "close_recap": "Recap phrases, last 10 min",
    "close_goodbye": "Goodbye phrases, last 5 min",
    "teacher_face_pct": "Teacher's face visible",
    "camera_off_pct": "Camera-off frames",
    "face_luma": "Face brightness (0-255)",
    "face_sharpness": "Face sharpness",
    "dead_air_pct": "Silences over 20 s",
    "audio_clip_pct": "Clipped audio",
}

# Shared by the Streamlit page (st.html is not iframed, so every selector is prefixed .cr) and Gradio. Colours that
# must work on light and dark themes are mixed from currentColor; semantic colours are mid-tones that read on both.
# Radius rule: containers 8px, bars and chips 4px, finding marks round.
CSS = """<style>
.cr{font-family:inherit;line-height:1.5;--cr-muted:color-mix(in srgb,currentColor 64%,transparent);
--cr-line:color-mix(in srgb,currentColor 15%,transparent);--cr-soft:color-mix(in srgb,currentColor 5%,transparent)}
.cr *{box-sizing:border-box}
.cr p,.cr ul,.cr ol,.cr dl,.cr dd{margin:0}
.cr h3{font-size:1.05rem;line-height:1.4;font-weight:600;margin:0;padding:0}
.cr .cr-top{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:8px 28px}
.cr .cr-rating{font-size:2.5rem;font-weight:700;letter-spacing:-.02em;line-height:1.1}
.cr .cr-stats{display:flex;gap:28px}
.cr .cr-stats dt{font-size:.8rem;color:var(--cr-muted)}
.cr .cr-stats dd{font-size:1.15rem;font-weight:600;font-variant-numeric:tabular-nums}
.cr .cr-stats small,.cr .cr-score small{font-size:.85rem;font-weight:400;color:var(--cr-muted)}
.cr .cr-headline{margin-top:8px;max-width:65ch}
.cr .cr-scale{position:relative;margin-top:20px}
.cr .cr-bands{display:flex}
.cr .cr-band{min-width:0}
.cr .cr-band+.cr-band i{margin-left:2px}
.cr .cr-band i{display:block;height:8px;border-radius:4px;opacity:.25}
.cr .cr-band.on i{opacity:1}
.cr .cr-band span{display:block;margin-top:6px;font-size:.78rem;text-align:center;white-space:nowrap;color:var(--cr-muted)}
.cr .cr-band.on span{color:inherit;font-weight:600}
.cr .cr-marker{position:absolute;top:-5px;width:3px;height:18px;margin-left:-1.5px;border-radius:2px;background:currentColor}
.cr .cr-notes{margin-top:20px;padding:10px 14px;border:1px solid var(--cr-line);border-radius:8px;background:var(--cr-soft);font-size:.9rem}
.cr .cr-notes p{font-weight:600}
.cr .cr-notes ul{margin-top:2px;padding-left:18px}
.cr .cr-sec{margin-top:20px;padding-top:16px;border-top:1px solid var(--cr-line)}
.cr .cr-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px}
.cr .cr-weight{font-size:.8rem;color:var(--cr-muted)}
.cr .cr-score{margin-left:auto;font-weight:600;font-variant-numeric:tabular-nums}
.cr .cr-track{height:6px;margin-top:8px;border-radius:4px;background:var(--cr-line);overflow:hidden}
.cr .cr-fill{display:block;height:100%;border-radius:4px}
.cr .cr-findings{list-style:none;margin-top:12px;padding:0;display:grid;gap:10px}
.cr .cr-f{display:grid;grid-template-columns:20px 1fr;gap:10px;align-items:start;margin:0}
.cr .cr-mark{width:20px;height:20px;margin-top:2px;border-radius:50%;display:grid;place-items:center;font-size:12px;font-weight:700;line-height:1;color:#fff}
.cr .cr-strength .cr-mark{background:#059669}
.cr .cr-gap .cr-mark{background:#d97706}
.cr .cr-neutral .cr-mark{border:1.5px solid var(--cr-line)}
.cr .cr-ev{margin-top:2px;font-size:.88rem;color:var(--cr-muted)}
.cr .cr-ts{display:inline-block;margin-right:8px;padding:0 6px;border-radius:4px;background:var(--cr-line);font-size:.8rem;font-variant-numeric:tabular-nums;color:inherit}
.cr .cr-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.cr .cr-tips{margin-top:8px;padding-left:20px;display:grid;gap:4px}
.cr .cr-legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:6px 0 10px;font-size:.8rem;color:var(--cr-muted)}
.cr .cr-legend span{display:inline-flex;align-items:center;gap:6px}
.cr .cr-legend i{display:inline-block;width:10px;height:10px;border-radius:2px}
.cr .cr-legend i.cr-dash{width:0;height:12px;border-radius:0;border-left:2px dashed #10b981}
.cr .cr-timeline{display:block;width:100%;max-width:720px;height:auto}
.cr summary{cursor:pointer;font-weight:600}
.cr .cr-table{overflow-x:auto;margin-top:10px}
.cr .cr-table table{border-collapse:collapse;width:100%;font-size:.85rem;font-variant-numeric:tabular-nums}
.cr .cr-table th,.cr .cr-table td{padding:5px 8px;border:0;text-align:right;white-space:nowrap}
.cr .cr-table th:first-child,.cr .cr-table td:first-child{text-align:left;white-space:normal}
.cr .cr-table thead th{font-weight:600;color:var(--cr-muted);border-bottom:1px solid var(--cr-line)}
.cr .cr-table tr.cr-group th{padding-top:12px;font-weight:600;color:inherit}
.cr .cr-table td.cr-off{color:var(--cr-muted)}
</style>"""


@dataclass
class Finding:
    kind: str                                   # "strength", "gap" or "neutral"
    text: str
    evidence: list[tuple[str, str]] = field(default_factory=list)   # (timestamp or "", quote or number)


def _fmt(name: str, v: float) -> str:
    p = f"{v * 100:.0f}%" if name != "audio_clip_pct" else f"{v * 100:.2f}%"
    return DESCRIBE[name].format(v=v, p=p).replace("(s)", "" if f"{v:.0f}" == "1" else "s")


def _num(name: str, v: float | None) -> str:
    """A signal value in the unit its sentence uses (percent, count, rate)."""
    if v is None:
        return "n/a"
    spec = DESCRIBE.get(name, "")
    if "{p}" in spec:
        return f"{v * 100:.2f}%" if name == "audio_clip_pct" else f"{v * 100:.0f}%"
    m = re.search(r"\{v:(\.\d+f)\}", spec)
    return format(v, m.group(1)) if m else f"{v:.2f}"


def _finding(name: str, sig: Signal, score: float | None) -> Finding:
    kind = "neutral" if score is None else ("strength" if score >= 2.5 else ("gap" if score <= 1.5 else "neutral"))
    text = ZERO[name] if sig.value == 0 and name in ZERO else _fmt(name, float(sig.value))
    ev = [(fmt_ts(x.t), x.text.strip()) for x in sig.evidence[:2] if x.t is not None or x.text.strip()]
    return Finding(kind, text[0].upper() + text[1:], ev)


def bullets(key: str, signals: dict[str, Signal], a: Assessment, cal: dict) -> list[Finding]:
    """Up to four evidence findings for one criterion: its two strongest and two weakest scored signals."""
    names = [n for n in CRITERIA[key][2] if signals.get(n) and signals[n].value is not None]
    scored = sorted((n for n in names if a.signal_scores.get(n) is not None), key=lambda n: -a.signal_scores[n])
    if not scored:
        return [Finding("neutral", "Not enough evidence in this recording to judge this.", [])]
    pick = scored[:2] + [n for n in scored[2:][-2:] if n not in scored[:2]]
    return [_finding(n, signals[n], a.signal_scores[n]) for n in pick[:4]]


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


def _tick_step(mins: int) -> int:
    return next((s for s in (1, 2, 5, 10, 15, 20, 30) if mins / s <= 8), 60)


def timeline_svg(segments: list[Segment], frames: list[FrameInfo], duration_s: float, markers: dict[str, float]) -> str:
    """Stacked bars of who spoke in each minute, camera-off ticks under them and labelled key moments above."""
    mins = max(1, math.ceil(duration_s / 60))
    W, H, TOP, BAR = 720, 132, 32, 70
    base, bw = TOP + BAR, W / mins
    talk = {r: [0.0] * mins for r in ROLE_COLOR}
    for s in segments:
        if s.role in talk:
            talk[s.role][min(mins - 1, int(s.start // 60))] += s.duration
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
             f'aria-label="Who spoke each minute" width="{W}" height="{H}" '
             f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
             f'<line x1="0" y1="{base}" x2="{W}" y2="{base}" stroke="{AXIS_COLOR}" stroke-opacity=".5"/>']
    for k in range(mins):
        y = float(base)
        for role, col in ROLE_COLOR.items():
            h = min(BAR * min(talk[role][k], 60) / 60, y - TOP)
            if h > 0:
                parts.append(f'<rect x="{k * bw:.1f}" y="{y - h:.1f}" width="{max(bw - 1, 1):.1f}" '
                             f'height="{h:.1f}" fill="{col}"/>')
                y -= h
    for f in frames:
        if f.kind == "camera_off":
            parts.append(f'<rect x="{f.t / 60 * bw:.1f}" y="{base + 4}" width="{max(bw * 0.1, 1):.1f}" height="6" '
                         f'fill="{CAMERA_OFF_COLOR}"/>')
    last = [-1e9, -1e9]                     # x of the latest label on each of the two label rows
    for label, ts in sorted(markers.items(), key=lambda kv: kv[1]):
        x = ts / 60 * bw
        row = 0 if x - last[0] >= 70 else (1 if x - last[1] >= 70 else 0)
        last[row] = x
        right = x > W - 70                  # keep labels near the right edge inside the chart
        anchor = ' text-anchor="end"' if right else ""
        parts.append(f'<line x1="{x:.1f}" y1="{14 + 13 * row}" x2="{x:.1f}" y2="{base + 10}" stroke="{MOMENT_COLOR}" '
                     f'stroke-width="1.5" stroke-dasharray="3 2"/>'
                     f'<text x="{x - 3 if right else x + 3:.1f}" y="{11 + 13 * row}" font-size="11" '
                     f'fill="{AXIS_COLOR}"{anchor}>{html.escape(label)}</text>')
    step = _tick_step(mins)
    for k in range(0, mins, step):
        x = k * bw
        anchor = ' text-anchor="end"' if x > W - 40 else ""
        parts.append(f'<text x="{x:.1f}" y="{H - 6}" font-size="11" fill="{AXIS_COLOR}"{anchor}>'
                     f'{k} min</text>')
    parts.append("</svg>")
    return "".join(parts)


def _as_img(svg: str) -> str:
    """Streamlit's st.html sanitises with DOMPurify's HTML-only profile, which deletes inline <svg> (the timeline
    never showed on the hosted app before this); an <img> with a data URI passes through it and through Gradio."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="cr-timeline" src="{uri}" alt="Timeline of who spoke in each minute of the class">'


def _verdict(a: Assessment, cuts: list[float]) -> str:
    e = html.escape
    finite = math.isfinite(a.score)
    score = f"{a.score:.1f}<small> / 4</small>" if finite else "n/a"
    out = [f'<div class="cr-top"><div class="cr-rating" style="color:{RATING_COLOR[a.rating]}">{e(a.rating)}</div>'
           f'<dl class="cr-stats"><div><dt>Score</dt><dd>{score}</dd></div>'
           f'<div><dt>Confidence</dt><dd>{e(a.confidence.capitalize())}</dd></div></dl></div>'
           f'<p class="cr-headline">{e(headline(a))}</p>']
    if finite and a.rating in RATINGS:
        edges = [0.0, *cuts, 4.0]
        bands = "".join(f'<div class="cr-band{" on" if r == a.rating else ""}" '
                        f'style="width:{(edges[i + 1] - edges[i]) / 4 * 100:.1f}%">'
                        f'<i style="background:{RATING_COLOR[r]}"></i><span>{r}</span></div>'
                        for i, r in enumerate(RATINGS))
        pos = min(max(a.score, 0.0), 4.0) / 4 * 100
        out.append(f'<div class="cr-scale" role="img" aria-label="Score {a.score:.1f} of 4, in the {a.rating} band">'
                   f'<div class="cr-bands">{bands}</div><div class="cr-marker" style="left:{pos:.1f}%"></div></div>')
    return "".join(out)


MARK = {"strength": ("✓", "Strength"), "gap": ("!", "Needs work"), "neutral": ("", "Note")}


def _finding_html(f: Finding) -> str:
    e = html.escape
    glyph, sr = MARK[f.kind]
    ev = "".join(f'<p class="cr-ev">{f"<span class=cr-ts>{e(ts)}</span>" if ts else ""}{e(q)}</p>'
                 for ts, q in f.evidence)
    return (f'<li class="cr-f cr-{f.kind}"><span class="cr-mark" aria-hidden="true">{glyph}</span>'
            f'<div><p><span class="cr-sr">{sr}: </span>{e(f.text)}</p>{ev}</div></li>')


def _criterion(key: str, a: Assessment, signals: dict[str, Signal], cal: dict) -> str:
    e = html.escape
    label, weight, _ = CRITERIA[key]
    s = a.criteria.get(key)
    score = "n/a" if s is None else f"{s:.1f}<small> / 4</small>"
    bar = ("" if s is None else
           f'<div class="cr-track"><span class="cr-fill" style="width:{min(max(s, 0), 4) / 4 * 100:.1f}%;'
           f'background:{RATING_COLOR[rate(s, cal["cuts"])]}"></span></div>')
    return (f'<section class="cr-sec" data-criterion="{key}"><div class="cr-head"><h3>{e(label)}</h3>'
            f'<span class="cr-weight">{weight:.0%} of the score</span><span class="cr-score">{score}</span></div>{bar}'
            f'<ul class="cr-findings">{"".join(_finding_html(f) for f in bullets(key, signals, a, cal))}</ul></section>')


def _signal_table(signals: dict[str, Signal], cal: dict) -> str:
    e = html.escape
    groups = [(label, [n for n in names if n in signals]) for label, _, names in CRITERIA.values()]
    grouped = {n for _, names in groups for n in names}
    groups.append(("Other", [n for n in signals if n not in grouped]))
    rows = []
    for label, names in groups:
        if not names:
            continue
        rows.append(f'<tr class="cr-group"><th colspan="7">{e(label)}</th></tr>')
        for n in names:
            c = cal["signals"].get(n, {})
            typ = c.get("typical", {})
            rows.append(f"<tr><td>{e(LABEL.get(n, n))}</td><td><b>{_num(n, signals[n].value)}</b></td>"
                        + "".join(f"<td>{_num(n, typ.get(r))}</td>" for r in RATINGS)
                        + ("<td>yes</td>" if c.get("scored") else '<td class="cr-off">shown only</td>') + "</tr>")
    return ('<details class="cr-sec"><summary>All measured signals vs typical values in the labelled samples</summary>'
            '<div class="cr-table"><table><thead><tr><th>Signal</th><th>This class</th>'
            + "".join(f"<th>{r}</th>" for r in RATINGS) + "<th>Used in score</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div></details>")


def render_html(a: Assessment, signals: dict[str, Signal], cal: dict, segments: list[Segment],
                frames: list[FrameInfo], duration_s: float, notes: list[str]) -> str:
    e = html.escape
    out = [CSS, '<div class="cr">', _verdict(a, cal["cuts"])]
    if notes:      # caveats sit next to the rating they qualify, not below the fold
        out.append('<div class="cr-notes"><p>Reliability notes</p><ul>'
                   + "".join(f"<li>{e(x)}</li>" for x in notes) + "</ul></div>")
    out += [_criterion(key, a, signals, cal) for key in CRITERIA]
    if math.isfinite(a.score):
        out.append('<section class="cr-sec"><h3>What would raise this rating</h3><ol class="cr-tips">'
                   + "".join(f"<li>{e(x)}</li>" for x in tips(a, signals)) + "</ol></section>")
    markers = {}
    for name, label in (("open_greeting", "greeting"), ("homework", "homework"), ("close_goodbye", "goodbye")):
        ev = signals[name].evidence if name in signals else []
        if ev and ev[0].t is not None:
            markers[label] = ev[0].t
    legend = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in (
        (ROLE_COLOR["teacher"], "Teacher speaking"), (ROLE_COLOR["child"], "Children"),
        (ROLE_COLOR["media"], "Played media"), (CAMERA_OFF_COLOR, "Camera-off tile")))
    out.append(f'<section class="cr-sec"><h3>Timeline</h3><div class="cr-legend">{legend}'
               f'<span><i class="cr-dash"></i>Key moments</span></div>'
               + _as_img(timeline_svg(segments, frames, duration_s, markers)) + "</section>")
    out.append(_signal_table(signals, cal))
    out.append("</div>")
    return "".join(out)


def to_json(a: Assessment, signals: dict[str, Signal], notes: list[str]) -> dict:
    d = asdict(a)
    d["score"] = a.score if math.isfinite(a.score) else None
    d["signals"] = {n: {"value": s.value, "evidence": [asdict(x) for x in s.evidence]} for n, s in signals.items()}
    d["notes"] = notes
    return d
