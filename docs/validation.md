# Validation results

Leave-one-out on 10 labelled samples (each one scored by a rubric calibrated on the other 9): **30% exact**, **80% within one band**; the held-out scores rank the classes in the rater's order with Spearman ρ = **+0.58**.

**Compare with trivial answers:** always 'Poor' gets 4/10 exact, 6/10 within one band; always 'Average' gets 2/10 exact, 8/10 within one band; always 'Good' gets 2/10 exact, 6/10 within one band; always 'Excellent' gets 2/10 exact, 4/10 within one band. So exact and within-one-band accuracy alone do not beat guessing; the evidence that the rating carries signal is the rank correlation. Two-band misses: good-1 (Good rated Poor), weak-2 (Poor rated Good).

Mean in-sample score per band: Poor 1.24, Average 1.54, Good 2.07, Excellent 3.08.

| Sample | Rater label | Held-out score | Predicted |
|---|---|---|---|
| average-1 | Average | 0.96 | Poor |
| average-2 | Average | 2.17 | Good |
| excellent-1 | Excellent | 3.37 | Excellent |
| excellent-2 | Excellent | 2.72 | Excellent |
| good-1 | Good | 0.82 | Poor |
| good-2 | Good | 2.97 | Excellent |
| quality-issue-1 | Poor | 1.72 | Average |
| quality-issue-2 | Poor | 1.41 | Average |
| weak-1 | Poor | 0.80 | Poor |
| weak-2 | Poor | 1.99 | Good |

Band cut points (calibrated on all 10): 1.39, 1.81, 2.57

## Which signals carried information

Spearman ρ between each signal and the rater's label order (Poor < Average < Good < Excellent). A signal is used in the score only when ρ ≥ 0.3 in the expected direction.

| Criterion | Signal | ρ vs label | Used | Poor | Average | Good | Excellent |
|---|---|---|---|---|---|---|---|
| Opening & rapport | open_greeting | +0.26 | no | 7.50 | 6.00 | 3.50 | 13.50 |
| Opening & rapport | open_child_turns | +0.72 | yes | 14.00 | 17.50 | 24.50 | 34.00 |
| Opening & rapport | open_rapport | +0.70 | yes | 0.00 | 0.50 | 1.00 | 4.00 |
| Opening & rapport | lesson_start_min | +0.32 | yes | 3.42 | 1.46 | 5.18 | 8.00 |
| Individual attention & interaction | turn_switches_pm | +0.56 | yes | 4.22 | 4.69 | 4.92 | 6.32 |
| Individual attention & interaction | child_talk_share | +0.15 | no | 0.25 | 0.21 | 0.29 | 0.23 |
| Individual attention & interaction | names_addressed | +0.08 | no | 2.50 | 1.50 | 1.00 | 4.00 |
| Individual attention & interaction | questions_pm | +0.66 | yes | 0.58 | 1.33 | 1.30 | 2.09 |
| Individual attention & interaction | answered_q_rate | +0.25 | no | 0.58 | 0.54 | 0.73 | 0.62 |
| Individual attention & interaction | child_spread | +0.36 | no | 1.00 | 1.00 | 1.00 | 1.00 |
| Warmth & energy | praise_pm | +0.34 | yes | 0.19 | 0.06 | 0.20 | 0.59 |
| Warmth & energy | pitch_var_st | -0.61 | no | 6.48 | 4.42 | 6.44 | 3.87 |
| Warmth & energy | loudness_var_db | -0.34 | no | 3.25 | 3.72 | 2.94 | 2.54 |
| Warmth & energy | teacher_wpm | +0.42 | no | 167.66 | 169.55 | 191.46 | 182.07 |
| Closing & homework | homework | +0.54 | yes | 0.00 | 0.00 | 1.00 | 1.00 |
| Closing & homework | close_recap | +0.00 | no | 0.00 | 1.00 | 0.00 | 0.00 |
| Closing & homework | close_goodbye | +0.38 | yes | 1.50 | 7.00 | 5.50 | 5.50 |
| Presence & AV quality | teacher_face_pct | +0.23 | no | 0.69 | 0.76 | 0.58 | 0.85 |
| Presence & AV quality | camera_off_pct | +0.45 | yes | 0.17 | 0.06 | 0.10 | 0.13 |
| Presence & AV quality | face_luma | +0.04 | no | 91.00 | 56.00 | 95.75 | 100.00 |
| Presence & AV quality | face_sharpness | +0.52 | yes | 252.14 | 433.55 | 447.67 | 397.80 |
| Presence & AV quality | dead_air_pct | +0.54 | yes | 0.27 | 0.21 | 0.27 | 0.04 |
| Presence & AV quality | audio_clip_pct | +0.06 | no | 0.00 | 0.00 | 0.00 | 0.00 |

ρ is shown with the expected direction applied (camera-off, dead air and clipping count lower-is-better).

## Measurement check against Zoom's speaker-labelled transcripts

Each transcript-based signal was also computed from Zoom's own transcript, where every line names its speaker. A signal is trusted only if the app ranks the 10 labelled classes the same way (Spearman ≥ 0.6); untrusted signals are shown in reports but never scored.

| Signal | App vs Zoom ρ | Trusted |
|---|---|---|
| open_greeting | +0.87 | yes |
| open_child_turns | +0.72 | yes |
| open_rapport | +0.73 | yes |
| lesson_start_min | +0.96 | yes |
| turn_switches_pm | +0.89 | yes |
| child_talk_share | +0.44 | no |
| names_addressed | +0.71 | yes |
| questions_pm | +0.68 | yes |
| answered_q_rate | -0.22 | no |
| child_spread | -0.17 | no |
| praise_pm | +0.93 | yes |
| teacher_wpm | +0.52 | no |
| homework | +1.00 | yes |
| close_recap | +0.75 | yes |
| close_goodbye | +0.85 | yes |


## Unlabelled demos (sanity check)

- demo-1: Average (1.46, low confidence) — flags: Speech detected as 'ml' and translated to English: wording-based signals are less reliable.
- demo-2: Excellent (2.74, medium confidence)
