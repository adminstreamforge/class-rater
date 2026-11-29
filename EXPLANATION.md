# Explanation

**Approach.** With ten labelled recordings and no external AI service cleared by the organiser, I treated this as
careful measurement plus a transparent rubric, not as training a classifier. Everything runs on open-source models
inside the app: Whisper transcribes the class, a voice-embedding model separates teacher from children, and OpenCV
checks the teacher's face, camera-off tiles and lighting. Twenty-three signals feed five criteria taken from the
reviewer's notes (opening and rapport, individual attention, warmth, closing and homework, on-camera presence),
weighted by how often the notes raise each. Each signal is scored against the labelled classes, and every
observation in the report carries a timestamp and a quote.

**What worked.** Keeping measurement and judgement separate made mistakes visible. Each transcript signal is
checked twice: it must rank the classes the way Zoom's speaker-labelled transcript does, and it must follow the
reviewer's ordering. The strongest signals are children speaking in the first minutes, small talk and introductions,
questions, and homework set at the end. Leave-one-out, the held-out scores rank the classes with correlation 0.58
and both Excellent classes are recognised; exact accuracy (3/10) does not beat always guessing "Poor" (4/10).

**What failed.** A chess-vocabulary hint made Whisper three times slower and lose 29% of the words on real audio.
The language check called an English class Malayalam. Most "homework" mentions were the teacher reviewing last
week's homework. Voice pitch variation ranked the classes backwards. Each finding became a test and a fix, or a
signal that is shown but not scored.

**Limitations.** Ten labels cannot validate four bands, and Poor versus Average is barely separable. On mixed Zoom
audio the teacher/child split is only approximate (talk share within ±0.10 for 7 of 12 classes). Non-English
classes are translated and less reliable. The free CPU takes several minutes per hour of class.
