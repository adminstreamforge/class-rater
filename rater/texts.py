"""User-facing copy shared by both front ends."""

SAMPLE_LINK = "https://raw.githubusercontent.com/adminstreamforge/class-rater/main/samples/mock_class.mp4"

INTRO = """# ♟️ Class Rater
Upload a recording of an online chess class (or paste a Google Drive / direct video link). The app listens to and
watches the class and rates it **Poor, Average, Good or Excellent**, with the evidence behind the rating.

**Everything runs on this server with open-source models. Nothing is sent to any outside AI service, and the
recording is deleted as soon as the report is ready.** This free server is slow: a 45-minute class takes about
20 minutes (longer classes, longer), so keep this tab open while it works."""

TRY_IT = f"""No recording to hand? Paste this link to a **synthetic** two-minute class (computer voices, no real people):
`{SAMPLE_LINK}`"""

HOW = """**How it works.** Speech is transcribed locally (Whisper), each stretch of speech is labelled teacher or child by
voice, and sampled frames are checked for the teacher's face, camera-off tiles and lighting. Twenty-three measurements
are grouped into five criteria taken from 8x8's own reviewer notes, weighted by how often the notes raise them:
opening & rapport (20%), individual attention & interaction (23%), warmth & energy (17%), closing & homework (23%),
presence & AV quality (17%). Each measurement is scored against the values seen in labelled sample classes.
Measurements that the app could not take reliably, or that did not separate the sample classes, are shown but not
scored.

**Limits.** Calibrated on only 10 labelled classes, so treat the rating as an informed second opinion: it ranks
classes reasonably (rank correlation 0.58 on held-out samples) but often lands one band off. Wording-based signals
are weaker for non-English classes (speech is translated) and when only parts of a very long class are transcribed.
The 8x8 backdrop, the teacher's identity and the class length are deliberately not used: they don't indicate
quality."""
