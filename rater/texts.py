"""User-facing copy shared by both front ends."""

SAMPLE_LINK = "https://raw.githubusercontent.com/adminstreamforge/class-rater/main/samples/mock_class.mp4"

TAGLINE = ("Rates a recorded online chess class **Poor, Average, Good or Excellent**, and shows the moments in the "
           "class behind the rating.")

PRIVACY = ("Runs on this server with open-source models. Nothing is sent to an outside AI service, and the recording "
           "is deleted as soon as the report is ready.")

WAIT = ("This free server is slow: a 45-minute class takes about 20 minutes (longer classes, longer). Keep this tab "
        "open while it works.")

SAMPLE_HELP = "A synthetic two-minute class made with computer voices, so no real people are involved."

NO_INPUT = "Add a class recording or paste a link to one first."

# The Gradio front end shows these as Markdown blocks.
INTRO = f"""# Class Rater
{TAGLINE}

**{PRIVACY}** {WAIT}"""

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
