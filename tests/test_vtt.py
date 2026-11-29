from rater.vtt import parse_vtt, to_segments

SAMPLE = """WEBVTT

1
00:00:21.020 --> 00:00:22.820
Teacher One: Hello, Kid!

2
00:00:23.360 --> 00:00:24.159
Kid A: Hi, ma'am.

3
00:00:24.550 --> 00:00:26.919
Teacher One: Okay, who else wants to join now?

4
00:01:00.000 --> 00:01:05.000
Audio shared by Teacher One: The knight moves in an L shape.

5
00:01:06.000 --> 00:01:07.000
kid's iPhone: Me!
"""


def test_parse_vtt_reads_speaker_and_times():
    cues = parse_vtt(SAMPLE)
    assert len(cues) == 5
    assert cues[0].speaker == "Teacher One"
    assert cues[0].start == 21.02 and cues[0].end == 22.82
    assert cues[4].speaker == "kid's iPhone" and cues[4].text == "Me!"


def test_to_segments_roles():
    segs = to_segments(parse_vtt(SAMPLE))
    assert [s.role for s in segs] == ["teacher", "child", "teacher", "media", "child"]
