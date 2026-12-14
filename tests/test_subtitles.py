import pytest

from lecturescribe.models import Segment, Transcript
from lecturescribe.subtitles import format_timestamp, parse_subtitles, parse_timestamp, to_srt, to_txt, to_vtt, wrap


@pytest.mark.parametrize("sec,srt,vtt_short", [
    (0, "00:00:00,000", "00:00.000"),
    (1.5, "00:00:01,500", "00:01.500"),
    (61.25, "00:01:01,250", "01:01.250"),
    (3599.9994, "00:59:59,999", "59:59.999"),
    (3600, "01:00:00,000", "01:00:00.000"),
    (3725.5, "01:02:05,500", "01:02:05.500"),
    (36000, "10:00:00,000", "10:00:00.000"),
    (0.0004, "00:00:00,000", "00:00.000"),
    (0.0005, "00:00:00,000", "00:00.000"),
    (0.0015, "00:00:00,002", "00:00.002"),
])
def test_format_timestamp(sec, srt, vtt_short):
    assert format_timestamp(sec) == srt
    assert format_timestamp(sec, ".", always_hours=False) == vtt_short


def test_format_timestamp_negative():
    with pytest.raises(ValueError):
        format_timestamp(-1)


def test_format_timestamp_rounds_up_into_next_second():
    assert format_timestamp(59.9996) == "00:01:00,000"


@pytest.mark.parametrize("ts,sec", [("00:00:01,500", 1.5), ("00:01.5", 1.5), ("01:02:05.250", 3725.25),
                                    ("1:00:00,000", 3600.0), (" 00:00:02,05 ", 2.05)])
def test_parse_timestamp(ts, sec):
    assert parse_timestamp(ts) == pytest.approx(sec)


@pytest.mark.parametrize("bad", ["", "1.5", "00:00:01", "aa:bb:cc,ddd"])
def test_parse_timestamp_bad(bad):
    with pytest.raises(ValueError):
        parse_timestamp(bad)


@pytest.mark.parametrize("sec", [0, 0.001, 1.234, 59.999, 3600, 7322.5])
def test_timestamp_roundtrip(sec):
    assert parse_timestamp(format_timestamp(sec)) == pytest.approx(sec, abs=1e-3)


def test_wrap_short_line():
    assert wrap("short line") == ["short line"]


def test_wrap_empty():
    assert wrap("   ") == []


def test_wrap_balances_two_lines():
    lines = wrap("Binary search finds a value in a sorted array by halving")
    assert len(lines) == 2 and all(len(x) <= 42 for x in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 12


def test_wrap_limits_lines():
    lines = wrap(" ".join(["word"] * 40), 20, 2)
    assert len(lines) == 2


def test_wrap_collapses_whitespace():
    assert wrap("a   b\n c") == ["a b c"]


def test_wrap_long_word_not_broken():
    assert wrap("x" * 50) == ["x" * 50]


def _t():
    return Transcript([Segment(0.5, 2.0, "Good morning everyone."), Segment(2.4, 5.0, "Today: binary search."),
                       Segment(5.0, 5.0, "  ")])


def test_to_srt():
    s = to_srt(_t())
    assert s.startswith("1\n00:00:00,500 --> 00:00:02,000\nGood morning everyone.\n\n2\n")
    assert s.endswith("binary search.\n")
    assert "3\n" not in s                       # blank cue skipped


def test_to_srt_empty():
    assert to_srt(Transcript([])) == ""


def test_to_srt_accepts_segment_list():
    assert to_srt([Segment(0, 1, "x")]).startswith("1\n")


def test_to_vtt():
    v = to_vtt(_t())
    assert v.startswith("WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nGood morning everyone.\n")
    assert "," not in v.split("\n")[2]


def test_to_txt_plain():
    assert to_txt(_t()) == "Good morning everyone. Today: binary search.\n"


def test_to_txt_timestamps():
    lines = to_txt(_t(), timestamps=True).splitlines()
    assert lines == ["[00:00] Good morning everyone.", "[00:02] Today: binary search."]


def test_parse_srt_roundtrip():
    segs = parse_subtitles(to_srt(_t()))
    assert [s.text for s in segs] == ["Good morning everyone.", "Today: binary search."]
    assert segs[1].start == pytest.approx(2.4)


def test_parse_vtt_roundtrip_with_header_and_note():
    v = "WEBVTT\n\nNOTE made by hand\n\n" + to_vtt(_t()).split("\n", 2)[2]
    segs = parse_subtitles(v)
    assert len(segs) == 2 and segs[0].end == 2.0


def test_parse_vtt_cue_settings_and_tags():
    v = "WEBVTT\n\nintro\n00:01.000 --> 00:02.000 align:start position:10%\n<v Prof>Hello <b>class</b>\n"
    segs = parse_subtitles(v)
    assert segs[0].text == "Hello class" and segs[0].start == 1.0


def test_parse_subtitles_windows_newlines_and_bom():
    s = "\ufeff1\r\n00:00:01,000 --> 00:00:02,000\r\nHi\r\n\r\n"
    assert parse_subtitles(s)[0].text == "Hi"


def test_parse_subtitles_multiline_cue():
    s = "1\n00:00:01,000 --> 00:00:02,000\nline one\nline two\n"
    assert parse_subtitles(s)[0].text == "line one line two"


def test_parse_subtitles_ignores_garbage():
    assert parse_subtitles("hello\n\nworld") == []


def test_parse_subtitles_bad_arrow_line_skipped():
    assert parse_subtitles("1\n--> nothing\ntext") == []
