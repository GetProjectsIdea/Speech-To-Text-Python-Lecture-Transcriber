import pytest

from lecturescribe.models import Segment, Transcript, Word
from lecturescribe.notes import clock, keywords, search, to_markdown
from conftest import make_words
from lecturescribe.chunking import resegment


def _lecture():
    text = ("Today we study binary search. Binary search needs a sorted array. "
            "The middle element splits the array. Binary search is fast. The array must be sorted.")
    return Transcript(resegment(make_words(text)), "en", 40.0, "mock", "m")


@pytest.mark.parametrize("sec,out", [(0, "00:00"), (5, "00:05"), (75, "01:15"), (3599, "59:59"),
                                     (3600, "01:00:00"), (3725, "01:02:05")])
def test_clock(sec, out):
    assert clock(sec) == out


def test_keywords_finds_repeated_phrase_first():
    kws = keywords(_lecture())
    names = [k for k, _, _ in kws]
    assert names[0] == "binary search"
    assert "array" in names and "sorted" in names


def test_keywords_skip_stopwords_and_short_words():
    names = [k for k, _, _ in keywords(_lecture(), n=50)]
    assert "the" not in names and "is" not in names


def test_keywords_require_repeats():
    t = Transcript(resegment(make_words("unique words appear only once here")))
    assert keywords(t) == []


def test_keywords_timestamps_are_sorted_first_occurrences():
    for _, count, times in keywords(_lecture()):
        assert times == sorted(times) and len(times) == min(count, 5)


def test_keywords_limit():
    assert len(keywords(_lecture(), n=2)) == 2


def test_search_single_word():
    hits = search(_lecture(), "middle")
    assert len(hits) == 1 and "middle element" in hits[0].context


def test_search_phrase_counts():
    assert len(search(_lecture(), "binary search")) == 3


def test_search_case_and_punctuation_insensitive():
    assert len(search(_lecture(), "SORTED.")) == 2


def test_search_prefix_on_last_word():
    assert len(search(_lecture(), "sort")) == 2  # 'sort' (4+ chars) matches 'sorted'


def test_search_short_prefix_not_matched():
    assert search(_lecture(), "arr") == []


def test_search_phrase_across_segments():
    t = Transcript([Segment.from_words([Word(0, 1, "binary")]), Segment.from_words([Word(5, 6, "search")])])
    hits = search(t, "binary search")
    assert len(hits) == 1 and hits[0].start == 0 and hits[0].end == 6


def test_search_empty_query():
    assert search(_lecture(), "  !! ") == []


def test_search_no_match():
    assert search(_lecture(), "quicksort") == []


def test_search_context_window():
    h = search(_lecture(), "middle", context_words=1)[0]
    assert h.context.split() == ["The", "middle", "element"]


def test_markdown_structure():
    md = to_markdown(_lecture(), "Binary Search")
    assert md.startswith("# Binary Search\n")
    assert "## Keyword index" in md and "## Transcript" in md
    assert "### 00:00 to 00:40" in md
    assert "`00:00` Today we study binary search." in md
    assert "| Words | 26 |" in md


def test_markdown_youtube_links():
    md = to_markdown(_lecture(), video_url="https://www.youtube.com/watch?v=abc")
    assert "](https://www.youtube.com/watch?v=abc&t=0s)" in md


def test_markdown_link_without_query():
    md = to_markdown(_lecture(), video_url="https://youtu.be/abc")
    assert "https://youtu.be/abc?t=" in md


def test_markdown_sections_by_time():
    ws = [Word(float(i * 30), float(i * 30 + 1), f"w{i}.") for i in range(12)]   # 6 minutes
    t = Transcript([Segment.from_words([w]) for w in ws], duration=360.0)
    md = to_markdown(t, section_minutes=2)
    assert md.count("### ") == 3 and "### 04:00 to 06:00" in md


def test_markdown_minimum_section_is_one_minute():
    ws = [Word(float(i * 20), float(i * 20 + 1), "x.") for i in range(6)]
    md = to_markdown(Transcript([Segment.from_words([w]) for w in ws], duration=120.0), section_minutes=0.1)
    assert md.count("### ") == 2


def test_markdown_empty_transcript():
    md = to_markdown(Transcript([]))
    assert "| Words | 0 |" in md and "0 words/min" in md


def test_markdown_speaking_rate():
    ws = [Word(float(i), float(i) + 0.5, "word") for i in range(60)]
    md = to_markdown(Transcript(resegment(ws), duration=60.0))
    assert "| Speaking rate | 60 words/min |" in md
