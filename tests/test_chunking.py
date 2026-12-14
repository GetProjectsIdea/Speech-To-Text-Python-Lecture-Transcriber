import pytest

from lecturescribe.chunking import Chunk, plan_chunks, resegment, stitch, words_from_segments
from lecturescribe.models import Segment, Word
from conftest import make_words


def test_no_chunking_for_short_audio():
    assert plan_chunks(20.0, 30.0) == [Chunk(0, 0.0, 20.0)]


def test_chunking_disabled_with_zero():
    assert plan_chunks(500.0, 0) == [Chunk(0, 0.0, 500.0)]


def test_zero_duration():
    assert plan_chunks(0.0) == []


def test_fixed_chunks_overlap():
    cs = plan_chunks(100.0, 30.0, 2.0)
    assert cs[0] == Chunk(0, 0.0, 30.0)
    assert cs[1].start == 28.0
    assert cs[-1].end == 100.0
    for a, b in zip(cs, cs[1:]):
        assert b.start < a.end            # overlapping


def test_chunks_cover_whole_recording():
    for dur in (31.0, 59.9, 61.0, 125.5, 3600.0):
        cs = plan_chunks(dur, 30.0, 2.0)
        assert cs[0].start == 0.0 and cs[-1].end == pytest.approx(dur)
        for a, b in zip(cs, cs[1:]):
            assert b.start <= a.end


def test_last_chunk_absorbs_short_tail():
    cs = plan_chunks(62.0, 30.0, 2.0, min_chunk=5.0)
    assert cs[-1].duration > 5.0


def test_chunks_snap_to_silence():
    cs = plan_chunks(70.0, 30.0, 2.0, silences=[(26.0, 27.0), (55.0, 56.0)])
    assert cs[0].end == 26.5 and cs[0].in_silence
    assert cs[1].start == 26.5                 # no overlap needed after a silence cut
    assert cs[1].end == 55.5


def test_silence_outside_window_ignored():
    cs = plan_chunks(70.0, 30.0, 2.0, silences=[(5.0, 6.0)], search_window=6.0)
    assert cs[0].end == 30.0 and not cs[0].in_silence


def test_latest_silence_in_window_wins():
    cs = plan_chunks(70.0, 30.0, 2.0, silences=[(25.0, 25.4), (28.0, 28.6)])
    assert cs[0].end == 28.3


def test_silence_too_close_to_start_ignored():
    cs = plan_chunks(40.0, 10.0, 1.0, silences=[(1.0, 2.0)], search_window=9.5, min_chunk=5.0)
    assert cs[0].end == 10.0


@pytest.mark.parametrize("overlap", [-1.0, 15.0, 20.0])
def test_bad_overlap(overlap):
    with pytest.raises(ValueError):
        plan_chunks(100.0, 30.0, overlap)


def test_chunk_indexes_sequential():
    cs = plan_chunks(300.0, 30.0, 2.0)
    assert [c.index for c in cs] == list(range(len(cs)))


# ------------------------------------------------------------ stitching

def _split(words, chunks):
    return [[w for w in words if c.start <= w.mid < c.end + 1e-9 or (c.start <= w.start < c.end)]
            for c in chunks]


def test_stitch_single_chunk():
    ws = make_words("a b c")
    assert stitch([Chunk(0, 0, 5)], [ws]) == ws


def test_stitch_needs_one_result_per_chunk():
    with pytest.raises(ValueError):
        stitch([Chunk(0, 0, 5)], [])


def test_stitch_overlap_keeps_each_word_once():
    ws = make_words(" ".join(f"w{i}" for i in range(100)))     # 0.4 s per word, 40 s total
    chunks = plan_chunks(40.0, 10.0, 2.0)
    # each chunk 'hears' every word that overlaps it, as a real model would
    per = [[w for w in ws if w.end > c.start and w.start < c.end] for c in chunks]
    out = stitch(chunks, per)
    assert [w.text for w in out] == [w.text for w in ws]


def test_stitch_silence_cut_no_overlap():
    ws = make_words("a b c d e f")
    chunks = [Chunk(0, 0.0, 1.15, True), Chunk(1, 1.15, 3.0)]
    out = stitch(chunks, _split(ws, chunks))
    assert [w.text for w in out] == list("abcdef")


def test_stitch_drops_seam_duplicate():
    a = [Word(0, 0.5, "hello"), Word(9.6, 10.1, "world")]
    b = [Word(9.7, 10.15, "World"), Word(10.3, 10.8, "again")]
    chunks = [Chunk(0, 0, 10.0), Chunk(1, 10.0, 20.0)]
    out = stitch(chunks, [a, b])
    assert [w.text for w in out] == ["hello", "world", "again"]


def test_stitch_sorts_words_within_chunk():
    ws = [Word(2, 2.5, "b"), Word(0, 0.5, "a")]
    assert [w.text for w in stitch([Chunk(0, 0, 5)], [ws])] == ["a", "b"]


# ------------------------------------------------------------ resegmenting

def test_resegment_breaks_on_sentence_end():
    ws = make_words("This is the first sentence here. And this is the second one.")
    segs = resegment(ws)
    assert [s.text for s in segs] == ["This is the first sentence here.", "And this is the second one."]


def test_resegment_short_sentence_not_split():
    segs = resegment(make_words("Hi. I am Ana."), min_chars=20)
    assert len(segs) == 1


def test_resegment_breaks_on_pause():
    ws = make_words("one two") + make_words("three four", start=5.0)
    assert [s.text for s in resegment(ws)] == ["one two", "three four"]


def test_resegment_respects_max_chars():
    ws = make_words(" ".join(["word"] * 60), dur=0.1, gap=0.01)
    segs = resegment(ws, max_chars=42, max_duration=100)
    assert all(len(s.text) <= 42 for s in segs)
    assert sum(len(s.words) for s in segs) == 60


def test_resegment_respects_max_duration():
    ws = make_words(" ".join(["a"] * 40), dur=0.4, gap=0.1)
    segs = resegment(ws, max_chars=1000, max_duration=3.0)
    assert all(s.duration <= 3.0 + 1e-9 for s in segs)


def test_resegment_prefers_comma_break():
    ws = make_words("Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.")
    segs = resegment(ws, max_chars=60, max_duration=100)
    assert segs[0].text.endswith("classes,")
    assert segs[1].text == "and we are glad to welcome his gospel."


def test_resegment_skips_blank_words():
    ws = [Word(0, 0.2, "a"), Word(0.3, 0.4, "  "), Word(0.5, 0.6, "b")]
    assert resegment(ws)[0].text == "a b"


def test_resegment_empty():
    assert resegment([]) == []


def test_resegment_keeps_all_words(words):
    segs = resegment(words, max_chars=20)
    assert [w for s in segs for w in s.words] == words


def test_words_from_segments_spreads_time():
    ws = words_from_segments([Segment(0.0, 3.0, "aa bbbb")])
    assert [w.text for w in ws] == ["aa", "bbbb"]
    assert ws[0].end == pytest.approx(1.0) and ws[1].end == pytest.approx(3.0)


def test_words_from_segments_uses_existing_words():
    w = [Word(0, 1, "x")]
    assert words_from_segments([Segment(0, 1, "x", w)]) == w


def test_words_from_segments_empty_text():
    assert words_from_segments([Segment(0, 1, "  ")]) == []
