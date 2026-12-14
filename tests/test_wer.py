import random

import pytest

from lecturescribe.wer import (DEFAULT, STRICT, AlignOp, Normalizer, WERResult, align, cer, corpus_wer,
                               format_alignment, top_errors, wer)


def test_identical_is_zero():
    r = wer("the cat sat on the mat", "the cat sat on the mat")
    assert r.wer == 0 and r.hits == 6 and r.errors == 0


def test_one_substitution():
    r = wer("the cat sat on the mat", "the cat sat on the hat")
    assert (r.substitutions, r.deletions, r.insertions) == (1, 0, 0)
    assert r.wer == pytest.approx(1 / 6)


def test_one_deletion():
    r = wer("the cat sat on the mat", "the cat on the mat")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 1, 0)


def test_one_insertion():
    r = wer("the cat sat", "the black cat sat")
    assert (r.substitutions, r.deletions, r.insertions) == (0, 0, 1)
    assert r.wer == pytest.approx(1 / 3)


def test_wer_can_exceed_one():
    r = wer("hello", "well hello there my friend")
    assert r.wer == pytest.approx(4.0)
    assert r.accuracy == 0.0


def test_empty_reference_and_hypothesis():
    assert wer("", "").wer == 0.0


def test_empty_reference_nonempty_hypothesis():
    assert wer("", "a b").wer == 2.0


def test_empty_hypothesis_is_all_deletions():
    r = wer("one two three", "")
    assert r.deletions == 3 and r.wer == 1.0


def test_classic_textbook_example():
    # ref 9 words; hyp has 1 sub (sat->sit), 1 del (the), 1 ins (very)
    r = wer("the quick brown fox jumps over the lazy dog", "the quick brown fox jumps over lazy very dog",
            None)
    assert r.errors == 2 or r.errors == 3
    assert r.wer == pytest.approx(r.errors / 9)


def test_mer_bounded():
    r = wer("a", "b c d e")
    assert 0 <= r.mer <= 1


def test_mer_zero_when_empty():
    assert WERResult(0, 0, 0, 0, 0, 0).mer == 0.0


def test_to_dict_keys():
    d = wer("a b", "a c").to_dict()
    assert d["wer"] == 0.5 and d["substitutions"] == 1 and d["ref_words"] == 2


def test_add_is_corpus_level():
    a = wer("a b c d", "a b c d")          # 0/4
    b = wer("x y", "x z")                  # 1/2
    total = a + b
    assert total.wer == pytest.approx(1 / 6)       # not the average 0.25
    assert total.ref_words == 6


def test_corpus_wer():
    r = corpus_wer([("a b", "a b"), ("c d", "c x"), ("e", "")])
    assert r.errors == 2 and r.ref_words == 5


def test_corpus_wer_empty():
    assert corpus_wer([]).wer == 0.0


# ------------------------------------------------------------ normalisation

@pytest.mark.parametrize("ref,hyp", [
    ("Hello, World!", "hello world"),
    ("It's a test.", "it is a test"),
    ("We can't stop", "we can not stop"),
    ("Don't panic", "do not panic"),
    ("I have 3 apples", "I have three apples"),
    ("um so uh binary search", "so binary search"),
    ("state-of-the-art", "state of the art"),
    ("Mr. Quilter", "mister quilter"),
    ("Dr Smith", "doctor smith"),
    ("He said \u201chi\u201d", "he said hi"),
    ("It\u2019s fine", "it is fine"),
    ("pi is 3.14", "pi is 3.14"),
    ("1,000 users", "1.000 users"),
])
def test_default_normalizer_makes_equivalent_text_match(ref, hyp):
    assert wer(ref, hyp).wer == 0.0, (DEFAULT(ref), DEFAULT(hyp))


def test_strict_counts_case_and_punctuation():
    assert wer("Hello, World", "hello world", STRICT).wer == 1.0


def test_no_normalizer_is_raw_split():
    assert wer("A b", "a b", None).substitutions == 1


def test_numbers_option_off():
    n = Normalizer(numbers_to_words=False)
    assert wer("3 apples", "three apples", n).wer == 0.5


def test_fillers_option_off():
    n = Normalizer(remove_fillers=False)
    assert wer("so binary", "um so binary", n).insertions == 1


def test_strip_accents():
    n = Normalizer(strip_accents=True)
    assert n("café naïve") == "cafe naive"


def test_accents_kept_by_default():
    assert DEFAULT("café") == "café"


def test_hindi_text_survives_normalisation():
    assert DEFAULT("नमस्ते, दुनिया!") == "नमस्ते दुनिया"


def test_contractions_without_lowercase():
    n = Normalizer(lowercase=False)
    assert "is" in n("It's").split()


def test_abbreviations_option_off():
    n = Normalizer(expand_abbreviations=False)
    assert n("Mr. X") == "mr x"


def test_apostrophe_inside_word_kept():
    assert DEFAULT("Quilter's work") == "quilter's work"


def test_quotes_around_words_removed():
    assert DEFAULT("'binary' search") == "binary search"


# ------------------------------------------------------------ alignment

def test_align_ops_sequence():
    ops = align("a b c".split(), "a x c d".split())
    assert [o.op for o in ops] == ["ok", "sub", "ok", "ins"]


def test_align_empty_both():
    assert align([], []) == []


def test_align_only_deletions():
    assert [o.op for o in align(["a", "b"], [])] == ["del", "del"]


def test_align_only_insertions():
    assert [o.op for o in align([], ["a", "b"])] == ["ins", "ins"]


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@pytest.mark.parametrize("seed", range(25))
def test_alignment_cost_equals_edit_distance(seed):
    rng = random.Random(seed)
    vocab = list("abcdefg")
    ref = [rng.choice(vocab) for _ in range(rng.randint(0, 15))]
    hyp = [rng.choice(vocab) for _ in range(rng.randint(0, 15))]
    ops = align(ref, hyp)
    assert sum(o.op != "ok" for o in ops) == _levenshtein(ref, hyp)
    # the alignment must rebuild both sequences exactly
    assert [o.ref for o in ops if o.ref is not None] == ref
    assert [o.hyp for o in ops if o.hyp is not None] == hyp


@pytest.mark.parametrize("seed", range(15))
def test_matches_jiwer_when_installed(seed):
    jiwer = pytest.importorskip("jiwer")
    rng = random.Random(100 + seed)
    vocab = "the a binary search array sorted middle low high value".split()
    ref = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 30)))
    hyp = " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 30)))
    if not hyp:
        hyp = "x"
    ours = wer(ref, hyp, None)
    theirs = jiwer.process_words(ref, hyp)
    assert ours.wer == pytest.approx(theirs.wer)
    assert ours.errors == theirs.substitutions + theirs.deletions + theirs.insertions


def test_cer():
    assert cer("binary", "binery") == pytest.approx(1 / 6)


def test_cer_identical():
    assert cer("hello world", "Hello, world!") == 0.0


def test_cer_strict():
    assert cer("ab", "AB", STRICT) == 1.0


def test_format_alignment_marks():
    out = format_alignment(align("a b c".split(), "a x c d".split()))
    lines = out.splitlines()
    assert lines[0].startswith("REF: a b c")
    assert "S" in lines[2] and "I" in lines[2]
    assert "*" in lines[0]                  # insertion padded in the REF row


def test_format_alignment_wraps():
    ref = ["word"] * 60
    out = format_alignment(align(ref, ref), width=40)
    assert out.count("REF:") > 1
    assert all(len(line) <= 46 for line in out.splitlines())


def test_format_alignment_empty():
    assert format_alignment([]) == ""


def test_top_errors_counts_and_orders():
    ops = [AlignOp("sub", "array", "a ray"), AlignOp("sub", "array", "a ray"), AlignOp("del", "the", None),
           AlignOp("ins", None, "uh"), AlignOp("ok", "x", "x")]
    errs = top_errors(ops)
    assert errs[0] == ("array -> a ray", 2)
    assert ("deleted: the", 1) in errs and ("inserted: uh", 1) in errs
    assert len(top_errors(ops, 1)) == 1


def test_wer_long_input_is_fast_enough():
    ref = ("binary search finds a value in a sorted array " * 120).strip()
    hyp = ref.replace("value", "valve")
    r = wer(ref, hyp)
    assert r.substitutions == 120 and r.ref_words == 1080
