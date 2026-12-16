import pytest

from helpers import VOCAB, id_tokenizer
from kvrelay.alignment import TokenAlignment, capture, ends, exact_pairs
from kvrelay.text import ModelText, Paired, chat_text, pair, transfer_alignment

# "unbelievable cats": un|believ|able| cats vs unbel|ievable| c|ats
SOURCE = [2, 8, 12, 17]
TARGET = [5, 12, 15, 17]


def test_matches_tokens_ending_together() -> None:
    assert exact_pairs(SOURCE, TARGET) == [(2, 1), (3, 3)]


def test_unmatched_tokens_take_the_latest_match() -> None:
    assert capture(SOURCE, TARGET) == (4, [0, 2, 2, 3])
    assert capture(SOURCE, TARGET[:2]) == (3, [0, 2])


def test_special_tokens_never_match() -> None:
    assert ends([(0, 0), (0, 2), (2, 8)]) == [None, 2, 8]
    assert capture([None, 2, 8], [None, 8]) == (3, [0, 2])


def test_tokens_without_an_end_are_captured_only_before_the_cut() -> None:
    source = [None, 2, None, 8, 12, None, 15]
    assert capture(source, [None, 8]) == (4, [0, 3])
    assert capture(source, [None, 15]) == (7, [0, 6])


def test_one_tokenization_aligns_to_itself() -> None:
    assert capture(SOURCE, SOURCE) == (4, [0, 1, 2, 3])


def test_alignment_is_the_identity_for_one_tokenizer(qwen: ModelText) -> None:
    text = "The quick brown fox jumps over the lazy dog. Then it naps."
    ids = qwen.prompt(text)
    transferred = len(ids) - 3
    aligned = transfer_alignment(qwen, qwen, text, None, transferred)
    assert aligned == TokenAlignment(tuple(ids), transferred, 0, tuple(range(transferred)))


def test_content_spans_the_message(qwen: ModelText) -> None:
    message = "What is 2 + 2?"
    chat = chat_text([{"role": "user", "content": message}])
    start, end = qwen.content(chat + "Answer:")
    assert qwen.render(chat + "Answer:")[start:end] == message


def test_pair_reads_the_targets_text() -> None:
    source, target = ModelText(id_tokenizer(), [0]), ModelText(id_tokenizer(bos=True), [0])
    ids = [VOCAB + 1, 5, 7, 9]
    paired = pair(source, target, ids)
    assert paired is not None
    assert paired.source == [5, 7, 9]
    assert paired.head == 1
    assert paired.pairs() == [(0, 1), (1, 2), (2, 3)]
    assert paired.transfer(3) == TokenAlignment((5, 7, 9), 2, 1, (0, 1))
    assert pair(source, target, [5, 7, 9]) == paired
    templated = pair(source, target, [VOCAB + 1, 5, VOCAB, 7])
    assert templated.target == [VOCAB + 1, 5, VOCAB, 7]
    assert templated.pairs() == [(0, 1), (1, 2), (2, 3)]
    with pytest.raises(ValueError, match="twice"):
        pair(source, target, [VOCAB + 1, VOCAB + 1, 5])


def test_transfers_that_capture_nothing_have_no_alignment() -> None:
    paired = Paired([1, 2], [3, 4, 5], [5, 9], [3, 5, 9], "hello world")
    assert paired.transfer(1) is None
    assert paired.transfer(2) == TokenAlignment((1, 2), 1, 0, (0, 0))
    opening = Paired([1], [7, 8], [5], [None, None], "hello")
    assert opening.head == 2
    assert opening.transfer(2) is None


def test_identity_alignments_fit_their_prompt() -> None:
    assert TokenAlignment.identity([4, 5, 6], 2) == TokenAlignment((4, 5), 2, 0, (0, 1))
    with pytest.raises(ValueError, match="can't transfer"):
        TokenAlignment.identity([4, 5, 6], 4)
    text = ModelText(id_tokenizer(), [0])
    with pytest.raises(ValueError, match="can't transfer"):
        transfer_alignment(text, text, "5 7 9", None, 4)


def test_stripped_source_preserves_alignment_namespace() -> None:
    from kvrelay.engine.relay import _alignment_namespace

    prefix = (10, 20, 30)
    full = TokenAlignment((10, 20, 30, 40), 3, 1, (0, 2))
    stripped = full.stripped_source()
    assert stripped.source == ()
    assert stripped.source_digest is not None
    assert _alignment_namespace(prefix, stripped) == _alignment_namespace(prefix, full)
    assert stripped.stripped_source() == stripped

    ident = TokenAlignment.identity((10, 20, 30, 40), 3)
    assert _alignment_namespace(prefix, ident) is None
    assert _alignment_namespace(prefix, ident.stripped_source()) is None
