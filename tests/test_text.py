from typing import Any

import pytest
from lm_eval.api.model import TemplateLM
from transformers import PreTrainedTokenizerBase

from helpers import id_tokenizer
from kvrelay.text import ModelText, chat_text, native_tokens


class _LM(TemplateLM):
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        super().__init__()
        self.tokenizer = tokenizer

    @property
    def eot_token_id(self) -> int:
        return 0

    def tok_encode(
        self, string: str, add_special_tokens: bool | None = None, **_: Any
    ) -> list[int]:
        return self.tokenizer.encode(string, add_special_tokens=False)

    def _loglikelihood_tokens(self, requests: Any, **_: Any) -> Any:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Any, disable_tqdm: bool = False) -> Any:
        raise NotImplementedError

    def generate_until(self, requests: Any, disable_tqdm: bool = False) -> Any:
        raise NotImplementedError


@pytest.mark.parametrize(
    ("context", "continuation"),
    [("Question: 2 + 2 =", " 4"), ("The capital of France is ", "Paris"), ("A:\n\n", "yes")],
)
def test_prompt_pair_splits_like_lm_eval(qwen: ModelText, context: str, continuation: str) -> None:
    expected = _LM(qwen.tokenizer)._encode_pair(context, continuation)  # pyright: ignore[reportPrivateUsage]
    assert qwen.prompt_pair(context, continuation) == expected


def test_chats_render_in_the_models_template(qwen: ModelText) -> None:
    messages = [{"role": "user", "content": "Hi"}]
    rendered = qwen.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    assert qwen.render(chat_text(messages) + "Answer:") == f"{rendered}Answer:"
    assert qwen.render("plain") == "plain"


def test_prompts_open_with_one_bos() -> None:
    text = ModelText(id_tokenizer(10, bos=True), [0])
    assert text.start == [11]
    assert text.prompt("5 7") == [11, 5, 7]
    assert text.prompt("<s> 5 7") == [11, 5, 7]
    assert text.prompt_pair("5 7", " 3") == ([11, 5, 7], [3])


def test_prompts_reuse_the_callers_cache() -> None:
    text = ModelText(id_tokenizer(10, bos=True), [0])
    cache: dict[str, list[int]] = {}
    text.prompt("5 7", cache).append(3)
    assert text.prompt("5 7", cache) == [11, 5, 7]
    assert cache == {"5 7": [11, 5, 7]}


def test_end_of_text_is_a_nonempty_stop_string(qwen: ModelText) -> None:
    assert qwen.eot_text == "<|im_end|>"
    assert ModelText(id_tokenizer(), [0]).eot_text == "<eos>"


def _chat_model() -> ModelText:
    tokenizer = id_tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}500 {{ m['content'] }} 501 {% endfor %}"
        "{% if add_generation_prompt %}502{% endif %}"
    )
    return ModelText(tokenizer, [0])


def test_content_spans_messages_that_hold_the_placeholder() -> None:
    text = _chat_model()
    turns = [
        {"role": "user", "content": "5 {content}"},
        {"role": "assistant", "content": "{{content}} 7"},
        {"role": "user", "content": "9"},
    ]
    chat = chat_text(turns)
    start, end = text.content(chat)
    assert text.render(chat)[start:end] == "5 {content} 501 500 {{content}} 7 501 500 9"
    with pytest.raises(ValueError, match="at least one message"):
        text.content(chat_text([]))


def test_scored_prompts_need_a_token_before_the_continuation() -> None:
    with pytest.raises(ValueError, match="no tokens"):
        ModelText(id_tokenizer(10), [0]).prompt_pair("  ", "3")
    assert ModelText(id_tokenizer(10, bos=True), [0]).prompt_pair("  ", "3") == ([11], [3])


def test_handoffs_search_the_stripped_context() -> None:
    text = ModelText(id_tokenizer(), [0])
    context = "5 \n\n7 9 \n\n"
    stripped = context.rstrip()
    ids = text.prompt(stripped)
    assert native_tokens(text, stripped, ids, False, "\n\n") == 2
    assert native_tokens(text, stripped, ids, False, r"(?<=\n\n)") == 2
    with pytest.raises(ValueError, match="to hand off at"):
        native_tokens(text, stripped, ids, False, "11")


def test_scored_chat_with_trailing_space_keeps_chat_suffix_native() -> None:
    tokenizer = id_tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}500 {{ m['content'] }} 501 {% endfor %}"
        "{% if add_generation_prompt %}502 503{% endif %}"
    )
    text = ModelText(tokenizer, [0])
    context = chat_text([{"role": "user", "content": "5 7"}]) + " "
    ids, _ = text.prompt_pair(context, "9")
    assert native_tokens(text, context.rstrip(), ids, True, None) == 3


def test_paired_transfer_returns_none_for_bos_only_capture() -> None:
    from kvrelay.text import Paired, transfer_alignment

    paired = Paired(
        source=[0, 10],
        target=[0, 20, 21],
        source_ends=[None, 5],
        target_ends=[None, 2, 5],
        text="hello",
    )
    assert paired.transfer(2) is None
    assert paired.transfer(3) is not None
    with pytest.raises(ValueError, match="can't transfer -1 tokens"):
        paired.transfer(-1)
    with pytest.raises(ValueError, match="can't transfer 4 tokens"):
        paired.transfer(4)
    text = ModelText(id_tokenizer(), [0])
    with pytest.raises(ValueError, match="can't transfer -1 tokens"):
        transfer_alignment(text, text, "5 7", None, -1)
    with pytest.raises(ValueError, match="can't transfer 3 tokens"):
        transfer_alignment(text, text, "5 7", None, 3)
