import pytest

from kllm.finetune import conversation_tokens


class FakeTokenizer:
    BOS = 1
    EOS = 2

    def encode(self, text):
        return list(text.encode("utf-8"))


def test_only_assistant_body_and_final_eos_are_targets():
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
    ids, mask = conversation_tokens(messages, FakeTokenizer())
    assert len(ids) == len(mask)
    assert mask[0] is False
    assert mask[-1] is True
    assert ids[-1] == FakeTokenizer.EOS


def test_user_final_message_does_not_add_assistant_eos():
    messages = [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Thanks"},
    ]
    ids, mask = conversation_tokens(messages, FakeTokenizer())
    assert ids[-1] != FakeTokenizer.EOS
    assert mask[-1] is False


def test_conversation_requires_assistant_response():
    with pytest.raises(ValueError, match="no assistant"):
        conversation_tokens([{"role": "user", "content": "Hi"}], FakeTokenizer())


def test_invalid_role_is_rejected():
    with pytest.raises(ValueError, match="Invalid message role"):
        conversation_tokens([{"role": "unknown", "content": "Hi"}], FakeTokenizer())


def test_empty_content_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        conversation_tokens([{"role": "assistant", "content": ""}], FakeTokenizer())


def test_malformed_message_is_rejected():
    with pytest.raises(ValueError, match="must be an object"):
        conversation_tokens(["not a message"], FakeTokenizer())
