"""Count complete local inputs or use the API's reported input usage."""
from functools import lru_cache


@lru_cache(maxsize=16)
def load_tokenizer(model, tokenizer_path=None):
    if tokenizer_path:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(tokenizer_path), "native_chat_template"
    # API providers need not expose their tokenizer or chat serialization.
    # Their returned input usage is checked before accepting the response.
    return None, "api_usage_response_acceptance"


def count_input_tokens(messages, model, tokenizer_path=None, thinking=None):
    tokenizer, method = load_tokenizer(model, tokenizer_path)
    if method == "api_usage_response_acceptance":
        return None
    kwargs = {} if thinking is None else {"enable_thinking": thinking}
    return len(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **kwargs
    ))


def reported_input_tokens(cost):
    count = cost.get("input_tokens")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("API input-token usage is missing or invalid")
    return count
