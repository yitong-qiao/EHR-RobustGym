"""Exact sampled-token history retained from the training implementation."""

class TokenHistory:
    """Keep the exact sampled prefix; observations and template text have zero loss."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.prompt = []
        self.tokens = []
        self.mask = []
        self.logprobs = []
        self.turns = []

    def extend_observation(self, messages):
        if not self.tokens:
            self.prompt = list(self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
            self.tokens = list(self.prompt)
            return
        assert messages[-1]["role"] == "user"
        text = self.tokenizer.apply_chat_template(
            [messages[-1]], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if self.tokenizer.bos_token and text.startswith(self.tokenizer.bos_token):
            # Some single-message templates insert BOS and a system header.
            full = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            previous = self.tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=False, enable_thinking=False)
            assert full.startswith(previous), 'Chat template changed the preceding messages'
            suffix = full[len(previous):]
        else:
            # Preserve the chat-template continuation after the previous response.
            suffix = "\n" + text
        if self.tokens[-1] != self.tokenizer.eos_token_id:
            suffix = self.tokenizer.eos_token + suffix
        ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        self.tokens.extend(ids)
        self.mask.extend([0] * len(ids))
        self.logprobs.extend([0.0] * len(ids))

    def append_response(self, token_ids, logprobs):
        start = len(self.tokens)
        self.tokens.extend(token_ids)
        self.mask.extend([1] * len(token_ids))
        self.logprobs.extend(logprobs if logprobs is not None else [0.0] * len(token_ids))
        self.turns.append({"start": start, "end": len(self.tokens)})

    def record(self):
        end = self.turns[-1]["end"]
        response_ids = self.tokens[len(self.prompt):end]
        mask = self.mask[:len(response_ids)]
        assert len(response_ids) == len(mask) and sum(mask) > 0
        return {"prompt_ids": self.prompt, "response_ids": response_ids,
                "response_mask": mask, "sampled_turns": self.turns,
                "response_logprobs": self.logprobs[:len(mask)]}
