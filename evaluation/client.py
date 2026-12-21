"""Minimal OpenAI-compatible client; configuration comes from the caller's shell."""
import random
import re
import time
from types import SimpleNamespace


class ModelClient:
    def __init__(self, args):
        from openai import OpenAI
        self.client = OpenAI(max_retries=0)
        self.args = args
        self.retries = None
        self.error_types = []

    def __call__(self, messages):
        args = self.args
        model = args.model.lower()
        if 'gemma-2' in model and messages[0]['role'] == 'system':
            messages = [dict(message) for message in messages]
            messages[1]['content'] = messages[0]['content'] + '\n\n' + messages[1]['content']
            messages = messages[1:]
        request = dict(model=args.model, messages=messages, n=1, logprobs=False)
        gpt5 = re.search(r'gpt-5\.|gpt-5-', model) is not None
        reasoning_model = gpt5 or re.search(r'\bo[134]', model) is not None
        if reasoning_model:
            request['max_completion_tokens'] = args.max_new_tokens
        else:
            request['max_tokens'] = args.max_new_tokens
        if args.temperature is not None and (not reasoning_model or gpt5):
            request['temperature'] = args.temperature
        thinking = args.thinking
        if thinking is None and 'qwen3' in model:
            thinking = True
        if not reasoning_model and thinking is not None:
            extra = {'enable_thinking': thinking,
                     'chat_template_kwargs': {'enable_thinking': thinking}}
            if model.startswith('claude-') and thinking is False:
                extra = {'thinking': {'type': 'disabled'}}
            if model.startswith(('kimi-k2.5', 'deepseek-v')):
                extra['thinking'] = {'type': 'enabled' if thinking else 'disabled'}
                extra['chat_template_kwargs']['thinking'] = thinking
            request['extra_body'] = extra
            if thinking:
                request['top_p'] = 0.95
        if args.reasoning_effort != 'default':
            request['reasoning_effort'] = args.reasoning_effort
        if model.startswith(('kimi-k3', 'glm-5.2')):
            request.pop('extra_body', None)
            if args.thinking is not None:
                setting = {'type': 'enabled' if args.thinking else 'disabled'}
                if model.startswith('glm') and args.thinking:
                    setting['clear_thinking'] = False
                request['extra_body'] = {'thinking': setting}
        elif model.startswith('gemini') and args.thinking is not None:
            request.pop('extra_body', None)
            if not args.thinking:
                request['reasoning_effort'] = 'none'
        response = self._request(request)
        choice = response.choices[0]
        message_missing = choice.message is None
        usage = response.usage
        details = getattr(usage, 'completion_tokens_details', None)
        return SimpleNamespace(content=getattr(choice.message, 'content', None) or '',
                               reasoning_content=getattr(choice.message, 'reasoning_content', None)), {
            'input_tokens': getattr(usage, 'prompt_tokens', None),
            'completion_tokens': getattr(usage, 'completion_tokens', None),
            'reasoning_tokens': getattr(details, 'reasoning_tokens', 0),
            'finish_reason': choice.finish_reason,
            'response_model': response.model,
            'provider_message_missing': message_missing,
        }

    def _request(self, request):
        from openai import OpenAIError
        self.error_types = []
        for attempt in range(self.args.api_retries + 1):
            self.retries = attempt + 1
            try:
                response = self.client.chat.completions.create(**request)
                if not response.choices:
                    raise OpenAIError('Provider returned no completion choice')
                choice = response.choices[0]
                if choice.message is None and choice.finish_reason is None:
                    raise OpenAIError('Provider returned no message or termination reason')
                return response
            except OpenAIError as exc:
                self.error_types.append(type(exc).__name__)
                status = getattr(exc, 'status_code', None)
                if status in (400, 401, 403, 404) or attempt == self.args.api_retries:
                    # The agent recognizes context limits and stores only the error type.
                    raise
                delay = min(10 * 2 ** attempt, 120) + random.uniform(0, 5) if status == 429 else 10
                time.sleep(delay)
