"""Research agent loop with an explicitly supplied model client."""
import time
from typing import Any, Dict, Tuple
from ehr_gym.agent.prompt import DynamicPrompt
from ehr_gym.agent.parser import parse_llm_response
from ehr_gym.agent.render import render_system_prompt
from ehr_gym.agent.token_budget import count_input_tokens, reported_input_tokens


def make_system_message(content):
    return {"role": "system", "content": content}


def make_user_message(content):
    return {"role": "user", "content": content}


def make_assistant_message(content):
    return {"role": "assistant", "content": content}


class EHRAgent:
    """Interact with the EHR environment using an LLM."""
    def __init__(self, agent_config, permitted_actions, model_client):
        self.llm_config = agent_config['llm']
        self.llm = model_client
        self.conversation_history = []
        self.prompt = DynamicPrompt()
        self.parser = parse_llm_response
        self.cost = []
        self.permitted_actions = permitted_actions
        self.context_length_exceeded = False
        self.model_call_trace = []
        self.model_response_trace = []
        self.rejected_model_response_trace = []
        self.input_token_trace = []

    def act(self, obs: Any) -> Tuple[str, Dict[str, Any]]:
        """Return the next agent action and its arguments."""
        if self.conversation_history == []:
            system_msg = render_system_prompt(
                self.prompt, self.permitted_actions, obs
            )
            user_msg = obs['info']['task_goal']
            if self.llm_config["model_type"] == 'vLLM':
                user_msg = make_user_message(content=system_msg+'\n'+user_msg)
            else:
                system_msg = make_system_message(content=system_msg)
                self.conversation_history.append(system_msg)
                user_msg = make_user_message(content=user_msg)
            self.conversation_history.append(user_msg)
        else:
            user_msg = obs.get('env_message', str(obs))
            # Empty observations need a nonempty message for the model API.
            if not user_msg or not user_msg.strip():
                user_msg = "(No output)"
            user_msg = make_user_message(content=user_msg)
            self.conversation_history.append(user_msg)
        try:
            if self.llm_config.get("enforce_input_budget", False):
                input_tokens = count_input_tokens(
                    self.conversation_history, self.llm_config["model_name"],
                    self.llm_config.get("tokenizer_path"),
                    self.llm_config.get("enable_thinking"),
                )
                if input_tokens is not None:
                    self.input_token_trace.append(input_tokens)
                    if input_tokens > self.llm_config["max_input_tokens"]:
                        self.context_length_exceeded = True
                        return "error: context_length_exceeded", {}
            call_started = time.monotonic()
            call_succeeded = False
            call_error_type = None
            try:
                raw_response, cost = self.llm(self.conversation_history)
                call_succeeded = True
            except Exception as error:
                call_error_type = type(error).__name__
                raise
            finally:
                self.model_call_trace.append({
                    "seconds": round(time.monotonic() - call_started, 6),
                    "attempts": getattr(self.llm, "retries", None),
                    "error_types": list(getattr(self.llm, "error_types", [])),
                    "succeeded": call_succeeded,
                    "error_type": call_error_type,
                })
            if (self.llm_config.get("enforce_input_budget", False)
                    and not self.llm_config.get("tokenizer_path")):
                input_tokens = reported_input_tokens(cost)
                self.input_token_trace.append(input_tokens)
                if input_tokens > self.llm_config["max_input_tokens"]:
                    # Retain incurred usage, but never expose an over-budget
                    # response to the parser, environment, or scoring trace.
                    self.cost.append(cost)
                    self.rejected_model_response_trace.append({
                        "reasoning_content": getattr(raw_response, "reasoning_content", None),
                        "content": raw_response.content or "",
                        "usage": dict(cost),
                        "rejection_reason": "input_budget",
                    })
                    self.context_length_exceeded = True
                    return "error: context_length_exceeded", {}
            response = raw_response.content or ""
            reasoning_content = getattr(raw_response, "reasoning_content", None)
        except Exception as error:
            message = str(error)
            if (
                "longer than the model's context length" in message
                or "maximum context length" in message
                or "context_length_exceeded" in message
                or "Requested token count exceeds" in message
            ):
                self.context_length_exceeded = True
            return f"error: model_call: {type(error).__name__}", {}

        self.model_response_trace.append(
            {"reasoning_content": reasoning_content, "content": response,
             "usage": dict(cost)}
        )
        self.cost.append(cost)
        assistant_message = make_assistant_message(content=response)
        if reasoning_content and self.llm_config.get("enable_thinking") is True:
            assistant_message["reasoning_content"] = reasoning_content
        self.conversation_history.append(assistant_message)
        try:
            return self.parser(response)
        except Exception as error:
            return f"error: model_protocol: {type(error).__name__}: {error}", {}
