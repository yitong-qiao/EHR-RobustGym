"""Collect trajectories using the research interaction and budget protocol."""
import argparse
import os
import re
import time
from ehr_gym.agent.base import EHRAgent
from ehr_gym.env.base import EHREnv
from ehr_gym.env.task.evidence_contract import EvidenceContractTask


def agent_config(args: argparse.Namespace) -> dict:
    return {
        "llm": {
            "model_type": "OpenAI",
            "model_name": args.model,
            "max_total_tokens": args.max_input_tokens + args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "tokenizer_path": args.tokenizer_path,
            "enforce_input_budget": True,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": None,
            "max_retry": args.api_retries,
            "reasoning_effort": args.reasoning_effort,
            "enable_thinking": args.thinking,
        }
    }


def make_env(args: argparse.Namespace) -> EHREnv:
    if args.database_path:
        os.environ["EHR_STAR_DUCKDB"] = args.database_path
    return EHREnv(
        task_entrypoint=EvidenceContractTask,
        task_kwargs={
            "data_path": args.data_path,
            "mode": "test",
            "schema_variant": args.schema_variant,
            "prompt_variant": getattr(args, 'prompt_variant', 'baseline'),
        },
    )


def evaluate_one(args: argparse.Namespace, task_index: int, execution_record_path=None, model_client=None) -> dict:
    started = time.monotonic()
    env = make_env(args)
    agent = EHRAgent(agent_config(args), EvidenceContractTask.permitted_actions, model_client)
    steps = 0
    code_errors = 0
    backend_failures = 0
    context_exhausted = False
    tool_execution_trace = []
    interaction_trace = []
    submission = ""
    terminated = False
    run_error: str | None = None
    item_id = f"task_{task_index:06d}"
    turn_limit_reached = False
    try:
        obs, reset_info = env.reset(task_index)
        env.execution_record_path = execution_record_path
        item_id = reset_info["task_info"]["item_id"]
        for _ in range(args.max_steps):
            response_count = len(agent.model_response_trace)
            action, params = agent.act(obs)
            steps += len(agent.model_response_trace) - response_count
            if agent.context_length_exceeded:
                context_exhausted = True
                action, params = "submit", {"answer": ""}
            elif len(agent.model_response_trace) == response_count:
                backend_failures += 1
                run_error = str(action)
                action, params = "submit", {"answer": ""}
            protocol_error = action.startswith("error: model_protocol:")
            event = {
                "step": steps,
                "model_response_index": len(agent.model_response_trace) - 1 if len(agent.model_response_trace) > response_count else None,
                "action": "invalid_response" if protocol_error else action,
                "tool_format_error": protocol_error and bool(re.search(r'"action"\s*:', agent.model_response_trace[-1]["content"])),
                "status": None,
            }
            interaction_trace.append(event)
            obs, _, terminated, _, _ = env.step(action, **params)
            event.update(observation_type=obs.get("type"), status=obs.get("status"),
                         error_type=obs.get("execution_error_type"),
                         execution_seconds=obs.get("execution_seconds"),
                         queue_wait_seconds=obs.get("queue_wait_seconds"),
                         timed_out=obs.get("execution_timed_out", False))
            if action == "execute_code":
                tool_execution_trace.append({"step": steps, "execution_seconds": obs.get("execution_seconds"), "queue_wait_seconds": obs.get("queue_wait_seconds"), "timed_out": obs.get("execution_timed_out", False)})
            if obs.get("type") in {"compile_error", "error_message"}:
                code_errors += 1
            if action == "submit":
                submission = str(params.get("answer", ""))
            if terminated:
                break
        turn_limit_reached = not terminated
        if turn_limit_reached:
            # The last executed action still produced an observation, even when
            # the action budget leaves no subsequent model turn to append it.
            agent.conversation_history.append({
                "role": "tool", "content": obs.get("env_message") or "(No output)"
            })
            _, _, terminated, _, _ = env.step("submit", answer="")

    except (Exception, SystemExit) as error:
        run_error = type(error).__name__
    finally:
        # Preserve acquisitions even if a later model request or environment step fails.
        try:
            result = {
                "completed": bool(terminated and run_error is None),
                "run_error": run_error,
                "item_id": item_id,
                "pair_id": env.task.item.get("pair_id"),
                "tool_feedback_format": env.task.tool_feedback_format,
                "answer_format": env.task.answer_format,
                "submission": submission,
                "successful_tool_calls": env.task.successful_tool_calls,
                "steps": steps,
                "code_errors": code_errors,
                "backend_failures": backend_failures,
                "context_exhausted": context_exhausted,
                "termination_reason": (
                    "input_budget" if context_exhausted else
                    "model_error" if run_error else
                    "turn_limit" if turn_limit_reached else "submitted"
                ),
                "interaction_trace": interaction_trace,
                "model_call_trace": list(agent.model_call_trace),
                "tool_execution_trace": tool_execution_trace,
                "execution_record": env.execution_recorder.export() if env.execution_recorder is not None else None,
                "has_tool_timeout": any(event["timed_out"] for event in tool_execution_trace),
                "tool_timeout_count": sum(event["timed_out"] for event in tool_execution_trace),
                "input_token_trace": list(agent.input_token_trace),
                # Sum reported usage; retain missing counts and raw per-call usage.
                "prompt_tokens": sum(x["input_tokens"] for x in agent.cost if x["input_tokens"] is not None),
                "completion_tokens": sum(x["completion_tokens"] for x in agent.cost if x["completion_tokens"] is not None),
                "reasoning_tokens": sum(x.get("reasoning_tokens", 0) for x in agent.cost if x.get("reasoning_tokens", 0) is not None),
                "token_usage_missing_calls": {
                    field: sum(x.get(field) is None for x in agent.cost)
                    for field in ("input_tokens", "completion_tokens", "reasoning_tokens")
                },
                "agent_trace": list(agent.conversation_history),
                "model_response_trace": list(agent.model_response_trace),
                "rejected_model_response_trace": list(agent.rejected_model_response_trace),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        finally:
            env.close()
    return result
