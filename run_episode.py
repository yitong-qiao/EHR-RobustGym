"""Interact with one EHR-RobustGym question; no model service is required."""
from __future__ import annotations

import argparse
import json
import os
import sys

from ehr_gym.agent.parser import parse_llm_response
from ehr_gym.agent.prompt import DynamicPrompt
from ehr_gym.agent.render import render_system_prompt
from ehr_gym.env.base import EHREnv
from ehr_gym.env.task.evidence_contract import EvidenceContractTask


class Episode:
    """Model-visible interface over the unchanged SQL/Python execution environment."""

    def __init__(self, questions, index=0, schema_variant="star"):
        self.env = EHREnv(
            task_entrypoint=EvidenceContractTask,
            task_kwargs={"data_path": str(questions), "schema_variant": schema_variant},
        )
        try:
            obs, _ = self.env.reset(index)
            self.system_prompt = render_system_prompt(DynamicPrompt(), ["execute_code"], obs)
            self.question = obs["info"]["task_goal"]
        except Exception:
            self.env.close()
            raise
        self.turns = 0
        self.done = False

    def step(self, response):
        if self.done:
            raise RuntimeError("The episode has ended")
        self.turns += 1
        try:
            action, params = parse_llm_response(response)
            if action not in {"execute_code", "submit"}:
                raise ValueError("Only execute_code and final submission are available")
        except ValueError as error:
            obs = {"type": "format_error", "env_message": str(error)}
            terminated = False
        else:
            obs, _, terminated, _, _ = self.env.step(action, **params)
        self.done = terminated or self.turns >= 20
        return {
            "observation": obs,
            "turn": self.turns,
            "done": self.done,
            "stop_reason": "submitted" if terminated else "turn_limit" if self.done else None,
            "score": None,
        }

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, help="Question JSONL file")
    parser.add_argument("--database", required=True, help="Local DuckDB file")
    parser.add_argument("--index", type=int, default=0, help="Zero-based question index")
    args = parser.parse_args()
    os.environ["EHR_STAR_DUCKDB"] = args.database
    episode = Episode(args.questions, args.index)
    try:
        print(json.dumps({"system": episode.system_prompt, "user": episode.question}), flush=True)
        # Each input line is a JSON string containing one complete model response.
        for line in sys.stdin:
            response = json.loads(line)
            if not isinstance(response, str):
                raise ValueError("Each input line must be a JSON string")
            result = episode.step(response)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if result["done"]:
                break
    finally:
        episode.close()


if __name__ == "__main__":
    main()
