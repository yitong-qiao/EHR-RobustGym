"""Connect exact sampled tokens, tool observations, and terminal rewards to verl."""
import asyncio
import json
import multiprocessing
import os
import time
from pathlib import Path
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from evaluation.scoring import training_reward
from .episode import run_episode
from .generation import generate_with_retries
from .token_history import TokenHistory


async def receive(pipe, process):
    while not await asyncio.to_thread(pipe.poll, 0.1):
        if not process.is_alive():
            raise RuntimeError('The episode worker stopped before returning a result')
    return pipe.recv()


class EHRAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        reference = json.loads(kwargs['extra_info']['reference_json'])
        if reference['expected_status'] not in {'ANSWER', 'NO_ANSWER'}:
            raise ValueError('Invalid reference status')
        if reference.get('split') not in {'train', 'test'}:
            raise ValueError('The question must identify its training or test split')
        question = {k: reference[k] for k in ('item_id', 'user_question')}
        settings = dict(
            model=os.environ['EHR_MODEL_LABEL'], temperature=sampling_params['temperature'],
            max_input_tokens=65536, max_new_tokens=4096, max_steps=20,
            tokenizer_path=None, api_retries=0, reasoning_effort='default', thinking=False,
            schema_variant='star',
            database_path=os.environ['EHR_STAR_DUCKDB'],
        )
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe()
        process = context.Process(target=run_episode, args=(child, question, settings))
        process.start()
        child.close()
        history = TokenHistory(self.tokenizer)
        request_id = uuid4().hex
        generation_seconds = 0.0
        started = time.monotonic()
        try:
            while True:
                kind, payload = await receive(parent, process)
                if kind == 'complete':
                    result = payload
                    break
                if kind == 'error':
                    raise RuntimeError('Episode failed: ' + payload)
                if kind != 'generate':
                    raise RuntimeError('Unexpected episode message')
                history.extend_observation(payload)
                if len(history.tokens) > 65536:
                    parent.send({'error': 'context_length_exceeded'})
                    continue
                before = time.monotonic()
                output = await generate_with_retries(self.server_manager, {
                    'request_id': request_id, 'prompt_ids': list(history.tokens),
                    'sampling_params': dict(sampling_params, max_tokens=4096, logprobs=True),
                })
                generation_seconds += time.monotonic() - before
                ids = list(output.token_ids)
                if output.log_probs is None or len(output.log_probs) != len(ids):
                    raise RuntimeError('Rollout token log probabilities are required')
                input_tokens = len(history.tokens)
                history.append_response(ids, output.log_probs)
                parent.send({'content': self.tokenizer.decode(ids, skip_special_tokens=True),
                             'usage': {'input_tokens': input_tokens, 'completion_tokens': len(ids),
                                       'reasoning_tokens': 0,
                                       'finish_reason': 'length' if len(ids) == 4096 else 'stop'}})
        finally:
            parent.close()
            await asyncio.to_thread(process.join, 1)
            if process.is_alive():
                process.terminate()
                await asyncio.to_thread(process.join, 1)
        if result.get('run_error'):
            raise RuntimeError('Collection failed; no training reward is assigned')
        trajectory = {'reference': reference, 'result': result}
        score = await asyncio.to_thread(training_reward, trajectory)
        tokens = history.record()
        output_dir = os.environ.get('EHR_TRAJECTORY_OUTPUT')
        if output_dir:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f'{request_id}.json').write_text(json.dumps(
                dict(trajectory, tokens=tokens, reward=score), ensure_ascii=False) + '\n')
        return AgentLoopOutput(
            **{k: tokens[k] for k in ('prompt_ids', 'response_ids', 'response_mask', 'response_logprobs')},
            reward_score=score, num_turns=result['steps'],
            metrics={'generate_sequences': generation_seconds,
                     'tool_calls': time.monotonic() - started - generation_seconds},
            extra_fields={'reward_extra_info': {'task_success': score}},
        )
