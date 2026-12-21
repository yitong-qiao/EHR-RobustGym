"""Execute tools in a child process and return model requests to the rollout worker."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace


class PipeModel:
    retries = 1
    error_types = []

    def __init__(self, pipe):
        self.pipe = pipe

    def __call__(self, messages):
        self.pipe.send(('generate', messages))
        reply = self.pipe.recv()
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        return SimpleNamespace(content=reply['content'], reasoning_content=None), reply['usage']


def run_episode(pipe, question, settings):
    # The child receives only the question; reference answers stay in the parent.
    for key in list(os.environ):
        if any(part in key.upper() for part in ('API_KEY', 'BASE_URL', 'TOKEN', 'SECRET', 'PASSWORD')):
            os.environ.pop(key)
    os.environ.pop('EHR_REFERENCES', None)
    os.environ['EHR_TOOL_FEEDBACK_FORMAT'] = 'text'
    os.environ['EHR_ANSWER_FORMAT'] = 'text'
    try:
        from evaluation.harness import evaluate_one
        with tempfile.TemporaryDirectory(prefix='ehr_episode_') as folder:
            questions = Path(folder) / 'question.jsonl'
            questions.write_text(json.dumps(question) + '\n')
            args = SimpleNamespace(**settings, data_path=str(questions))
            result = evaluate_one(args, 0, model_client=PipeModel(pipe))
        pipe.send(('complete', result))
    except BaseException as exc:
        pipe.send(('error', type(exc).__name__))
    finally:
        pipe.close()
