import contextlib
import fcntl
import tempfile
import os
from pathlib import Path
import io
import re
import json
import time
import signal
import threading
import traceback
import pandas as pd
from abc import ABC
from collections.abc import Callable
import gymnasium as gym
from ehr_gym.env.task.base import AbstractEHRTask
from ehr_gym.env.spaces import AnyDict, Float, Unicode
from ehr_gym.env.chat import Chat


def redact_runtime_paths(text: str, database_path: str | None = None) -> str:
    """Mask the database path before matching other paths that may appear in tool output."""
    if database_path:
        text = text.replace(os.path.abspath(database_path), "<runtime path>")
    return re.sub(r"/(?:ossfs|mnt|opt|root|home|tmp|usr|Users|var|private|Volumes|dev/shm)/[^\s\"'<>]+",
                  "<runtime path>", text)


def _visible_execution_error(error):
    """Keep agent-code locations and the error without framework paths."""
    message = "".join(traceback.format_exception_only(type(error), error))
    agent_frames = [frame for frame in traceback.extract_tb(error.__traceback__)
                    if frame.filename == "<agent-code>"]
    if agent_frames:
        message = "\n".join(f"Agent code, line {frame.lineno}, in {frame.name}"
                            for frame in agent_frames) + "\n" + message
    return redact_runtime_paths(message, os.environ.get("EHR_STAR_DUCKDB")).strip()


def _visible_execution_output(output):
    output = redact_runtime_paths(output, os.environ.get("EHR_STAR_DUCKDB"))
    limit = 50000
    if len(output) <= limit:
        return output.strip() or "(No output)"
    omitted = len(output) - limit
    return (output[:35000] + f"\n[Output truncated: {omitted} characters omitted.]\n"
            + output[-15000:])


TOOL_EXECUTION_SECONDS = 120
HOST_TOOL_SLOTS = int(os.environ.get("EHR_TOOL_SLOTS", "16"))


@contextlib.contextmanager
def _duckdb_connection_calls(tracker):
    """Keep module-level queries on the supplied tracked connection."""
    import duckdb
    from ehr_gym.env.execution_record import RecordedDuckDB
    originals = {}
    def routed(name, original):
        def call(*args, **kwargs):
            connection = kwargs.get("connection")
            if isinstance(connection, (type(tracker), RecordedDuckDB)):
                kwargs.pop("connection")
                return getattr(connection, name)(*args, **kwargs)
            return original(*args, **kwargs)
        return call
    try:
        if tracker is not None:
            for name in ("execute", "executemany", "sql", "query", "from_query"):
                original = getattr(duckdb, name)
                originals[name] = original
                setattr(duckdb, name, routed(name, original))
        yield
    finally:
        for name, original in originals.items():
            setattr(duckdb, name, original)


@contextlib.contextmanager
def _tool_execution_slot():
    """Share execution slots across model processes; queue time is not execution time."""
    directory = Path(tempfile.gettempdir()) / "ehr_robustgym_tool_slots"
    directory.mkdir(exist_ok=True)
    started = time.monotonic()
    handle = None
    while handle is None:
        for offset in range(HOST_TOOL_SLOTS):
            slot = (os.getpid() + offset) % HOST_TOOL_SLOTS
            candidate = (directory / str(slot)).open('a')
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
            else:
                handle = candidate
                break
        if handle is None:
            time.sleep(0.05)
    try:
        yield time.monotonic() - started
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


@contextlib.contextmanager
def _tool_execution_deadline(execution_globals, seconds, recorder=None):
    """Interrupt native DuckDB queries and Python execution at one deadline."""
    expired = threading.Event()
    def interrupt_queries():
        expired.set()
        connections = list(execution_globals.get("_ehrbound_connections", []))
        raw = execution_globals.get("_raw_conn")
        if raw is not None:
            connections.append(raw)
        for connection in {id(c): c for c in connections}.values():
            try:
                connection.interrupt()
            except Exception:
                pass
    def timeout_signal(signum, frame):
        expired.set()
        # DuckDB cancellation must unwind its native call before Python raises.
        if recorder is None or recorder.native_call_depth == 0:
            raise TimeoutError(f"Tool execution exceeded {seconds:g} seconds")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    timer = threading.Timer(seconds, interrupt_queries)
    timer.daemon = True
    signal.signal(signal.SIGALRM, timeout_signal)
    timer.start()
    # Keep the deadline active until execution unwinds, even if one alarm is consumed.
    signal.setitimer(signal.ITIMER_REAL, seconds, 0.1)
    try:
        yield expired
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, previous_timer[0] - (time.monotonic() - started)), previous_timer[1])


class EHREnv(gym.Env, ABC):
    """Gymnasium environment for interactive EHR question answering."""

    metadata = {"render_modes": None}

    def __init__(
            self,
            task_entrypoint: type[AbstractEHRTask],
            task_kwargs: dict = {
                "data_path": None,
            },
            action_mapping: dict[str, Callable] | None = None,
        ):
        """
        Initialize the EHR environment.

        Args:
            task_entrypoint: a callable that creates a task from a task ID.
            task_kwargs: additional arguments passed to task_entrypoint.
            action_mapping: mapping from action names to callable tools.
        """
        super().__init__()
        self.task_entrypoint = task_entrypoint
        self.task_kwargs = dict(**task_kwargs)
        self.task = None

        self.observation_space = gym.spaces.Dict(
            {
                "chat_messages": gym.spaces.Sequence(
                    gym.spaces.Dict(
                        {
                            "role": Unicode(),
                            "message": Unicode(),
                        }
                    )
                ),
                "goal": Unicode(),
                "history": AnyDict(),
                "elapsed_time": Float(),
            }
        )

        self.action_space = Unicode()
        self.action_mapping = {} if action_mapping is None else action_mapping

        self.chat: Chat = None

        self.env_history = []
        self.execution_globals = {}
        self.execution_recorder = None
        self.execution_record_path = None

    def close(self):
        self.execution_recorder = None
        self.execution_record_path = None
        if self.task:
            self.task.teardown()
            self.task = None
        if self.chat:
            self.chat.close()
            self.chat = None
        if self.env_history != []:
            self.env_history = []
        original_connect = self.execution_globals.get("_ehrbound_original_connect")
        if original_connect is not None:
            try:
                import duckdb

                duckdb.connect = original_connect
            except Exception:
                pass
        connection = self.execution_globals.get("_raw_conn")
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
        self.execution_globals = {}
    
    def reset(self, task_id, *args, **kwargs):
        """
        Reset the environment to a new task.
        """

        super().reset(*args, **kwargs)
        self.close()
        self.env_history = []
        self.execution_globals = {}
        
        self.task = self.task_entrypoint(task_id=task_id, **self.task_kwargs)

        self.chat = Chat()
        self.chat.add_message(
            role="assistant",
            content="Hi! I am your EHR assistant, I can perform tasks based on the EHR data. What can I help you with?"
        )

        task_goal, task_info = self.task.setup()

        if task_goal is None:
            self.goal_object = []
        elif isinstance(task_goal, str):
            self.goal_object = [{"type": "text", "text": task_goal}]
        elif isinstance(task_goal, list):
            self.goal_object = task_goal
        else:
            raise ValueError(f"task_goal should be of type str or list, got {task_goal.__class__}")

        for message in self.goal_object:
            match message["type"]:
                case "text":
                    self.chat.add_message(role="user", content=message["text"])
                case _:
                    raise ValueError(f"Unsupported message type: {message['type']}")

        obs = self._get_obs()
        self.env_history.append(obs)
        info = {}
        info["task_goal"] = task_goal
        info["task_info"] = task_info

        return obs, info
    
    def step(self, action: str, **kwargs) -> tuple:
        """
        Take a step in the environment.

        Args:
            action: the action to take in the environment.

        Returns:
            obs: the observation of the environment.
            reward: the reward of the environment.
            terminated: whether the episode has ended.
            truncated: whether an external limit ended the episode.
            info: additional information about the environment.
        """
        if 'error' in action:
            obs = {}
            obs["type"] = "compile_error"
            obs['env_message'] = action
            self.env_history.append(obs)
            return obs, 0, False, False, {"message": action}

        info = {}
        info["action_exec_timeout"] = 0

        if action == "submit":
            answer = kwargs.get("answer", "")
            obs = {
                "type": "submit",
                "env_message": answer,
                "force_advance": bool(kwargs.get("force_advance", False)),
            }
            self.env_history.append(obs)
            self.chat.add_message(role="assistant", content=answer)
            reward, done, user_message, task_info = self._task_validate(obs)
            info["task_info"] = task_info
            if done:
                return obs, reward, True, False, info
            self.chat.add_message(role="user", content=user_message)
            followup_obs = {
                "type": "user_followup",
                "env_message": user_message,
            }
            self.env_history.append(followup_obs)
            return followup_obs, reward, False, False, info
            
        try:
            if action == "execute_code":
                results = self._execute_code(kwargs.get("code", ""))
            else:
                results = self.action_mapping[action](**kwargs)
        except Exception as e:
            self.last_action_error = _visible_execution_error(e)
            match = re.match("TimeoutError: timeout of ([0-9.]+)ms", self.last_action_error)
            if match:
                info["action_exec_timeout"] = float(match.groups()[0]) / 1000
            results = {
                'type': 'error',
                'status': 'FAILED',
                'execution_error_type': type(e).__name__,
                'env_message': f"Error: {self.last_action_error}",
            }

        obs = self._get_obs(results)
        self.env_history.append(obs)

        reward, done, user_message, task_info = self._task_validate(obs)
        info["task_info"] = task_info

        return obs, reward, done, False, info

    def _execute_code(self, code: str) -> dict:
        """Execute one model code action with the task-provided EHR context."""
        context_info = self.env_history[0].get("info", {}).get("context_info", {})
        context = context_info.get("context")
        pattern = context_info.get("context_pattern")
        if not context or not pattern or pattern not in context:
            raise RuntimeError("The task did not provide an execute_code context")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("execute_code requires non-empty Python code")

        stateful = getattr(self.task, "code_execution_mode", "stateful") == "stateful"
        if not stateful:
            original = self.execution_globals.get("_ehrbound_original_connect")
            if original is not None:
                import duckdb
                duckdb.connect = original
            connection = self.execution_globals.get("_raw_conn")
            if connection is not None:
                connection.close()
            self.execution_globals = {}

        from ehr_gym.env.execution_record import ExecutionRecorder, RecordedDuckDB
        if self.execution_recorder is None:
            self.execution_recorder = ExecutionRecorder(self.execution_record_path)
        self.execution_recorder.begin(code)
        prefix, suffix = context.split(pattern, 1)
        stdout = io.StringIO()
        error = None
        expired = threading.Event()
        with _tool_execution_slot() as queue_wait_seconds:
            execution_started = time.monotonic()
            import duckdb
            original_connect = duckdb.connect
            try:
                with _tool_execution_deadline(self.execution_globals, TOOL_EXECUTION_SECONDS, self.execution_recorder) as expired, contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout), pd.option_context(
                    "display.max_columns", None, "display.max_colwidth", None,
                    "display.width", None, "display.max_rows", 200, "display.min_rows", 20,
                ):
                    if not self.execution_globals.get("_ehr_context_ready"):
                        exec(compile(prefix, "<ehr-context>", "exec"), self.execution_globals)
                        self.execution_globals["_ehr_context_ready"] = True
                    elif "_ehrbound_provided_connection" in self.execution_globals:
                        duckdb.connect = self.execution_globals["_ehrbound_provided_connection"]
                    tracker = self.execution_globals.get("_ehrbound_tracker")
                    if tracker is not None:
                        if not isinstance(tracker._inner, RecordedDuckDB):
                            tracker._inner = RecordedDuckDB(tracker._inner, self.execution_recorder)
                        tracker.query_count = 0
                        self.execution_globals["conn"] = tracker
                    if getattr(self.task, "tool_feedback_format", "text") == "structured_tables":
                        from ehr_gym.env.structured_feedback import structured_print
                        self.execution_globals.setdefault("print", structured_print)
                    with _duckdb_connection_calls(tracker):
                        exec(compile(code, "<agent-code>", "exec"), self.execution_globals)
                    exec(compile(suffix, "<ehr-context>", "exec"), self.execution_globals)
            except (Exception, SystemExit) as caught:
                # Preserve observations printed before a model execution error.
                error = TimeoutError(f"Tool execution exceeded {TOOL_EXECUTION_SECONDS} seconds") if expired.is_set() else caught
            finally:
                # Keep task-scoped connection routing inside the tool action.
                # Scoring and the next environment need independent connections.
                duckdb.connect = original_connect
            execution_seconds = time.monotonic() - execution_started
            if expired.is_set() and error is None:
                error = TimeoutError(f"Tool execution exceeded {TOOL_EXECUTION_SECONDS} seconds")

        output = stdout.getvalue()
        tracker = self.execution_globals.get("_ehrbound_tracker")
        query_count = getattr(tracker, "query_count", 0)
        if error is not None:
            output += "\n" + _visible_execution_error(error)
        visible_output = _visible_execution_output(output)
        self.execution_recorder.finish(self.execution_globals, visible_output,
                                       "FAILED" if error is not None else "SUCCESS")
        return {
            "type": "error_message" if error is not None else "code_execution",
            "status": "FAILED" if error is not None else "SUCCESS",
            "env_message": visible_output,
            "query_verified": query_count > 0,
            "query_count": query_count,
            "tool_feedback_format": getattr(self.task, "tool_feedback_format", "text"),
            "answer_format": getattr(self.task, "answer_format", "text"),
            "execution_error_type": type(error).__name__ if error is not None else None,
            "execution_seconds": round(execution_seconds, 3),
            "queue_wait_seconds": round(queue_wait_seconds, 3),
            "execution_timed_out": isinstance(error, TimeoutError) and (expired.is_set() or execution_seconds >= TOOL_EXECUTION_SECONDS),
        }

    def _task_validate(self, obs):
        reward, done, user_message, task_info = self.task.validate(self.chat.messages, obs)
        return reward, done, user_message, task_info
    
    def _get_obs(self, results=None):
        if results is not None:
            if type(results) == str:
                obs = {}
                obs['type'] = "requested_info"
                obs['env_message'] = results
            elif type(results) == dict:
                if 'type' in results and 'env_message' in results:
                    obs = results
                else:
                    obs = {}
                    if not 'env_message' in results:
                        obs['env_message'] = json.dumps(results, indent=4)
                    else:
                        obs['env_message'] = results['env_message']
                    if not 'type' in results:
                        obs['type'] = "environment_feedback"
                    else:
                        obs['type'] = results['type']
            else:
                raise ValueError(f"Unsupported type: {type(results)}")
            return obs
        else:
            return self.task._get_obs()
