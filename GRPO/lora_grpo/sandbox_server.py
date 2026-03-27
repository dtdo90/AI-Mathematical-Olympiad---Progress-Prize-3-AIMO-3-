from __future__ import annotations

import io
import multiprocessing as mp
import os
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout

from flask import Flask, jsonify, request

app = Flask(__name__)
SESSION_HISTORIES: dict[str, list[str]] = {}
SESSION_LOCK = threading.Lock()


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def _execute_with_history(
    history: list[str], generated_code: str, max_output_characters: int, queue: mp.Queue
):
    globals_dict: dict[str, object] = {"__name__": "__main__"}
    try:
        for previous_code in history:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                exec(previous_code, globals_dict, globals_dict)

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            exec(generated_code, globals_dict, globals_dict)

        queue.put(
            {
                "process_status": "completed",
                "stdout": _truncate(stdout_buffer.getvalue(), max_output_characters),
                "stderr": _truncate(stderr_buffer.getvalue(), max_output_characters),
            }
        )
    except Exception:
        queue.put(
            {
                "process_status": "error",
                "stdout": "",
                "stderr": _truncate(traceback.format_exc(), max_output_characters),
            }
        )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/execute")
def execute():
    payload = request.get_json(force=True)
    session_id = request.headers.get("X-Session-ID")
    timeout = float(payload.get("timeout", 10.0))
    max_output_characters = int(payload.get("max_output_characters", 1000))
    generated_code = payload.get("generated_code", "")

    with SESSION_LOCK:
        history = list(SESSION_HISTORIES.get(session_id, [])) if session_id else []

    queue: mp.Queue = mp.Queue()
    process = mp.Process(
        target=_execute_with_history,
        args=(history, generated_code, max_output_characters, queue),
    )
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        return (
            jsonify(
                {
                    "process_status": "timeout",
                    "stdout": "",
                    "stderr": "Execution timed out.\n",
                }
            ),
            200,
        )

    if queue.empty():
        result = {
            "process_status": "error",
            "stdout": "",
            "stderr": "Sandbox execution failed without returning a result.\n",
        }
    else:
        result = queue.get()

    if (
        session_id
        and result["process_status"] == "completed"
        and generated_code.strip()
    ):
        with SESSION_LOCK:
            SESSION_HISTORIES.setdefault(session_id, []).append(generated_code)

    return jsonify(result)


@app.delete("/sessions/<session_id>")
def delete_session(session_id: str):
    with SESSION_LOCK:
        SESSION_HISTORIES.pop(session_id, None)
    return jsonify({"deleted": True})


if __name__ == "__main__":
    port = int(os.environ.get("GRPO_SANDBOX_PORT", "6000"))
    app.run(host="127.0.0.1", port=port)
