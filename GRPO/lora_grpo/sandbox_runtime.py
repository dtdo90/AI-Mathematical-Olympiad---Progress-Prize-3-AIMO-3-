from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .sandbox_client import LocalSandbox
from .config import SandboxConfig

_ROOT = Path(__file__).resolve().parent
_TLS = threading.local()


@dataclass
class SandboxResult:
    stdout: str
    success: bool
    error: Optional[str] = None
    session_id: Optional[str] = None


def _get_loop() -> asyncio.AbstractEventLoop:
    loop = getattr(_TLS, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        _TLS.loop = loop
    return loop


class SandboxRuntime:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg
        self.client = LocalSandbox(host=cfg.host, port=str(cfg.port))
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        if not self.cfg.launch_local_sandbox:
            return
        if self.client._check_ready():
            return
        self.proc = subprocess.Popen(
            [sys.executable, str(_ROOT / "sandbox_server.py")],
            cwd=str(_ROOT),
        )
        self.client.wait_for_sandbox(wait_timeout=120)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        loop = _get_loop()
        loop.run_until_complete(self.client.close())

    def healthcheck(self) -> bool:
        return self.client._check_ready()

    def execute_python(self, code: str, session_id: Optional[str] = None) -> SandboxResult:
        loop = _get_loop()
        execution_dict, updated_session_id = loop.run_until_complete(
            self.client.execute_code(
                generated_code=code,
                language="ipython",
                timeout=self.cfg.code_execution_timeout,
                max_output_characters=self.cfg.max_code_output_characters,
                session_id=session_id,
            )
        )
        stdout = f"{execution_dict.get('stdout', '')}{execution_dict.get('stderr', '')}"
        success = execution_dict.get("process_status") == "completed"
        return SandboxResult(
            stdout=stdout,
            success=success,
            error=None if success else stdout,
            session_id=updated_session_id,
        )

    def delete_session(self, session_id: str) -> None:
        loop = _get_loop()
        loop.run_until_complete(self.client.delete_session(session_id))
