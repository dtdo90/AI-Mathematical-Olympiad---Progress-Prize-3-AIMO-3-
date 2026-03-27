from __future__ import annotations

import asyncio
import time
import uuid
from typing import Optional

import httpx


class LocalSandbox:
    def __init__(self, host: str = "127.0.0.1", port: str = "6000"):
        self.host = host
        self.port = port
        self.http_session = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=256, max_connections=256)
        )

    def _execute_url(self) -> str:
        return f"http://{self.host}:{self.port}/execute"

    async def close(self):
        await self.http_session.aclose()

    async def execute_code(
        self,
        generated_code: str,
        std_input: str = "",
        language: str = "ipython",
        timeout: float = 10.0,
        max_output_characters: int = 1000,
        session_id: Optional[str] = None,
        traceback_verbosity: str = "plain",
    ):
        effective_session_id = session_id
        if effective_session_id is None and language == "ipython":
            effective_session_id = str(uuid.uuid4())

        response = await self.http_session.post(
            self._execute_url(),
            json={
                "generated_code": generated_code,
                "std_input": std_input,
                "timeout": timeout,
                "language": language,
                "max_output_characters": max_output_characters,
                "traceback_verbosity": traceback_verbosity,
            },
            timeout=timeout + 5.0,
            headers={"X-Session-ID": str(effective_session_id)}
            if effective_session_id is not None
            else None,
        )
        response.raise_for_status()
        return response.json(), effective_session_id

    async def delete_session(self, session_id: str) -> None:
        response = await self.http_session.delete(
            f"http://{self.host}:{self.port}/sessions/{session_id}",
            timeout=10.0,
            headers={"X-Session-ID": session_id},
        )
        if response.status_code not in {200, 404}:
            response.raise_for_status()

    def _check_ready(self, timeout: float = 5.0) -> bool:
        try:
            with httpx.Client() as client:
                response = client.get(
                    f"http://{self.host}:{self.port}/health", timeout=timeout
                )
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def wait_for_sandbox(self, wait_timeout: int = 120, http_timeout: int = 5):
        start_time = time.time()
        while not self._check_ready(timeout=http_timeout):
            if time.time() - start_time >= wait_timeout:
                raise RuntimeError(
                    f"Sandbox at {self.host}:{self.port} did not start within {wait_timeout} seconds"
                )
            time.sleep(1)
