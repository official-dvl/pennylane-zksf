"""Thin HTTP client for the ZKSF job API.

Deliberately not a dependency on qsim-sdk: that package converts circuits from
several frameworks and carries qiskit with it, none of which this plugin needs
since PennyLane produces its own QASM2. A plugin that drags an extra circuit
library into a PennyLane environment is a plugin people uninstall.
"""
from __future__ import annotations

import os
import time
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.zksf.org"
#: Reads of one job while waiting on it, before ConnectionLost. With the pauses
#: between them that is about a minute of trying.
READ_ATTEMPTS = 6


class JobFailed(RuntimeError):
    pass


class JobRejected(RuntimeError):
    pass


class ConnectionLost(RuntimeError):
    """The connection kept dropping while waiting for a job, past every retry.

    The job is unaffected: a failed read is not a failed run. Its id is on
    ``job_id`` and in the message."""

    def __init__(self, job_id: str, cause: BaseException):
        self.job_id = job_id
        super().__init__(
            f"lost the connection while waiting for job {job_id} ({type(cause).__name__}). "
            f"The job itself is unaffected: its answer will be in the console at "
            f"app.zksf.org, under that id"
        )


class ServiceClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 600.0,
        poll_seconds: float = 0.25,
    ):
        self._base = (base_url or os.environ.get("ZKSF_API") or DEFAULT_BASE_URL).rstrip("/")
        token = token or os.environ.get("ZKSF_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(base_url=self._base, headers=headers, timeout=timeout)
        self._timeout = timeout
        self._poll = poll_seconds

    def _post(self, path: str, body: dict[str, Any]) -> dict:
        resp = self._http.post(path, json=body)
        if resp.status_code == 401:
            raise PermissionError(
                "the service rejected the token. Pass token= to qml.device(...) or "
                "set ZKSF_TOKEN; create an API key under Profile at app.zksf.org"
            )
        if resp.status_code == 402:
            raise RuntimeError(f"insufficient balance: {resp.text}")
        resp.raise_for_status()
        return resp.json()

    def _read(self, job_id: str) -> dict:
        """One read of a job being waited on, surviving a dropped connection.

        A reset, a timeout or a 5xx is a failed read, not a failed job: the job
        runs, and is billed, all the same. So it is read again. A 4xx is an answer
        and is raised at once."""
        delay = 1.0
        for _ in range(READ_ATTEMPTS):
            try:
                resp = self._http.get(f"/jobs/{job_id}", timeout=min(self._timeout, 60.0))
                resp.raise_for_status()
                return resp.json()
            except httpx.TransportError as exc:
                last = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise
                last = exc
            time.sleep(delay)
            delay = min(delay * 2, 20.0)
        raise ConnectionLost(job_id, last)

    def _wait(self, job_id: str) -> dict:
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            job = self._read(job_id)
            if job["status"] == "done":
                return job
            if job["status"] == "rejected":
                raise JobRejected(job.get("reason"))
            if job["status"] == "error":
                raise JobFailed(job.get("error"))
            time.sleep(self._poll)
        raise TimeoutError(f"job {job_id} still running after {self._timeout}s")

    def run_one(
        self, qasm2: str, shots: int, engine: str | None, observable, params: dict
    ) -> dict:
        job = self._post(
            "/jobs",
            {"qasm2": qasm2, "shots": shots, "engine": engine,
             "observable": observable, "params": params},
        )
        return job if job["status"] == "done" else self._wait(job["id"])

    def run_batch(
        self, qasms: list[str], shots: int, engine: str | None, observable, params: dict
    ) -> dict:
        job = self._post(
            "/jobs/batch",
            {"circuits": qasms, "shots": shots, "engine": engine,
             "observable": observable, "params": params},
        )
        return job if job["status"] == "done" else self._wait(job["id"])
