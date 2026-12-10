"""Async transport to an owned Docker workspace and the official SWE-bench grader."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
from dataclasses import dataclass
import errno
import http.client
import json
import logging
import os
from pathlib import Path
import shlex
import socket
import tempfile
import uuid
import urllib.error
import urllib.request
import time
import threading

logger = logging.getLogger(__name__)

DEFAULT_SWE_ENDPOINT = "http://10.0.134.70:18770,http://10.0.134.90:18770"

_IDEMPOTENT_ACTIONS = frozenset({
    "health", "status", "tasks", "preflight", "inventory", "patch", "grade", "close",
})
_PRECONNECT_ERRNOS = frozenset({
    errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH,
    errno.EHOSTDOWN, errno.ENETDOWN,
})


def parse_endpoints(endpoint: str) -> tuple[str, ...]:
    """Parse a single or comma-separated list of SWE service base URLs."""
    if not endpoint:
        return ()
    seen: list[str] = []
    for part in str(endpoint).split(","):
        url = part.strip().rstrip("/")
        if url and url not in seen:
            seen.append(url)
    return tuple(seen)


class _ConnectError(OSError):
    """Socket/connect error before any HTTP request bytes were transmitted."""


class _ConnectTimeoutHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, port=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *, connect_timeout=5.0, **kwargs):
        super().__init__(host, port=port, timeout=timeout, **kwargs)
        self._connect_timeout = connect_timeout

    def connect(self):
        read_timeout = self.timeout
        if self._connect_timeout is not None and self._connect_timeout > 0:
            if read_timeout is None or read_timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
                self.timeout = self._connect_timeout
            else:
                self.timeout = min(read_timeout, self._connect_timeout)
        try:
            super().connect()
        except OSError as exc:
            raise _ConnectError(exc.errno, exc.strerror or str(exc)) from exc
        finally:
            self.timeout = read_timeout
        if self.sock is not None and read_timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
            self.sock.settimeout(read_timeout)


class _ConnectTimeoutHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *, connect_timeout=5.0, **kwargs):
        super().__init__(host, port=port, timeout=timeout, **kwargs)
        self._connect_timeout = connect_timeout

    def connect(self):
        read_timeout = self.timeout
        if self._connect_timeout is not None and self._connect_timeout > 0:
            if read_timeout is None or read_timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
                self.timeout = self._connect_timeout
            else:
                self.timeout = min(read_timeout, self._connect_timeout)
        try:
            super().connect()
        except OSError as exc:
            raise _ConnectError(exc.errno, exc.strerror or str(exc)) from exc
        finally:
            self.timeout = read_timeout
        if self.sock is not None and read_timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
            self.sock.settimeout(read_timeout)


class _ConnectTimeoutHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, connect_timeout=5.0):
        super().__init__()
        self._connect_timeout = connect_timeout

    def http_open(self, req):
        return self.do_open(
            lambda host, **kw: _ConnectTimeoutHTTPConnection(
                host, connect_timeout=self._connect_timeout, **kw
            ),
            req,
        )


class _ConnectTimeoutHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, connect_timeout=5.0):
        super().__init__()
        self._connect_timeout = connect_timeout

    def https_open(self, req):
        return self.do_open(
            lambda host, **kw: _ConnectTimeoutHTTPSConnection(
                host, connect_timeout=self._connect_timeout, **kw
            ),
            req,
            context=self._context,
        )


def _is_connect_error(exc: BaseException) -> bool:
    """True when transport failed before any HTTP request bytes were transmitted."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (_ConnectError, ConnectionRefusedError, socket.gaierror)):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in _PRECONNECT_ERRNOS:
            return True
        if isinstance(cur, urllib.error.URLError) and isinstance(cur.reason, BaseException):
            cur = cur.reason
            continue
        cur = cur.__cause__ or cur.__context__
    return False


class BackendError(RuntimeError):
    pass


@dataclass
class BackendConfig:
    endpoint: str = ""                 # persistent host service URL(s), comma-separated for primary,standby failover
    token_file: str = ""               # secret stays out of training configuration/logs
    ssh_host: str = ""                 # empty = local Docker host
    ssh_port: int = 22
    python: str = "python3"             # Python with swebench + docker installed on that host
    worker_script: str = "/root/workspace/SweContainerService/swe_service/worker.py"  # host-owned legacy stdio entry
    work_dir: str = "/tmp/arl-swe-runs"
    proxy: str = ""
    memory: str = "4g"
    cpus: float = 2.0
    max_concurrency: int = 8           # active workspaces per process; -1 disables the SWE limit
    admission_timeout: int = 14400     # host-wide backpressure can exceed a single trajectory
    start_retries: int = 2             # retry transient service start failures with a fresh workspace
    start_retry_delay: float = 1.0
    connect_timeout: float = 5.0       # fast connect timeout so a dead master triggers immediate failover
    failover_cooldown: float = 30.0    # seconds before re-probing a failed master


class DockerBackend:
    def __init__(self, cfg: BackendConfig, *, worker_path=None, kind="SWE"):
        unlimited = kind == "SWE" and cfg.max_concurrency == -1
        if cfg.max_concurrency < 1 and not unlimited:
            raise ValueError(f"{kind} max_concurrency must be positive" + (" or -1" if kind == "SWE" else ""))
        if cfg.cpus <= 0:
            raise ValueError(f"{kind} cpus must be positive")
        if cfg.connect_timeout <= 0:
            raise ValueError(f"{kind} connect_timeout must be positive")
        if cfg.failover_cooldown < 0:
            raise ValueError(f"{kind} failover_cooldown must be non-negative")
        self.cfg = cfg
        self.kind = kind
        self._endpoints = parse_endpoints(cfg.endpoint)
        if cfg.endpoint and not self._endpoints:
            raise ValueError("SWE service endpoint is empty")
        if self._endpoints and (kind != "SWE" or cfg.ssh_host):
            raise ValueError("SWE service endpoint cannot be combined with SSH or another worker kind")
        self._token = (Path(cfg.token_file).read_text().strip() if cfg.token_file else
                       os.environ.get("SWE_WORKER_TOKEN", "")) if self._endpoints else ""
        if self._endpoints and not self._token:
            raise ValueError("SWE service requires token_file or SWE_WORKER_TOKEN")
        # SWE server code belongs to the host service project. The optional
        # injected source remains only for other environment-specific workers.
        self._worker = Path(worker_path).read_text() if worker_path is not None else None
        self._slots = None if unlimited else asyncio.Semaphore(cfg.max_concurrency)
        # Agent threads synchronously wait for workspace RPCs. Sharing their
        # default executor deadlocks when every worker is occupied by an agent.
        self._service_executor = (ThreadPoolExecutor(max_workers=64, thread_name_prefix="swe-http")
                                  if self._endpoints else None)
        self._ep_lock = threading.Lock()
        self._unhealthy_until: dict[str, float] = {}
        self._probing: set[str] = set()
        self._active_endpoint: str = self._endpoints[0] if self._endpoints else ""
        self._ssh_dir = tempfile.TemporaryDirectory(prefix="arl-swe-ssh-") if cfg.ssh_host else None

    @property
    def endpoints(self) -> tuple[str, ...]:
        return self._endpoints

    def _pick_endpoints(self) -> tuple[list[str], set[str]]:
        if len(self._endpoints) <= 1:
            return list(self._endpoints), set()
        now = time.monotonic()
        healthy: list[str] = []
        cooled: list[tuple[float, int, str]] = []
        claimed_probes: set[str] = set()
        with self._ep_lock:
            for idx, ep in enumerate(self._endpoints):
                until = self._unhealthy_until.get(ep)
                if until is None:
                    healthy.append(ep)
                elif now >= until and ep not in self._probing:
                    # Half-open single probe prevents thundering-herd timeouts when primary is still down.
                    self._probing.add(ep)
                    claimed_probes.add(ep)
                    healthy.append(ep)
                else:
                    cooled.append((until, idx, ep))
        cooled.sort()
        return healthy + [ep for _, _, ep in cooled], claimed_probes

    def _mark_endpoint_healthy(self, ep: str) -> None:
        if len(self._endpoints) <= 1:
            return
        with self._ep_lock:
            was_unhealthy = self._unhealthy_until.pop(ep, None) is not None
            self._probing.discard(ep)
            prev = self._active_endpoint
            self._active_endpoint = ep
        if prev and prev != ep:
            if ep == self._endpoints[0]:
                logger.info("[sweenv] SWE service recovered on primary %s (was %s)", ep, prev)
            else:
                logger.warning("[sweenv] SWE service switched active master %s -> %s", prev, ep)
        elif was_unhealthy:
            logger.info("[sweenv] SWE service endpoint %s recovered", ep)

    def _mark_endpoint_unhealthy(self, ep: str, reason: object) -> None:
        if len(self._endpoints) <= 1:
            return
        now = time.monotonic()
        cooldown = float(self.cfg.failover_cooldown)
        with self._ep_lock:
            was_healthy = ep not in self._unhealthy_until or now >= self._unhealthy_until[ep]
            self._unhealthy_until[ep] = now + cooldown
            self._probing.discard(ep)
        if was_healthy:
            logger.warning(
                "[sweenv] SWE service %s unavailable (%s); deprioritizing for %.0fs",
                ep, reason, cooldown,
            )

    def _argv(self):
        command = ([self.cfg.python, "-c", self._worker] if self._worker is not None else
                   [self.cfg.python, self.cfg.worker_script])
        if not self.cfg.ssh_host:
            return command
        # Quote the complete remote argv; issue text/commands travel only on stdin.
        return ["ssh", "-p", str(self.cfg.ssh_port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
                "-o", "ControlMaster=auto", "-o", "ControlPersist=60",
                "-o", f"ControlPath={self._ssh_dir.name}/%C",
                "--", self.cfg.ssh_host, shlex.join(command)]

    async def rpc(self, action, *, timeout=180, **payload):
        if self._endpoints:
            cancelled = threading.Event()
            try:
                context = contextvars.copy_context()
                return await asyncio.get_running_loop().run_in_executor(
                    self._service_executor, context.run,
                    self._service_rpc, action, timeout, payload, cancelled)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        proc = await asyncio.create_subprocess_exec(
            *self._argv(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(json.dumps(
                {"action": action, **payload}).encode()), timeout=timeout)
            if proc.returncode:
                raise BackendError(f"{self.kind} worker exited {proc.returncode}: {err.decode(errors='replace')[-2000:]}")
            try:
                result = json.loads(out)
            except ValueError as e:
                raise BackendError(f"invalid {self.kind} worker response: {out[-500:]!r}") from e
            if result.get("infra_error"):
                raise BackendError(result.get("error", f"{self.kind} infrastructure failed"))
            return result
        except asyncio.TimeoutError as e:
            raise BackendError(f"{self.kind} {action} timed out after {timeout}s") from e
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.communicate()

    def _service_rpc(self, action, timeout, payload, cancelled):
        deadline = time.monotonic() + timeout
        body = json.dumps({"action": action, **payload}).encode()
        endpoints, claimed_probes = self._pick_endpoints()
        idempotent = action in _IDEMPOTENT_ACTIONS
        errors: list[str] = []
        try:
            ep_index = 0
            while True:
                if cancelled.is_set():
                    raise BackendError("SWE service request cancelled")
                ep = endpoints[ep_index]
                has_next = ep_index + 1 < len(endpoints)
                request = urllib.request.Request(
                    ep + "/rpc",
                    data=body,
                    headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json"},
                )
                try:
                    # Cluster traffic must not be routed through a download proxy.
                    opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({}),
                        _ConnectTimeoutHTTPHandler(self.cfg.connect_timeout),
                        _ConnectTimeoutHTTPSHandler(self.cfg.connect_timeout),
                    )
                    with opener.open(request, timeout=max(.1, deadline - time.monotonic())) as response:
                        result = json.load(response)
                    self._mark_endpoint_healthy(ep)
                    if result.get("infra_error"):
                        raise BackendError(result.get("error", "SWE service failed"))
                    return result
                except urllib.error.HTTPError as exc:
                    # Only explicit admission failures are safe to retry. A dropped
                    # response may mean an operation ran; never blindly repeat it.
                    if exc.code == 429 and time.monotonic() + 1 < deadline:
                        # Source-IP limits can also reject exec/patch before they
                        # run. Only an explicit 429 is replayed; transport failures
                        # still have an unknown outcome and must not be retried.
                        self._mark_endpoint_healthy(ep)
                        retry_after = 1.0
                        raw_ra = exc.headers.get("Retry-After") if exc.headers else None
                        if raw_ra:
                            try:
                                retry_after = max(0.5, min(30.0, float(raw_ra)))
                            except ValueError:
                                pass
                        exc.close()
                        cancelled.wait(min(retry_after, max(0.1, deadline - time.monotonic())))
                        continue
                    detail = exc.read(2000).decode(errors="replace")
                    exc.close()
                    if exc.code in (502, 503, 504):
                        self._mark_endpoint_unhealthy(ep, f"HTTP {exc.code}")
                        errors.append(f"{ep}: HTTP {exc.code}: {detail}")
                        if has_next and (idempotent or exc.code == 503) and time.monotonic() < deadline:
                            ep_index += 1
                            continue
                        raise BackendError(f"SWE service HTTP {exc.code}: {detail}") from exc
                    if 400 <= exc.code < 500:
                        self._mark_endpoint_healthy(ep)
                    raise BackendError(f"SWE service HTTP {exc.code}: {detail}") from exc
                except (OSError, http.client.HTTPException) as exc:
                    self._mark_endpoint_unhealthy(ep, exc)
                    errors.append(f"{ep}: {exc}")
                    pre_connect = _is_connect_error(exc)
                    if has_next and (idempotent or pre_connect) and time.monotonic() < deadline:
                        ep_index += 1
                        continue
                    detail = "; ".join(errors) if len(errors) > 1 else str(exc)
                    raise BackendError(f"SWE service {action}: {detail}") from exc
                except ValueError as exc:
                    raise BackendError(f"SWE service {action}: {exc}") from exc
        finally:
            if claimed_probes:
                with self._ep_lock:
                    self._probing.difference_update(claimed_probes)

    async def health(self):
        return await self.rpc("health", timeout=30)

    async def load_tasks(self, path="", limit=0):
        payload = {}
        if path:
            payload["path"] = path
        if limit:
            payload["limit"] = limit
        return (await self.rpc("tasks", **payload))["tasks"]

    def workspace(self, task):
        return DockerWorkspace(self, task)

    async def close(self):
        if self._service_executor is not None:
            self._service_executor.shutdown(wait=False, cancel_futures=True)
        if self._ssh_dir is not None:
            for socket in Path(self._ssh_dir.name).iterdir():
                if not socket.is_socket():
                    continue
                proc = await asyncio.create_subprocess_exec(
                    "ssh", "-S", str(socket), "-O", "exit", "--", self.cfg.ssh_host,
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=10)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            self._ssh_dir.cleanup()
            self._ssh_dir = None


def _is_retryable_start_error(exc: BackendError) -> bool:
    msg = str(exc)
    if "SWE service request cancelled" in msg:
        return False
    if "SWE service HTTP 4" in msg and "SWE service HTTP 429" not in msg:
        return False
    return True


class DockerWorkspace:
    def __init__(self, backend, task):
        self.backend, self.task = backend, task
        self.name = "arl-swe-" + uuid.uuid4().hex
        self._started = self._slot = False
        self._closed = False
        self.placement = {}

    async def start(self):
        if self._closed:
            raise BackendError("workspace is closed")
        if self._started:
            return
        if self.backend._slots is not None:
            await self.backend._slots.acquire()
            self._slot = True
        # Set before issuing start so cancellation/failed transport also attempts cleanup.
        self._started = True
        retries = max(0, int(self.backend.cfg.start_retries)) if self.backend.cfg.endpoint else 0
        try:
            for attempt in range(retries + 1):
                try:
                    self.placement = await self.backend.rpc(
                        "start",
                        timeout=(self.backend.cfg.admission_timeout if self.backend.cfg.endpoint else 180),
                        name=self.name,
                        task={"instance_id": self.task.instance_id, "base_commit": self.task.base_commit},
                        memory=self.backend.cfg.memory,
                        cpus=self.backend.cfg.cpus,
                    )
                    return
                except BackendError as exc:
                    if attempt >= retries or not _is_retryable_start_error(exc):
                        raise
                    failed_name = self.name
                    logger.warning(
                        "[sweenv] %s start attempt %d/%d failed (%s); retrying with fresh workspace",
                        self.task.instance_id, attempt + 1, retries + 1, exc,
                    )
                    try:
                        await self.backend.rpc("close", name=failed_name, instance_id=self.task.instance_id)
                    except BackendError:
                        pass
                    self.name = "arl-swe-" + uuid.uuid4().hex
                    if self.backend.cfg.start_retry_delay > 0:
                        await asyncio.sleep(self.backend.cfg.start_retry_delay)
        except BaseException:
            await self.close()
            raise

    async def execute(self, command, timeout=120, output_limit=16000, *, environment=None, interpreter=None):
        await self.start()
        return await self.backend.rpc("exec", name=self.name, command=command,
                                      timeout=timeout + 60, command_timeout=timeout, output_limit=output_limit,
                                      environment=environment, interpreter=interpreter)

    async def patch(self):
        if not self._started:
            return {"patch": ""}
        return await self.backend.rpc("patch", name=self.name, base_commit=self.task.base_commit)

    async def grade(self, patch, timeout):
        return await self.backend.rpc("grade", task=self.task.record, patch=patch,
            work_dir=self.backend.cfg.work_dir, proxy=self.backend.cfg.proxy,
            timeout=timeout + 660, grade_timeout=timeout, run_id=self.name)

    async def close(self):
        if self._closed:
            return
        try:
            if self._started:
                await self.backend.rpc("close", name=self.name, instance_id=self.task.instance_id)
            self._closed = True
        finally:
            if self._slot:
                self._slot = False
                self.backend._slots.release()
