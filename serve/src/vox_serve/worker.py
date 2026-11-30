"""One synthesis backend in a child process, plus the proxy that drives it.

The engine is the part that leaks memory, wedges a CUDA context and dies on a
bad batch. Running it in a child keeps the HTTP server, its queue and its
sockets alive through all of that: the child is restarted, the service is not.

Two socketpairs carry the traffic. `data` carries requests and audio; `control`
carries cancellation, which has to arrive while `data` is busy generating. Every
request carries an `op_id`, and a cancel names the op it is for: it travels on
its own socket, so it can arrive before the child has read that op or after the
op has ended. Cancellation is advisory: an engine that ignores it finishes the
op, and only the op timeout stops one that never answers. The child watches for
EOF on `data`, so it dies with its parent without a shutdown handshake; a wedged
parent could not negotiate one.

Messages are tuples over `multiprocessing.connection`:

    load     -> ("ready",) | ("error", type, message)
    retarget -> ("ok",) | ("error", type, message)
    synth    -> ("audio", sample_rate, float32_bytes) | ("error", ...)
    stream   -> ("fragment", sample_rate, bytes)* ("done",) | ("error", ...)
    exit     -> nothing

numpy is imported at module top: this module is never reached by the core
import path guarded in `tests/test_static.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from .backends.base import Backend, BackendError, SynthRequest, SynthResult
from .backends.registry import REFERENCE_FREE, create_backend, register_backends
from .manifest import ModelManifest, load_manifest

log = logging.getLogger("vox_serve.worker")

# How long a child gets to exit after being asked, before terminate/kill.
EXIT_GRACE_S = 5.0


class WorkerDied(BackendError):
    """The child process is gone, so its engine state is unrecoverable."""


def _stringify(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Path values survive a socket send only as strings."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in (options or {}).items()}


def _samples(result: SynthResult) -> bytes:
    return np.asarray(result.samples, dtype=np.float32).tobytes()


# -- the child ---------------------------------------------------------------


class _Engine:
    """The child's state: at most one loaded backend, and a manifest cache."""

    def __init__(self) -> None:
        self.backend: Backend | None = None
        self.manifests: dict[str, ModelManifest] = {}
        # The op being served, or None between ops. The lock keeps a cancel
        # from being checked against one op and delivered during the next.
        self.op_id: int | None = None
        # The highest op id a cancel has named. Op ids only grow, so this also
        # covers a cancel that overtook its own request on the other socket.
        self.cancelled_op = 0
        self.lock = threading.Lock()

    def cancelled(self, op_id: Any) -> bool:
        return isinstance(op_id, int) and op_id <= self.cancelled_op

    def manifest(self, bundle_dir: str) -> ModelManifest:
        cached = self.manifests.get(bundle_dir)
        if cached is not None:
            return cached
        loaded = load_manifest(bundle_dir, check_audio=False, reference_free=REFERENCE_FREE)
        self.manifests[bundle_dir] = loaded
        return loaded

    def request(self, msg: dict[str, Any]) -> SynthRequest:
        manifest = self.manifest(str(msg["bundle_dir"]))
        return SynthRequest(
            text=str(msg["text"]),
            voice=manifest.voice(str(msg["voice"])),
            seed=int(msg["seed"]),
            speed=float(msg.get("speed", 1.0)),
            params=dict(msg.get("params") or {}),
        )


# A handler returns its final reply rather than sending it, so the op can be
# cleared first: a cancel the parent sends once it has the reply must find no
# op to stop.
Reply = tuple[Any, ...]


def _reply_load(data: Connection, engine: _Engine, msg: dict[str, Any]) -> Reply:
    try:
        # The engine's own loggers only exist once it is built, so the level
        # arrives with the load request rather than on the command line.
        logging.getLogger().setLevel(str(msg.get("log_level") or "info").upper())
        register_backends(dict(msg.get("extra_backends") or {}))
        manifest = engine.manifest(str(msg["bundle_dir"]))
        engine.backend = create_backend(manifest, dict(msg.get("options") or {}))
        engine.backend.load()
    except Exception as exc:  # noqa: BLE001 - the parent decides what to do
        log.exception("load failed")
        return ("error", type(exc).__name__, str(exc))
    return ("ready",)


def _reply_retarget(data: Connection, engine: _Engine, msg: dict[str, Any]) -> Reply:
    try:
        backend = engine.backend
        if backend is None:
            raise BackendError("retarget before load")
        backend.retarget(engine.manifest(str(msg["bundle_dir"])))
    except Exception as exc:  # noqa: BLE001
        log.exception("retarget failed")
        return ("error", type(exc).__name__, str(exc))
    return ("ok",)


def _reply_synth(data: Connection, engine: _Engine, msg: dict[str, Any]) -> Reply:
    try:
        backend = engine.backend
        if backend is None:
            raise BackendError("synthesize before load")
        result = backend.synthesize(engine.request(msg))
    except Exception as exc:  # noqa: BLE001
        log.exception("synthesize failed")
        return ("error", type(exc).__name__, str(exc))
    return ("audio", result.sample_rate, _samples(result))


def _reply_stream(data: Connection, engine: _Engine, msg: dict[str, Any]) -> Reply:
    try:
        backend = engine.backend
        if backend is None:
            raise BackendError("stream before load")
        for fragment in backend.stream(engine.request(msg)):
            # Checked here as well as by the engine, which clears its own flag
            # when a stream starts and so loses a cancel that came first.
            if engine.cancelled(msg.get("op_id")):
                break
            data.send(("fragment", fragment.sample_rate, _samples(fragment)))
    except Exception as exc:  # noqa: BLE001 - fragments already sent stay sent
        log.exception("stream failed")
        return ("error", type(exc).__name__, str(exc))
    return ("done",)


def _watch_control(control: Connection, engine: _Engine) -> None:
    """Cancellation arrives while the data connection is busy generating."""
    while True:
        try:
            msg = control.recv()
        except (EOFError, OSError):
            return
        if not (isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "cancel"):
            continue
        op_id = msg[1]
        if not isinstance(op_id, int):
            continue
        with engine.lock:
            engine.cancelled_op = max(engine.cancelled_op, op_id)
            if engine.backend is not None and op_id == engine.op_id:
                engine.backend.cancel()


def _run(data_fd: int, control_fd: int) -> None:
    # The parent prefixes every line this child writes with `[worker N]`, so
    # the format must not repeat it.
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    data = Connection(data_fd)
    control = Connection(control_fd)
    engine = _Engine()
    threading.Thread(target=_watch_control, args=(control, engine), daemon=True).start()

    handlers: dict[str, Callable[[Connection, _Engine, dict[str, Any]], Reply]] = {
        "load": _reply_load,
        "retarget": _reply_retarget,
        "synth": _reply_synth,
        "stream": _reply_stream,
    }
    while True:
        try:
            msg = data.recv()
        except (EOFError, OSError):
            logging.shutdown()
            os._exit(0)  # the parent is gone; do not run atexit handlers
        op = str(msg.get("op", ""))
        if op == "exit":
            return
        handler = handlers.get(op)
        if handler is None:
            data.send(("error", "ValueError", f"unknown op {op!r}"))
            continue
        with engine.lock:
            engine.op_id = msg.get("op_id")
        try:
            reply = handler(data, engine, msg)
        finally:
            with engine.lock:
                engine.op_id = None
        data.send(reply)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vox_serve.worker", description=__doc__)
    parser.add_argument("--data-fd", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args(argv)
    _run(args.data_fd, args.control_fd)
    return 0


# -- the parent --------------------------------------------------------------


class ProcessBackend:
    """A `Backend` whose engine lives in a child process.

    Every call is a round trip. Only the service's worker thread calls
    `load`/`retarget`/`synthesize`/`stream`, which the service already
    serializes, so the data connection sees one operation at a time.
    `cancel` comes from another thread and only sends on the control connection;
    `close` may write its exit to the data connection while an op is running,
    which is harmless because that child is being retired.

    A child is identified by a generation number, handed out by `_spawn` and
    recorded in `_ready_gen` once it answers a `load` with `ready`. Every
    thread that reports on a child (the pipe drain, the round trip) names the
    generation it is talking about, so a
    notification from a child that has already been replaced is dropped rather
    than condemning its successor.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        *,
        index: int = 0,
        options: Mapping[str, Any] | None = None,
        extra_backends: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
        log_level: str = "info",
        on_death: Callable[[], None] | None = None,
        python: str | None = None,
        load_timeout_s: float = 1800.0,
        op_timeout_s: float | None = None,
    ) -> None:
        self.manifest = manifest
        self.index = index
        self._options = dict(options or {})
        self._extra_backends = dict(extra_backends or {})
        self._env = dict(env or {})
        self._log_level = log_level
        self._on_death = on_death
        self._python = python
        # A child that never answers (wedged in CUDA, say) would leave the
        # worker thread blocked in `recv` forever. Weights on a cold disk can
        # take minutes, so loading gets a long budget; every other op gets a
        # short one, and None means no budget.
        self._load_timeout_s = load_timeout_s
        self._op_timeout_s = op_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._data: Connection | None = None
        self._control: Connection | None = None
        # True until a child is spawned, so a proxy that never loaded reports
        # "no worker" instead of hanging on a connection it does not have.
        self._dead = True
        self._gen = 0
        self._ready_gen = -1
        self._death_sent_gen = -1
        # `_op_lock` guards the op state only. The `_lock` below is held across
        # a whole stream, so `cancel` must never take it.
        self._op_lock = threading.Lock()
        self._op_running = False
        self._op_id = 0
        self._lock = threading.Lock()
        # Guards which thread owns the current child's process and connections.
        self._child_lock = threading.Lock()

    # -- Backend ------------------------------------------------------------

    def load(self) -> None:
        gen = self._spawn()
        reply = self._round_trip(
            {
                "op": "load",
                "bundle_dir": str(self.manifest.bundle_dir),
                "options": _stringify(self._options),
                "extra_backends": self._extra_backends,
                "log_level": self._log_level,
            }
        )
        if reply[0] == "error":
            raise self._failure(reply, gen, "worker load failed", fatal=True)
        with self._child_lock:
            # A child that died after replying was not reported, because it had
            # not reached ready; left alone it would look like a live worker.
            alive = gen == self._gen and not self._dead
            if alive:
                self._ready_gen = gen
        if not alive:
            raise WorkerDied(f"worker {self.index} exited right after loading")

    def retarget(self, manifest: ModelManifest) -> None:
        gen = self._gen
        reply = self._round_trip({"op": "retarget", "bundle_dir": str(manifest.bundle_dir)})
        if reply[0] == "error":
            # The engine is halfway between two bundles; only a reload is safe.
            raise self._failure(reply, gen, "retarget failed", fatal=True)
        self.manifest = manifest

    def synthesize(self, request: SynthRequest) -> SynthResult:
        reply = self._round_trip(self._synth_message("synth", request))
        if reply[0] == "error":
            raise self._failure(reply, self._gen, "synthesis failed", fatal=False)
        return SynthResult(int(reply[1]), np.frombuffer(reply[2], dtype=np.float32).copy())

    def stream(self, request: SynthRequest) -> Iterator[SynthResult]:
        with self._lock:
            gen = self._gen
            op_id = self._op_start()
            try:
                self._send({**self._synth_message("stream", request), "op_id": op_id}, gen)
                while True:
                    reply = self._recv(gen, "stream", self._op_timeout_s)
                    if reply[0] == "done":
                        return
                    if reply[0] == "error":
                        raise self._failure(reply, gen, "stream failed", fatal=False)
                    yield SynthResult(
                        int(reply[1]), np.frombuffer(reply[2], dtype=np.float32).copy()
                    )
            finally:
                self._op_end()

    def cancel(self) -> None:
        """Ask the child to stop the op running now. With no op running there
        is nothing to stop, and nothing is sent.
        """
        with self._op_lock:
            if not self._op_running:
                return
            op_id = self._op_id
        try:
            control = self._control
            if control is not None and not self._dead:
                control.send(("cancel", op_id))
        except Exception:  # noqa: BLE001 - never raise, never block
            pass

    def close(self) -> None:
        """Retire the child on purpose: no death is reported."""
        child = self._take_child(retired=True)
        if child is None:
            return
        proc, data, control = child
        if data is not None:
            with contextlib.suppress(Exception):  # best effort: it may be wedged
                data.send({"op": "exit"})
        for conn in (data, control):
            if conn is not None:
                conn.close()
        if proc is None:
            return
        try:
            proc.wait(EXIT_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(EXIT_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # -- child lifecycle ----------------------------------------------------

    def _take_child(
        self, gen: int | None = None, retired: bool = False
    ) -> tuple[subprocess.Popen[bytes] | None, Connection | None, Connection | None] | None:
        """Hand the current child's records to the caller, once.

        The op-timeout kill, the drain thread and `close` all want the same
        child, and closing a connection twice closes a file descriptor somebody
        else has been given in the meantime. Taking the records under a lock
        makes exactly one of them the owner.
        """
        with self._child_lock:
            if gen is not None and gen != self._gen:
                return None
            proc, data, control = self._proc, self._data, self._control
            self._proc, self._data, self._control = None, None, None
            self._dead = True
            if retired:
                self._death_sent_gen = self._gen
            return proc, data, control

    def _spawn(self) -> int:
        """Start a child and return its generation, or the live one's."""
        with self._child_lock:
            if self._proc is not None and self._proc.poll() is None and not self._dead:
                return self._gen
            self._gen += 1
            gen = self._gen
            self._dead = False
            self._close_child()

        data_parent, data_child = socket.socketpair()
        control_parent, control_child = socket.socketpair()
        pass_fds = (data_child.fileno(), control_child.fileno())
        env = {**os.environ, **self._env}
        args = [
            self._python or sys.executable,
            "-m",
            "vox_serve.worker",
            "--data-fd",
            str(data_child.fileno()),
            "--control-fd",
            str(control_child.fileno()),
        ]
        try:
            self._proc = subprocess.Popen(
                args,
                pass_fds=pass_fds,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except BaseException:
            data_parent.close()
            control_parent.close()
            with self._child_lock:
                self._proc = None
                self._dead = True
            raise
        finally:
            data_child.close()
            control_child.close()
        # A Connection adopts the fd it is handed, so give it a copy of ours.
        self._data = Connection(os.dup(data_parent.fileno()))
        data_parent.close()
        self._control = Connection(os.dup(control_parent.fileno()))
        control_parent.close()
        threading.Thread(target=self._drain_pipe, args=(self._proc, gen), daemon=True).start()
        return gen

    def _close_child(self) -> None:
        for conn in (self._data, self._control):
            if conn is not None:
                conn.close()
        self._data = self._control = None

    def _drain_pipe(self, proc: subprocess.Popen[bytes], gen: int) -> None:
        """Copy child output to our stderr, and notice when the child exits."""
        pipe = proc.stdout
        if pipe is not None:
            for line in pipe:
                sys.stderr.write(f"[worker {self.index}] {line.decode(errors='replace')}")
            sys.stderr.flush()
            pipe.close()
        self._mark_dead(gen)

    def _mark_dead(self, gen: int) -> bool:
        """Mark child `gen` dead and report it. True if it is the child we have now.

        A generation older than the current one is a child we replaced: its
        pipe closing says nothing about the child that is running now.
        """
        with self._child_lock:
            if gen != self._gen:
                return False
            self._dead = True
        self._report_death(gen)
        return True

    def _report_death(self, gen: int) -> None:
        """Tell the owner that child `gen` died, exactly once, if it ever served.

        A generation that never reached `ready` failed to load, which is the
        caller's to report; a retired child was closed on purpose.
        """
        with self._child_lock:
            if gen != self._ready_gen or gen == self._death_sent_gen:
                return
            self._death_sent_gen = gen
        if self._on_death is not None:
            self._on_death()

    def _kill(self, gen: int) -> None:
        """Kill child `gen` now; its state can no longer be trusted."""
        child = self._take_child(gen)
        if child is None:
            return  # a child we replaced; its successor is not ours to kill
        self._report_death(gen)
        proc, data, control = child
        # Kill before dropping the connections: a thread blocked in `recv` on
        # them is woken by the child's death, and closing first would leave it
        # reading a socket whose peer is still alive.
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        for conn in (data, control):
            if conn is not None:
                conn.close()

    def _failure(
        self, reply: tuple[Any, ...], gen: int, context: str, *, fatal: bool
    ) -> BackendError:
        """Turn a child's `("error", type, message)` reply into the exception to raise.

        A fatal one means the engine is in an untrustworthy state, so the child
        goes with it and the death is reported like any other.
        """
        message = f"{context}: {reply[1]}: {reply[2]}"
        if fatal:
            self._kill(gen)
            return WorkerDied(message)
        return BackendError(message)

    # -- round trips --------------------------------------------------------

    def _synth_message(self, op: str, request: SynthRequest) -> dict[str, Any]:
        return {
            "op": op,
            "bundle_dir": str(self.manifest.bundle_dir),
            "voice": request.voice.name,
            "text": request.text,
            "seed": request.seed,
            "speed": request.speed,
            "params": dict(request.params),
        }

    def _round_trip(self, msg: dict[str, Any]) -> tuple[Any, ...]:
        op = str(msg.get("op", ""))
        timeout = self._load_timeout_s if op == "load" else self._op_timeout_s
        with self._lock:
            gen = self._gen
            op_id = self._op_start()
            try:
                self._send({**msg, "op_id": op_id}, gen)
                return self._recv(gen, op, timeout)
            finally:
                self._op_end()

    def _send(self, msg: dict[str, Any], gen: int) -> None:
        # `close` can drop these connections from another thread, so read them
        # once: a second lookup can find None.
        data = self._data
        if self._dead or data is None:
            raise WorkerDied(f"worker {self.index} is not running")
        try:
            data.send(msg)
        except (EOFError, OSError) as exc:
            self._mark_dead(gen)
            raise WorkerDied(f"worker {self.index} died: {exc}") from exc

    def _recv(self, gen: int, op: str, timeout: float | None) -> tuple[Any, ...]:
        data = self._data
        if self._dead or data is None:
            raise WorkerDied(f"worker {self.index} is not running")
        try:
            if not data.poll(timeout):
                log.warning(
                    "worker %d gave no reply to %s in %g s; killing it", self.index, op, timeout
                )
                # The kill is what reports the death: a child that had reached
                # `ready` is the owner's to hear about, one that had not is not.
                self._kill(gen)
                raise WorkerDied(f"worker {self.index} gave no reply to {op} in {timeout:g} s")
            reply = data.recv()
        except (EOFError, OSError) as exc:
            self._mark_dead(gen)
            raise WorkerDied(f"worker {self.index} died: {exc}") from exc
        if not isinstance(reply, tuple) or not reply:
            # Every reply is a tagged tuple; anything else means the two sides
            # no longer agree on the protocol, and the child cannot be trusted.
            self._kill(gen)
            raise WorkerDied(f"worker {self.index} sent a malformed reply to {op}: {reply!r:.80}")
        return reply

    # -- cancellation -------------------------------------------------------

    def _op_start(self) -> int:
        with self._op_lock:
            self._op_id += 1
            self._op_running = True
            return self._op_id

    def _op_end(self) -> None:
        with self._op_lock:
            self._op_running = False


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
