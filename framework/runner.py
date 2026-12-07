"""Supervise locally trained adapters and isolate each website in a fresh browser."""

import multiprocessing
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from framework.investigate import Controller, insufficient
from framework.redence_protocol import (
    CATEGORY_QUESTION,
    CONTROL_QUESTION,
    MODEL_DIR,
    VERDICT_QUESTION,
)


@dataclass(frozen=True)
class RunConfig:
    investigator: Path = MODEL_DIR / "investigator"
    decider: Path = MODEL_DIR / "decider"
    seconds: float = 120
    max_steps: int = 12
    archive: Path | None = None
    offline: bool = False
    artifacts: Path | None = None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_text(value):
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())[:360]


def decision_message(event):
    request = event["request"]
    letter = event["selection"]
    options = {option["label"]: option["key"] for option in request["options"]}
    choice = options[letter]
    question = request["question"]
    if question == CONTROL_QUESTION:
        task = "next step"
    elif question == VERDICT_QUESTION:
        task = "verdict vote"
    elif question == CATEGORY_QUESTION:
        task = "category"
    elif tuple(options.values()) == ("Yes", "No", "Insufficient evidence"):
        task = "evidence assessment"
    else:
        task = "action"
    # Action descriptions can contain website-supplied text. Keep the log on one terminal line.
    return f"Decider selected {letter} | {task} = {log_text(choice)}"


def serve(conn, config):
    # The supervisor can also reap Chromium children if a native call exceeds the deadline.
    os.setsid()
    sys.stdout = sys.stderr
    try:
        from framework.redence_models import Adapter
        from framework.redence_web import Browser

        investigator = Adapter(config.investigator, "investigator")
        decider = Adapter(config.decider, "decider")
        conn.send(("loaded", True))
        while True:
            url = conn.recv()
            if url is None:
                break
            start = time.monotonic()
            deadline = start + config.seconds
            conn.send(("ready", deadline))
            browser = Browser(
                deadline, config.archive, config.offline, config.artifacts
            )
            try:
                controller = Controller(
                    investigator,
                    decider,
                    browser,
                    url,
                    deadline,
                    lambda kind, value: conn.send((kind, value)),
                )
                try:
                    report = controller.run(config.max_steps)
                except (ValueError, TimeoutError) as exc:
                    report = controller.unresolved(str(exc))
                conn.send(("report", (report, time.monotonic() - start)))
            finally:
                browser.close()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        import traceback

        conn.send(
            ("failure", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}")
        )
    finally:
        conn.close()


class Worker:
    def __init__(self, config=RunConfig()):
        self.config = config
        self.proc = None
        self.conn = None
        self.awaiting_report = False

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=serve, args=(child, self.config))
        self.proc.start()
        child.close()
        if not self.conn.poll(300):
            raise RuntimeError("Loading adapters timed out")
        kind, msg = self.conn.recv()
        if kind != "loaded":
            raise RuntimeError(f"Could not load trained adapters: {msg}")

    def close(self):
        self.awaiting_report = False
        if self.proc is None:
            return
        if self.conn:
            try:
                self.conn.send(None)
            except (EOFError, OSError):
                pass
            self.conn.close()
            self.proc.join(1)
        if self.proc.exitcode == 0:
            self.proc = self.conn = None
            return
        # A terminated Playwright client may leave the browser server alive.
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            if self.proc.is_alive():
                self.proc.terminate()
        self.proc.join(1)
        if self.proc.is_alive():
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                self.proc.kill()
            self.proc.join(3)
        self.proc = self.conn = None

    def prepare(self):
        # The expired site already has an inconclusive report. Discard any late messages
        # before reusing the models with a fresh browser for the next site.
        if self.awaiting_report:
            end = time.monotonic() + 3
            try:
                while self.conn.poll(max(0, end - time.monotonic())):
                    kind, _ = self.conn.recv()
                    if kind == "report":
                        self.awaiting_report = False
                        break
                    if kind == "failure" or time.monotonic() >= end:
                        break
            except (EOFError, OSError):
                pass
            if self.awaiting_report:
                self.close()
        if self.proc is None:
            self.start()

    def investigate(self, url, position):
        self.prepare()
        self.conn.send(url)
        if not self.conn.poll(25):
            raise RuntimeError("Worker did not accept the URL")
        kind, deadline = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(str(deadline))
        observations, trace = [], []
        step, phase = 0, "Starting Chromium"
        started = deadline - self.config.seconds
        phase_start = started

        def progress(detail):
            elapsed = time.monotonic()
            print(
                f"{now()} [{position}] {url} | step {step}/{self.config.max_steps} | "
                f"site {elapsed - started:.1f}s | phase {elapsed - phase_start:.1f}s | {detail}",
                file=sys.stderr,
                flush=True,
            )

        progress(phase)
        next_update = time.monotonic() + 10
        while time.monotonic() < deadline:
            if time.monotonic() >= next_update:
                progress(phase)
                next_update = time.monotonic() + 10
            if not self.conn.poll(min(0.1, max(0, deadline - time.monotonic()))):
                continue
            kind, value = self.conn.recv()
            if kind == "phase":
                step, phase = value
                phase_start = time.monotonic()
                next_update = phase_start + 10
                # Fast ballots print their outcome. Slow ballots still get the waiting heartbeat.
                if not phase.startswith("Decider "):
                    progress(phase)
            elif kind == "observation":
                observations.append(value)
                progress(f"Recorded {value['id']} ({value['kind']})")
            elif kind == "event":
                trace.append(value)
                if value["event"] == "decision":
                    progress(decision_message(value))
                elif value["event"] == "exploration_stopped":
                    progress("Ending exploration | " + log_text(value["reason"]))
                elif value["event"] in (
                    "tool_error",
                    "open_failed",
                    "invalid_investigator_response",
                ):
                    error = log_text(value["error"])
                    progress(value["event"].replace("_", " ") + " | " + error)
            elif kind == "failure":
                raise RuntimeError(str(value))
            elif kind == "report":
                return value
            else:
                raise RuntimeError(f"Unexpected worker event {kind!r}")
        self.awaiting_report = True
        return insufficient(
            url,
            "Website time budget expired before report validation.",
            observations,
            trace,
        ), self.config.seconds
