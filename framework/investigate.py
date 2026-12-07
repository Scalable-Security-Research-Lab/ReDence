"""Run both locally trained adapters through the ReDence controller."""

import argparse
import datetime
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.redence_protocol import (
    CATEGORIES,
    CATEGORY_QUESTION,
    CONTROL,
    CONTROL_QUESTION,
    MODEL_DIR,
    NO_CATEGORY,
    SYNTHESIS_CHARS,
    VERDICT_QUESTION,
    VERDICTS,
    action_choice,
    actions_for,
    choice_state,
    cited_summary,
    decision_prompt,
    investigator_prompt,
    state,
    web_url,
)


class SummaryCitationError(ValueError):
    pass


def valid_report(report, verdict, category, ledger):
    if report.get("verdict") != verdict or report.get("category") != category:
        raise ValueError("Use the verdict and category returned by Decider.")
    if report.get("confidence") not in ("low", "medium", "high"):
        raise ValueError("Invalid confidence")
    known = {e["id"] for e in ledger if e["kind"] != "error"}
    found = report.get("findings")
    if not isinstance(found, list) or not found:
        raise ValueError("Supply findings with observations")
    used = set()
    for f in found:
        if (
            not isinstance(f, dict)
            or not isinstance(f.get("claim"), str)
            or not f["claim"].strip()
        ):
            raise ValueError("Empty evidence claim")
        ids = f.get("evidence_ids")
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) and i in known for i in ids)
        ):
            raise ValueError("Unknown or missing evidence ID")
        if not set(re.findall(r"\bE\d+\b", f["claim"])) <= set(ids):
            raise ValueError("A finding mentions evidence outside its cited IDs")
        used.update(ids)
        if f.get("status") not in ("observation", "inference") or f.get(
            "bearing"
        ) not in ("supports", "contradicts", "neutral"):
            raise ValueError("Invalid evidence status or bearing")
    summary = report.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Missing summary")
    # Each sentence must refer to a finding. Accept [E1, E2] and citations before or after punctuation.
    clauses = re.split(r"(?<=[.!?])\s+(?!\[E\d)", summary.strip())
    for s in clauses:
        ids = set(re.findall(r"\bE\d+\b", s))
        if not ids or not ids <= used:
            raise SummaryCitationError(
                "Summary needs valid evidence references for every sentence"
            )


class Controller:
    def __init__(
        self, investigator, decider, browser, url, deadline, emit=lambda *_: None
    ):
        self.i = investigator
        self.d = decider
        self.web = browser
        self.url = url
        self.deadline = deadline
        self.phase_deadline = deadline
        self.emit = emit
        self.date = datetime.date.today().isoformat()
        self.ledger = []
        self.trace = []
        self.history = []
        self.plan = None
        self.picture = None
        self.step_number = 0

    def phase(self, name):
        self.emit("phase", (self.step_number, name))

    def event(self, kind, **fields):
        entry = {"event": kind, **fields}
        self.trace.append(entry)
        self.emit("event", entry)

    def record(self, obs):
        self.ledger.append(obs)
        self.emit("observation", obs)

    def ctx(self, phase, **extra):
        return state(
            phase, self.url, self.date, self.ledger, self.history, self.plan, **extra
        )

    def think(self, ctx, validate, budget):
        brevity = {
            "plan": "Give a specific objective and one or two short verification questions.",
            "step": "Give the objective in one short phrase. Keep the requested operation concise.",
            "synthesize": "Write one short sentence with the strongest evidence and any important uncertainty.",
            "report": "Write one or two specific findings. Use one short sentence per claim and one cited sentence for the summary.",
        }
        ctx = {**ctx, "instruction": ctx["instruction"] + " " + brevity[ctx["phase"]]}
        for attempt in range(2):
            self.phase(f"Investigator {ctx['phase']}" + (" (retry)" if attempt else ""))
            obj = None
            remaining = self.phase_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Investigator {ctx['phase']} time budget expired.")
            try:
                obj = self.i.generate(
                    investigator_prompt(ctx),
                    budget,
                    remaining,
                    self.picture,
                )
                validate(obj)
                return obj
            except TimeoutError as exc:
                raise TimeoutError(
                    f"Investigator {ctx['phase']} time budget expired."
                ) from exc
            except (ValueError, KeyError, TypeError) as exc:
                self.event(
                    "invalid_investigator_response",
                    phase=ctx["phase"],
                    error=str(exc)[:350],
                    response=obj,
                )
                if attempt:
                    raise ValueError(
                        "Investigator did not provide a valid "
                        + ctx["phase"]
                        + " response"
                    ) from exc
                ctx = {**ctx, "correction": str(exc)[:350]}
        raise AssertionError

    def ballot(self, prompt, n, task="selecting a browser action"):
        self.phase(f"Decider {task}")
        if time.monotonic() >= self.phase_deadline:
            raise TimeoutError(f"Decider {task} time budget expired.")
        i = self.d.choose(prompt, n)
        self.event(
            "decision", request=json.loads(prompt[-1]["content"]), selection=chr(65 + i)
        )
        return i

    def choose(self, ctx, question, options):
        return options[
            self.ballot(
                decision_prompt(choice_state(ctx), question, options),
                len(options),
                {
                    CONTROL_QUESTION: "choosing continue, revise or conclude",
                    VERDICT_QUESTION: "selecting the verdict",
                    CATEGORY_QUESTION: "selecting the category",
                }.get(question, "assessing evidence"),
            )
        ]

    def plan_investigation(self):
        def check(p):
            if (
                not isinstance(p.get("objective"), str)
                or not p["objective"].strip()
                or not isinstance(p.get("questions"), list)
                or not all(isinstance(q, str) for q in p["questions"])
            ):
                raise ValueError("Supply objective text and a list of questions")

        self.plan = self.think(self.ctx("plan"), check, 160)
        self.event("plan", plan=self.plan)

    def step(self):
        opts = actions_for(self.ledger[-1])
        ctx = self.ctx("step", actions=opts)

        def check(req):
            if (
                not isinstance(req.get("objective"), str)
                or not req["objective"].strip()
            ):
                raise ValueError("Supply an objective")
            if sum(k in req for k in ("search", "assess", "finish", "options")) != 1:
                raise ValueError("Specify one operation")
            if "search" in req and (
                not isinstance(req["search"], str)
                or not 1 <= len(req["search"].strip()) <= 500
            ):
                raise ValueError("Invalid search query")
            if "finish" in req and req["finish"] is not True:
                raise ValueError("finish must be true")
            if "assess" in req and (
                not isinstance(req["assess"], str)
                or not req["assess"].strip()
                or not isinstance(req.get("evidence_ids"), list)
                or not req["evidence_ids"]
                or not set(req["evidence_ids"]) <= {e["id"] for e in self.ledger}
            ):
                raise ValueError("Assessment needs a question and known evidence IDs")
            if "options" in req and (
                not isinstance(req["options"], list)
                or not 2 <= len(req["options"]) <= len(opts)
                or len(set(req["options"])) != len(req["options"])
                or any(k not in opts for k in req["options"])
                or not isinstance(req.get("question"), str)
                or not req["question"].strip()
            ):
                raise ValueError(
                    "Use two or more distinct currently available action IDs and a question"
                )

        req = self.think(ctx, check, 180)
        self.event("investigator_request", request=req)
        self.picture = None
        ix = len(self.ledger) + 1
        action = None
        sel = None
        if "options" in req:
            sel = req["options"][
                self.ballot(action_choice(ctx, req), len(req["options"]))
            ]
            action = opts[sel]
        elif "search" in req:
            action = {"kind": "search", "query": req["search"]}
        if "assess" in req:
            scoped = {
                **ctx,
                "observations": [
                    e for e in self.ledger if e["id"] in req["evidence_ids"]
                ],
            }
            sel = self.choose(
                scoped, req["assess"], ("Yes", "No", "Insufficient evidence")
            )
        elif action and action["kind"] != "finish":
            k = action["kind"]
            self.phase(
                {
                    "open": "Fetch Page",
                    "search": "Web Search",
                    "inspect": "Fetch Page (current state)",
                }.get(k, f"Interact Page ({k})")
            )
            try:
                if k == "open":
                    obs = self.web.open(ix, action["url"])
                elif k == "search":
                    obs = self.web.search(ix, action["query"])
                elif k == "expand":
                    obs = self.web.expand(ix, action["mark"])
                elif k == "press":
                    obs = self.web.press(ix, action["mark"])
                elif k == "fill":
                    obs = self.web.fill(ix, action["mark"])
                else:
                    obs = self.web.capture(ix)
                self.record(obs)
                self.event("tool_result", action=action, evidence_id=obs["id"])
                if k != "search":
                    self.picture = self.web.picture
            except Exception as exc:
                self.event("tool_error", action=action, error=str(exc)[:350])
                self.history.append({"tool_error": str(exc)[:350]})
        self.history.append(
            {
                "objective": req["objective"][:500],
                "tool": action and action["kind"],
                "selection": sel,
                "arguments": action or {},
                "proposal": "finish" if req.get("finish") or sel == "finish" else None,
            }
        )
        return self.choose(self.ctx("step"), CONTROL_QUESTION, CONTROL)

    def run(self, max_steps):
        # Enforce the reserve inside individual model and browser calls, including retries.
        # The outer worker still enforces the absolute site deadline.
        duration = max(0.0, self.deadline - time.monotonic())
        self.phase_deadline = self.deadline - min(60, duration * 0.50)
        self.web.deadline = self.phase_deadline
        self.phase("Fetch Page (entry URL)")
        try:
            first = self.web.open(1, self.url)
        except Exception as exc:
            self.event("open_failed", error=str(exc)[:350])
            if not self.web.sources.path or self.web.sources.offline:
                return self.unresolved("The entry page was inaccessible.")
            try:
                self.web.sources.replay()
                first = self.web.open(1, self.url)
            except Exception as archive_error:
                self.event("archive_open_failed", error=str(archive_error)[:350])
                return self.unresolved(
                    "The entry page was inaccessible in both live and archived sources."
                )
        self.record(first)
        self.picture = self.web.picture
        self.plan_investigation()
        step_seconds = 8.0
        for step in range(1, max_steps + 1):
            started = time.monotonic()
            if self.phase_deadline - started < step_seconds:
                self.event(
                    "exploration_stopped",
                    reason="Reserving time for synthesis, verdict and report.",
                )
                break
            self.step_number = step
            try:
                control = self.step()
                if control == CONTROL[1]:
                    self.plan_investigation()
            except (TimeoutError, ValueError) as exc:
                # A failed optional step or revision does not invalidate observed evidence.
                self.event("exploration_stopped", reason=str(exc))
                break
            if control == CONTROL[2]:
                break
            step_seconds = max(8.0, time.monotonic() - started)
        # Synthesis also has a cutoff so a long synthesis retry cannot consume report time.
        self.phase_deadline = self.deadline - min(36, duration * 0.30)
        self.web.deadline = self.deadline
        syn_ctx = self.ctx("synthesize")
        available = {e["id"] for e in syn_ctx["observations"]}

        def check_synthesis(req):
            ids = req.get("evidence_ids")
            if (
                not isinstance(req.get("synthesis"), str)
                or not req["synthesis"].strip()
                or not isinstance(ids, list)
                or not ids
                or not set(ids) <= available
            ):
                raise ValueError(
                    "Synthesis needs text and IDs from visible observations."
                )

        request = self.think(syn_ctx, check_synthesis, 144)
        synthesis = request["synthesis"]
        if len(synthesis) == SYNTHESIS_CHARS and not synthesis.rstrip().endswith(
            (".", "!", "?")
        ):
            # Keep complete cited statements if the grammar closes a string mid-sentence.
            cited = list(re.finditer(r"\[E\d+(?:,\s*E\d+)*\][.!?](?=\s)", synthesis))
            if cited:
                self.event("synthesis_tail_omitted", original=synthesis)
                request = {**request, "synthesis": synthesis[: cited[-1].end()]}
        self.history.append(request)
        self.event("final_decision_request", request=request)
        self.phase_deadline = self.deadline - min(1, duration * 0.01)
        ctx = self.ctx("report")
        verdict = self.choose(ctx, VERDICT_QUESTION, VERDICTS)
        category = None
        if verdict in ("Scam", "Malicious"):
            selected = self.choose(ctx, CATEGORY_QUESTION, (*CATEGORIES, NO_CATEGORY))
            category = selected if selected != NO_CATEGORY else None

        def validate_final(report):
            try:
                valid_report(report, verdict, category, self.ledger)
            except SummaryCitationError:
                # Findings have already passed reference checks. Discard the uncited prose
                # and render the Investigator's cited findings as the summary.
                self.event("summary_rebuilt_from_findings", original=report["summary"])
                report["summary"] = cited_summary(report["findings"])
                valid_report(report, verdict, category, self.ledger)

        final = self.think(
            self.ctx("report", verdict=verdict, category=category),
            validate_final,
            340,
        )
        return {
            **final,
            "url": self.url,
            "status": "completed",
            "evidence": self.ledger,
            "trace": self.trace,
        }

    def unresolved(self, reason):
        return insufficient(self.url, reason, self.ledger, self.trace)


def insufficient(url, reason, ledger, trace):
    return {
        "url": url,
        "status": "inconclusive",
        "verdict": "Insufficient evidence",
        "category": None,
        "confidence": "low",
        "summary": reason,
        "findings": [],
        "evidence": ledger,
        "trace": trace,
    }


def bounded_run(args):
    from framework.runner import RunConfig, Worker

    config = RunConfig(
        investigator=args.investigator,
        decider=args.decider,
        seconds=args.seconds,
        max_steps=args.max_steps,
        archive=args.archive,
        offline=args.offline,
        artifacts=args.artifacts,
    )
    worker = Worker(config)
    try:
        report, _ = worker.investigate(args.url, "1/1")
        return report
    finally:
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("--investigator", type=Path, default=MODEL_DIR / "investigator")
    p.add_argument("--decider", type=Path, default=MODEL_DIR / "decider")
    p.add_argument("--archive", type=Path, help="Browsertrix WACZ or WARC fallback")
    p.add_argument(
        "--offline", action="store_true", help="Use only the supplied archive"
    )
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--output", type=Path, help="Write JSON here; defaults to stdout")
    p.add_argument(
        "--artifacts",
        type=Path,
        help="Directory for screenshot and HTML evidence; defaults beside --output",
    )
    args = p.parse_args()
    if args.output and args.artifacts is None:
        args.artifacts = args.output.with_suffix(".artifacts")
    import math

    if (
        not web_url(args.url)
        or not math.isfinite(args.seconds)
        or args.seconds <= 0
        or args.max_steps < 1
    ):
        p.error("Supply an HTTP(S) website and positive limits")
    if args.offline and not args.archive:
        p.error("--offline requires --archive")
    if args.archive and not args.archive.is_file():
        p.error("Archive file does not exist")
    report = bounded_run(args)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write(text)
        os.replace(f.name, args.output)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
