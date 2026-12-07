import io
import json
import time
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from framework.investigate import Controller, valid_report
from framework.redence_protocol import (
    CATEGORY_QUESTION,
    CONTROL_QUESTION,
    SYNTHESIS_CHARS,
    VERDICT_QUESTION,
    choice_state,
    cited_summary,
    evidence,
)
from training.redence_data import eligibility


class ControllerTest(unittest.TestCase):
    def test_supplied_tools_share_page_and_refresh_marks(self):
        from framework.redence_web import Browser
        from framework.redence_protocol import actions_for

        web = Browser(time.monotonic() + 30)
        try:
            web.page.set_content("""
                <button aria-expanded="false" onclick="this.setAttribute('aria-expanded','true')"
                  onkeydown="if(event.key==='Escape') this.setAttribute('aria-expanded','false')">Menu</button>
                <input type="email"><div data-sitekey="fixture">Verification</div>
            """)
            first = web.capture(1)
            self.assertIn("reCAPTCHA", first["text"])
            self.assertTrue(web.picture)
            self.assertEqual(first["artifacts"], {})
            self.assertEqual([m["kind"] for m in first["controls"]], ["expand", "fill"])
            second = web.expand(2, first["controls"][0]["id"])
            press = next(
                a for a in actions_for(second).values() if a["kind"] == "press"
            )
            self.assertEqual(
                [m["kind"] for m in web.press(3, press["mark"])["controls"]],
                ["expand", "fill"],
            )
            web.page.evaluate(
                "document.querySelector('button').outerHTML = '<button aria-expanded=false>Replacement</button>'"
            )
            with self.assertRaises(ValueError):
                web.expand(4, 1)
            web.page.evaluate("""document.querySelector('input').oninput = () =>
                fetch('https://telemetry.example/').then(() => window.sent = true).catch(() => window.sent = false)""")
            with patch.object(
                web.sources, "get", side_effect=AssertionError("Outbound form event")
            ) as network:
                web.fill(4, 101)
                web.page.wait_for_function("window.sent === false")
                network.assert_not_called()
            self.assertTrue(web.input_isolated)
            self.assertEqual(
                web.page.locator("input").input_value(), "analyst@example.invalid"
            )
            original_context = web.context
            next_url = "https://public.example/next"
            with patch.object(
                web.sources,
                "get",
                return_value=(next_url, 200, "text/html", b"<h1>Next page</h1>"),
            ):
                following = web.open(5, next_url)
            self.assertIsNot(web.context, original_context)
            self.assertFalse(web.input_isolated)
            self.assertIn("Next page", following["text"])
            with patch("ddgs.DDGS") as engine:
                engine.return_value.__enter__.return_value.text.return_value = [
                    {
                        "title": "Reference",
                        "href": "https://example.org/",
                        "body": "Finding",
                    }
                ]
                search = web.search(4, "reference")
            self.assertEqual(actions_for(search)["E4.1"]["url"], "https://example.org/")
        finally:
            web.close()

    def test_live_entry_url_and_slow_dependencies(self):
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        from framework.redence_web import Browser

        address = "https://example.org?country=US#/register"
        document = "https://example.org/?country=US"
        browser = Browser.__new__(Browser)
        browser.input_isolated = False
        browser.sources = Mock()
        browser.sources.get.return_value = (address, 200, "text/html", b"Example")
        browser.page = Mock()
        browser.page.wait_for_load_state.side_effect = PlaywrightTimeoutError(
            "Slow script"
        )
        browser.deadline = time.monotonic() + 120
        browser.preloaded = {}
        with patch.object(browser, "capture", return_value={"id": "E1"}) as capture:
            self.assertEqual(browser.open(1, address), {"id": "E1"})
            capture.assert_called_once_with(1)
        self.assertEqual(browser.page.goto.call_args.args, (document + "#/register",))
        self.assertEqual(browser.page.goto.call_args.kwargs["wait_until"], "commit")
        self.assertEqual(list(browser.preloaded), [document])
        browser.page.goto.side_effect = PlaywrightTimeoutError("No document")
        with self.assertRaises(PlaywrightTimeoutError):
            browser.open(2, address)

    def test_plan_revision_and_continuation(self):
        url = "https://store.example/"
        web = Mock()
        web.open.return_value = evidence(1, "page", url, "A store advertises shoes.")
        controller = Controller(None, None, web, url, time.monotonic() + 120)
        decisions = {"verdict": "Benign", "category": None}
        report = {
            **decisions,
            "confidence": "low",
            "findings": [
                {
                    "claim": "The store advertises shoes.",
                    "evidence_ids": ["E1"],
                    "status": "observation",
                    "bearing": "neutral",
                }
            ],
            "summary": "The store advertises shoes [E1].",
        }
        with (
            patch.object(
                controller,
                "step",
                side_effect=[
                    "Revise the plan",
                    "Continue investigating",
                    "Conclude the investigation",
                ],
            ) as step,
            patch.object(controller, "plan_investigation") as plan,
            patch.object(
                controller,
                "think",
                side_effect=[
                    {"synthesis": report["summary"], "evidence_ids": ["E1"]},
                    report,
                ],
            ),
            patch.object(controller, "choose", return_value="Benign"),
        ):
            result = controller.run(5)
        self.assertEqual(plan.call_count, 2)
        self.assertEqual(step.call_count, 3)
        self.assertEqual(result["status"], "completed")

    def test_summary_keeps_sentence_citations_and_early_evidence(self):
        observations = [
            evidence(i, "page", "https://shop.example", "terms") for i in range(1, 9)
        ]
        finding = {
            "claim": "The terms promise a prize. Collection requires a fee.",
            "evidence_ids": ["E2"],
        }
        summary = cited_summary([finding])
        self.assertEqual(
            summary, "The terms promise a prize [E2]. Collection requires a fee [E2]."
        )
        context = {
            "target_url": "https://shop.example",
            "plan": {},
            "observations": observations,
            "history": [{"synthesis": summary, "evidence_ids": ["E2"]}],
        }
        selected = [e["id"] for e in choice_state(context)["observations"]]
        self.assertIn("E2", selected)
        self.assertIn("E8", selected)

    def test_selected_finish_is_visible_to_the_control_vote(self):
        url = "https://store.example/"
        investigator, decider = Mock(), Mock()
        controller = Controller(
            investigator, decider, Mock(), url, time.monotonic() + 120
        )
        controller.record(evidence(1, "page", url, "Published terms"))
        investigator.generate.return_value = {
            "objective": "Finish the assessment",
            "question": "Which action follows from the evidence?",
            "options": ["inspect", "finish"],
        }
        decider.choose.side_effect = [1, 2]
        self.assertEqual(controller.step(), "Conclude the investigation")
        prompt = decider.choose.call_args.args[0]
        update = json.loads(prompt[-1]["content"])["state"]["latest_update"]
        self.assertEqual(update["proposal"], "finish")

    def test_stalled_exploration_preserves_time_for_validated_report(self):
        url = "https://store.example/"
        web = Mock()
        web.open.return_value = evidence(1, "page", url, "Payment terms are visible.")
        investigator = Mock()
        decider = Mock()
        decider.choose.return_value = 0
        clock = [1000.0]
        allocations = {}
        finding = {
            "claim": "Payment terms are visible.",
            "evidence_ids": ["E1"],
            "status": "observation",
            "bearing": "neutral",
        }

        def generate(messages, tokens, seconds, picture):
            phase = json.loads(messages[-1]["content"])["phase"]
            allocations[phase] = seconds
            if phase == "plan":
                clock[0] += 10
                return {"objective": "Check terms", "questions": ["What is offered?"]}
            if phase == "step":
                self.assertEqual(web.deadline, clock[0] + seconds)
                clock[0] += seconds
                raise TimeoutError("Step ran out of time")
            if phase == "synthesize":
                clock[0] += seconds - 1
                partial = "Payment terms are visible [E1]. More " + "text " * 40
                return {"synthesis": partial[:SYNTHESIS_CHARS], "evidence_ids": ["E1"]}
            return {
                "verdict": "Benign",
                "category": None,
                "confidence": "low",
                "findings": [finding],
                "summary": "Payment terms are visible [E1].",
            }

        investigator.generate.side_effect = generate
        controller = Controller(investigator, decider, web, url, 1120)
        with patch(
            "framework.investigate.time.monotonic", side_effect=lambda: clock[0]
        ):
            report = controller.run(12)
        self.assertEqual(report["status"], "completed")
        valid_report(report, "Benign", None, controller.ledger)
        self.assertEqual(allocations["step"], 50)
        self.assertGreaterEqual(allocations["report"], 35)
        self.assertLess(allocations["report"] + clock[0], 1120)
        self.assertIn("exploration_stopped", [e["event"] for e in report["trace"]])
        vote = json.loads(decider.choose.call_args.args[0][-1]["content"])
        self.assertEqual(
            vote["state"]["latest_update"]["synthesis"],
            "Payment terms are visible [E1].",
        )

        # A raw verdict still cannot turn an invalid final finding into a completed report.
        clock[0] = 1000.0
        finding["evidence_ids"] = ["E999"]
        controller = Controller(investigator, decider, web, url, 1120)
        with patch(
            "framework.investigate.time.monotonic", side_effect=lambda: clock[0]
        ):
            with self.assertRaisesRegex(ValueError, "valid report response"):
                controller.run(12)
        self.assertEqual(
            controller.unresolved("invalid report")["status"], "inconclusive"
        )

    def test_routing_and_citations(self):
        url = "https://store.example/"

        seen_images = {}
        phases = []

        class Web:
            picture = None

            def open(self, i, u):
                self.picture = f"test-image-{i}".encode()
                return evidence(
                    i,
                    "page",
                    u,
                    "Example shop"
                    if i == 1
                    else "Prize redemption asks for an upfront payment.",
                    links=[{"title": "Terms", "url": url + "terms"}] if i == 1 else [],
                )

        class Investigator:
            def generate(self, messages, *args):
                ctx = json.loads(messages[-1]["content"])
                seen_images[ctx["phase"]] = args[-1]
                if ctx["phase"] == "plan":
                    return {
                        "objective": "Check the prize",
                        "questions": ["What must the visitor pay?"],
                    }
                if ctx["phase"] == "synthesize":
                    return {
                        "synthesis": "Prize payment is requested.",
                        "evidence_ids": ["E2"],
                    }
                if ctx["phase"] == "step":
                    return {
                        "objective": "Read terms",
                        "question": "Which page explains the fee?",
                        "options": ["E1.1", "finish"],
                    }
                return {
                    "verdict": ctx["verdict"],
                    "category": ctx["category"],
                    "confidence": "medium",
                    "findings": [
                        {
                            "claim": "The terms demand an upfront payment.",
                            "evidence_ids": ["E2"],
                            "status": "observation",
                            "bearing": "supports",
                        }
                    ],
                    "summary": "The terms demand an upfront payment [E2].",
                }

        class Decider:
            def choose(self, msgs, n):
                q = json.loads(msgs[-1]["content"])["question"]
                return {
                    CONTROL_QUESTION: 2,
                    VERDICT_QUESTION: 1,
                    CATEGORY_QUESTION: 6,
                }.get(q, 0)

        c = Controller(
            Investigator(),
            Decider(),
            Web(),
            url,
            time.monotonic() + 120,
            lambda kind, payload: phases.append(payload) if kind == "phase" else None,
        )
        r = c.run(4)
        self.assertEqual(seen_images["plan"], b"test-image-1")
        self.assertEqual(seen_images["synthesize"], b"test-image-2")
        self.assertIn((0, "Fetch Page (entry URL)"), phases)
        self.assertIn((1, "Decider selecting the verdict"), phases)
        self.assertEqual(r["category"], "Sweepstakes/Lottery/Prizes")
        self.assertEqual([e["id"] for e in r["evidence"]], ["E1", "E2"])
        self.assertEqual(sum(e["event"] == "decision" for e in r["trace"]), 4)
        r["findings"][0]["evidence_ids"] = ["E900"]
        with self.assertRaises(ValueError):
            valid_report(r, "Scam", r["category"], c.ledger)

    def test_verified_split(self):
        rows = []
        man = []
        for n, (v, split) in enumerate(
            [
                ("Benign", "train"),
                ("Scam", "train"),
                ("Benign", "test"),
                ("Insufficient evidence", "train"),
            ]
        ):
            rows.append(
                {
                    "id": str(n),
                    "meta": {
                        "primary_verdict": v,
                        "split": split,
                        "group_id": str(n),
                        "category_annotation": {
                            "scam_category": None,
                            "category_status": "needs_review",
                        },
                    },
                }
            )
            man.append(
                {
                    "trajectory_id": str(n),
                    "split": split,
                    "group_id": str(n),
                    "target_url": f"https://{n}.example/",
                }
            )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text(
                "target_url,verdict,category\n"
                + "".join(f"https://{i}.example/,benign,Investment\n" for i in range(4))
            )
            self.assertEqual(
                eligibility(rows, man, path),
                {"0": ("Benign", None, "https://0.example/")},
            )

    def test_wacz_replay_and_form(self):
        from warcio.statusandheaders import StatusAndHeaders
        from warcio.warcwriter import WARCWriter

        from framework.redence_web import Browser

        url = "https://archive.example/"
        with TemporaryDirectory() as tmp:
            payload = io.BytesIO()
            writer = WARCWriter(payload, gzip=True)
            body = b"<h1>Example shop</h1><details><summary>Terms</summary>Payment terms</details><input type=email name=email>"
            writer.write_record(
                writer.create_warc_record(
                    url,
                    "response",
                    payload=io.BytesIO(body),
                    length=len(body),
                    http_headers=StatusAndHeaders(
                        "200 OK", [("Content-Type", "text/html")], protocol="HTTP/1.1"
                    ),
                )
            )
            path = Path(tmp) / "site.wacz"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("archive/data.warc.gz", payload.getvalue())
            with patch(
                "framework.redence_web.address",
                side_effect=AssertionError("Unexpected external network"),
            ):
                web = Browser(time.monotonic() + 30, path, True, Path(tmp) / "evidence")
                try:
                    obs = web.open(1, url)
                    self.assertEqual(obs["kind"], "archive")
                    self.assertTrue(Path(obs["artifacts"]["png"]).is_file())
                    self.assertIn("Payment terms", web.expand(2, 1)["text"])
                    web.fill(3, 101)
                    self.assertEqual(
                        web.page.locator("input").input_value(),
                        "analyst@example.invalid",
                    )
                finally:
                    web.close()


if __name__ == "__main__":
    unittest.main()
