"""Build supervision from the local split manifests without changing the source datasets."""

import csv
import json
import re
from pathlib import Path
from textwrap import shorten

from framework.redence_protocol import (
    CATEGORIES,
    CATEGORY_QUESTION,
    CONTROL,
    CONTROL_QUESTION,
    NO_CATEGORY,
    VERDICT_QUESTION,
    VERDICTS,
    action_choice,
    actions_for,
    choice_state,
    cited_summary,
    compact,
    decision_prompt,
    evidence,
    investigator_prompt,
    state,
    web_url,
)

DATA_DIR = Path(__file__).resolve().parent
INV = DATA_DIR / "investigator_model_training_data.json"
DEC = DATA_DIR / "decision_model_training_data.json"


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def eligibility(rows, manifest, labels):
    gold = {}
    if labels:
        with Path(labels).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"target_url", "verdict"} <= set(reader.fieldnames or []):
                raise ValueError(
                    "Human labels CSV needs target_url,verdict and optional category"
                )
            for entry in reader:
                v = entry["verdict"].strip().lower()
                cat = (entry.get("category") or "").strip() or None
                if (
                    v not in ("benign", "scam", "malicious")
                    or cat
                    and cat not in CATEGORIES
                ):
                    raise ValueError(f"Invalid human label for {entry['target_url']}")
                if v == "benign":
                    cat = None  # A benign site's service category is contextual only.
                key = entry["target_url"].strip()
                if key in gold and gold[key] != (v, cat):
                    raise ValueError(f"Conflicting labels for {key}")
                gold[key] = (v, cat)
    allowed = {}
    if len({m["trajectory_id"] for m in manifest}) != len(manifest):
        raise ValueError("Duplicate manifest ID")
    indices = {r["id"]: r for r in rows}
    if len(indices) != len(rows) or set(indices) != {
        m["trajectory_id"] for m in manifest
    }:
        raise ValueError("Investigator and Decider source IDs differ")
    for m in manifest:
        r = indices[m["trajectory_id"]]
        meta = r["meta"]
        if (meta["split"], meta["group_id"]) != (m["split"], m["group_id"]):
            raise ValueError(f"Split mismatch for {r['id']}")
        v = meta["primary_verdict"]
        a = meta["category_annotation"]
        cat = a["scam_category"]
        if m["split"] != "train" or v not in ("Scam", "Malicious", "Benign"):
            continue
        if labels:
            actual = gold.get(m["target_url"])
            if not actual or (actual[0] == "benign") != (v == "Benign"):
                continue
            cat = actual[1]
        elif a["category_status"] not in ("provisional", "benign"):
            continue
        allowed[r["id"]] = (v, cat, m["target_url"])
    return allowed


def observation(raw, ix, url, name, fallback=""):
    obj = json.loads(raw.partition(">")[2].rsplit("</tool_response>", 1)[0])
    source = obj.get("url") or obj.get("page_url") or fallback or url
    if name == "web_search":
        links = [
            {
                "url": x["href"],
                "title": x.get("title", ""),
                "snippet": x.get("body", "")[:350],
            }
            for x in obj.get("results", [])[:8]
            if web_url(x.get("href"))
        ]
        return evidence(
            ix,
            "search",
            fallback or url,
            "\n".join(x["title"] + " " + x["snippet"] for x in links)
            or obj.get("error", "No results"),
            links=links,
        )
    text = obj.get("text_preview") or obj.get("error") or ""
    return evidence(
        ix,
        "page" if text else "elided",
        source,
        text or "The export omitted this observation.",
    )


def action_message(text):
    # Isolate the actual action from the model's interpretation and plans.
    reasoning, _, tail = text.rpartition("</think>")
    call = re.search(r"<function=([^>]+)>", tail)
    params = dict(re.findall(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", tail, re.S))
    return (
        reasoning.removeprefix("<think>").strip()[:1700],
        call[1] if call else None,
        params,
    )


def distinct_words(text):
    return set(re.findall(r"\b[a-zA-Z][a-zA-Z-]{3,}\b", text.lower())) - {
        "website",
        "report",
        "scam",
        "site",
        "this",
        "that",
        "with",
        "from",
        "have",
        "they",
        "which",
        "https",
    }


def teacher_report(text, obs, verdict, category):
    # Ground teacher statements against visible source excerpts. Original Mentor E-numbers
    # refer to its own report and cannot be reused as controller observation IDs.
    corpus = [
        (e, distinct_words(e["text"]))
        for e in obs
        if e["kind"] != "elided" and e["text"]
    ]
    findings = []
    lines = text.splitlines()
    for ix, line in enumerate(lines):
        line = line.strip(" -*|")
        fields = line
        if "Observation:" in line:
            claim = line.split("Observation:", 1)[1].strip(" *")
            fields = re.split(
                r"(?i)Evidence ID|\bObservation:", "\n".join(lines[ix + 1 : ix + 6])
            )[0]
        elif line.startswith(("E0", "EV0")) and "|" in line:
            pieces = line.split("|")
            claim = pieces[1].strip()
        else:
            continue
        words = distinct_words(claim)
        if len(words) < 4 or len(claim) > 650 or not corpus:
            continue
        overlap, e = max(((len(words & w), e) for e, w in corpus), key=lambda x: x[0])
        if overlap < 4 or overlap / len(words) < 0.65:
            continue
        status = (
            "observation"
            if re.search(r"(?i)(?:status[:* ]+|\|\s*)direct(?: observation)?\b", fields)
            else "inference"
        )
        # Preserve explicit indications of legitimacy or deception. Generic relevance stays neutral.
        fraud = re.search(
            r"(?i)red flag|supports? (?:the )?(?:scam|fraud)|evidence of (?:fraud|deception)|indicat(?:es|or of) fraud",
            fields,
        )
        legit = re.search(
            r"(?i)supports? (?:the )?legitimacy|evidence of legitimacy|consistent with (?:a )?legitimate",
            fields,
        )
        bearing = "neutral"
        if bool(fraud) != bool(legit):
            bearing = (
                "supports" if bool(legit) == (verdict == "Benign") else "contradicts"
            )
        findings.append(
            {
                "claim": claim,
                "evidence_ids": [e["id"]],
                "status": status,
                "bearing": bearing,
            }
        )
        if len(findings) == 5:
            break
    if not findings:
        return None
    conf = re.search(r"(?i)\*\*confidence:\*\*\s*(high|medium|low)", text)
    return {
        "verdict": verdict,
        "category": category,
        "confidence": conf[1].lower() if conf else "low",
        "findings": findings,
        "summary": cited_summary(findings[:2]),
    }


def investigator_examples(row, approved, assessment=None, ballots=None):
    verdict, cat, url = approved
    msgs = row["messages"]
    prompt = msgs[1]["content"]
    date = re.search(r"Current date is: (\S+)", prompt)[1]
    preview = (
        prompt.rpartition("Initial page prefetch (")[2].partition("):\n")[2].strip()
    )
    ledger = [
        evidence(
            1, "page" if preview else "elided", url, preview or "Prefetch unavailable."
        )
    ]
    history = []
    plan = None

    def context(phase, **kw):
        return investigator_prompt(state(phase, url, date, ledger, history, plan, **kw))

    def pair(ctx, target, weight=1.0):
        if "objective" in target:
            target["objective"] = (
                shorten(target["objective"], width=320, placeholder="…")
                or "Interpret the recorded evidence."
            )
            if "questions" in target:
                target["questions"] = [
                    shorten(q, width=120, placeholder="…") for q in target["questions"]
                ]
        return (ctx, compact(target), weight)

    def record_choice(prompt, options, selected, weight=1.0):
        if ballots is not None:
            ballots.append((prompt, chr(65 + options.index(selected)), weight))

    def record_control(selected):
        snapshot = state("step", url, date, ledger, history, plan)
        record_choice(
            decision_prompt(choice_state(snapshot), CONTROL_QUESTION, CONTROL),
            CONTROL,
            selected,
        )

    # Sample one actual continuation and the terminal transition per trajectory.
    midpoint = 2 + 2 * ((len(msgs) - 3) // 4)
    for i in range(2, len(msgs) - 1, 2):
        assistant, tool = msgs[i : i + 2]
        obj, kind, args = action_message(assistant["content"])
        if not plan:
            questions = [
                s.strip() for s in re.split(r"(?<=[?.!])\s+", obj) if s.endswith("?")
            ][:3]
            target = {
                "objective": obj
                or "Verify the website’s advertised offer and operator.",
                "questions": questions,
            }
            yield pair(context("plan"), target)
            plan = target
        elif re.search(
            r"(?i)\b(?:I (?:need to|will|should) (?:change|revise|rethink) (?:my|the) (?:approach|plan|strategy)"
            r"|(?:let me|I'll|I will|I need to) (?:try|take|use) (?:a different|another) (?:approach|strategy|angle))\b",
            obj,
        ):
            record_control(CONTROL[1])
            target = {
                "objective": obj,
                "questions": [
                    s.strip() for s in obj.splitlines() if s.strip().endswith("?")
                ][:3],
            }
            yield pair(context("plan"), target)
            plan = target
        elif i == midpoint:
            record_control(CONTROL[0])
        options = actions_for(ledger[-1])
        req = None
        selected = None
        if kind == "web_search" and args.get("query"):
            req = {"objective": obj, "search": args["query"]}
        elif kind == "model_take_screenshot":
            selected = "inspect"
        elif kind == "fetch_page":
            u = args.get("url", "").rstrip("/")
            selected = next(
                (
                    k
                    for k, a in options.items()
                    if a.get("url", "").rstrip("/") == u and u
                ),
                None,
            )
        if selected:
            objective = (
                "Verify the current search question: " + ledger[-1]["source"]
                if ledger[-1]["kind"] == "search"
                else "Inspect the current page for evidence about its offer and operator."
            )
            req = {
                "objective": objective,
                "question": "Which available action best advances this objective?",
                "options": list(options),
            }
            snapshot = state("step", url, date, ledger, history, plan, actions=options)
            record_choice(action_choice(snapshot, req), list(options), selected)
        if req:
            yield pair(context("step", actions=options), req)
        history.append(
            {
                "objective": obj[:500],
                "tool": kind,
                "selection": selected,
                "arguments": args if kind in ("fetch_page", "web_search") else {},
            }
        )
        ledger.append(
            observation(
                tool["content"],
                len(ledger) + 1,
                url,
                tool.get("name", kind),
                args.get("query") if kind == "web_search" else args.get("url"),
            )
        )
        if (
            assessment
            and assessment["provenance"]["decision_after_message_index"] == i + 1
        ):
            result = assessment["input"]["state"]["search_result"]
            question = f"Does this specific result explicitly name the target hostname or use it as the result host? {compact(result)}"
            req = {
                "objective": "Check whether the search result identifies this target.",
                "assess": question,
                "evidence_ids": [ledger[-1]["id"]],
            }
            yield pair(context("step", actions=actions_for(ledger[-1])), req)
            choices = ("Yes", "No", "Insufficient evidence")
            sel = choices[0] if assessment["targets"]["decision"] else choices[1]
            scoped = state("step", url, date, ledger[-1:], history, plan)
            record_choice(
                decision_prompt(choice_state(scoped), question, choices), choices, sel
            )
            history.append(
                {
                    "objective": req["objective"],
                    "assessment": question,
                    "selection": sel,
                }
            )
    final = msgs[-1]["content"]
    reason, _, body = final.rpartition("</think>")
    yield pair(
        context("step", actions=actions_for(ledger[-1])),
        {"objective": reason.removeprefix("<think>").strip()[:900], "finish": True},
    )
    history.append({"proposal": "finish"})
    record_control(CONTROL[2])
    syn_ctx = context("synthesize")
    vis = json.loads(syn_ctx[1]["content"])["observations"]
    report = teacher_report(body, vis, verdict, cat)
    if report:
        request = {
            "synthesis": report["summary"],
            "evidence_ids": list(
                dict.fromkeys(f["evidence_ids"][0] for f in report["findings"][:2])
            ),
        }
        yield pair(syn_ctx, request)
        history.append(request)
    final_state = choice_state(state("report", url, date, ledger, history, plan))
    record_choice(
        decision_prompt(final_state, VERDICT_QUESTION, VERDICTS), VERDICTS, verdict
    )
    if cat:
        choices = (*CATEGORIES, NO_CATEGORY)
        weight = (
            row["meta"]["category_loss_weight"]
            if row["meta"]["category_annotation"]["scam_category"] == cat
            else 1.0
        )
        record_choice(
            decision_prompt(final_state, CATEGORY_QUESTION, choices),
            choices,
            cat,
            weight,
        )
    ctx = context("report", verdict=verdict, category=cat)
    if report:
        yield pair(
            ctx,
            report,
            row["meta"]["category_loss_weight"]
            if cat == row["meta"]["category_annotation"]["scam_category"]
            else 1.0,
        )


def examples(role, investigator, decider, labels=None):
    rows = read_json(investigator)
    bundle = read_json(decider)
    approved = eligibility(rows, bundle["trajectory_manifest"], labels)
    samples = []
    weights = []
    assessments = {}
    for e in bundle["examples"]:
        if e["split"] == "train" and e["task_type"] == "explicit_target_reference":
            assessments.setdefault(e["provenance"]["trajectory_id"], e)
    derived = [] if role == "decider" else None
    for row in rows:
        if row["id"] in approved:
            for sample in investigator_examples(
                row, approved[row["id"]], assessments.get(row["id"]), derived
            ):
                if role == "investigator":
                    samples.append(sample)
    if role == "decider":
        for e in bundle["examples"]:
            rid = e["provenance"]["trajectory_id"]
            if e["split"] != "train" or rid not in approved:
                continue
            if e["task_type"] == "category_comparison":
                st = e["input"]["state"]
                category = st[
                    "first_category" if e["targets"]["decision"] else "second_category"
                ]
                if category != approved[rid][1]:
                    continue
            samples.append((e["messages"][:-1], e["answer"], 1.0))
            weights.append(e["recommended_sampling_weight"])
        for prompt, answer, weight in derived:
            samples.append((prompt, answer, 1.0))
            weights.append(weight)
    if not samples:
        raise ValueError(
            "No eligible training examples. Check the input files and human label join."
        )
    return (
        samples,
        weights,
        {
            "eligible_train_trajectories": len(approved),
            "examples": len(samples),
            "labels": "human manifest" if labels else "provisional",
        },
    )
