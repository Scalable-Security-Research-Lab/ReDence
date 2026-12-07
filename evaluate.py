"""Investigate the URLs in framework/urls.csv, or one public HTTP(S) URL supplied with -i."""

import argparse
import csv
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

from framework.redence_protocol import web_url
from framework.runner import RunConfig, Worker, log_text

DEFAULT_CSV = Path(__file__).resolve().parent / "framework" / "urls.csv"


def checked_url(value):
    url = value.strip()
    if (
        not web_url(url)
        or any(c.isspace() or not c.isprintable() for c in url)
        or urlsplit(url).port not in (None, 80, 443)
    ):
        raise ValueError(
            "Expected a public HTTP(S) URL on port 80 or 443 without credentials."
        )
    return url


def read_targets(path):
    targets = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if sorted(reader.fieldnames or []) != ["url", "url_id"]:
            raise ValueError(f"{path} needs the CSV header url_id,url")
        for row in reader:
            url_id = (row["url_id"] or "").strip()
            if None in row or not url_id or row["url"] is None:
                raise ValueError(
                    f"{path}, line {reader.line_num}: expected url_id and url"
                )
            if url_id in seen:
                raise ValueError(
                    f"{path}, line {reader.line_num}: duplicate url_id {url_id!r}"
                )
            try:
                url = checked_url(row["url"])
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
            seen.add(url_id)
            targets.append((url_id, url))
    if not targets:
        raise ValueError(f"{path} contains no websites")
    return targets


def evaluate(targets, config, destination):
    if destination is not None:
        if destination.exists():
            raise FileExistsError(
                f"{destination} already exists. Choose a new output with -o."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
    for role in ("investigator", "decider"):
        path = getattr(config, role)
        if not (path / "redence.json").is_file():
            raise FileNotFoundError(
                f"Missing {role} adapter in {path}. Run training/train_{role}.py "
                f"or supply --{role} with a trained adapter directory."
            )

    with ExitStack() as stack:
        worker = Worker(config)
        stack.callback(worker.close)
        print("Loading trained adapters…", file=sys.stderr, flush=True)
        stream = sys.stdout
        for index, (url_id, url) in enumerate(targets, 1):
            position = f"{index}/{len(targets)} | {log_text(url_id)}"
            report, seconds = worker.investigate(url, position)
            row = {**report, "url_id": url_id, "seconds": round(seconds, 3)}
            if index == 1 and destination is not None:
                stream = stack.enter_context(destination.open("x", encoding="utf-8"))
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(
                f"[{position}] {url} | {report['status']} | {report['verdict']} | {seconds:.1f}s",
                file=sys.stderr,
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "-i",
        "--input-url",
        metavar="URL",
        help="Investigate one URL and write JSON to stdout.",
    )
    inputs.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        metavar="FILE",
        help="Batch input (default: framework/urls.csv inside the release).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="New results file (batch default: results.jsonl).",
    )
    parser.add_argument(
        "--investigator",
        type=Path,
        default=RunConfig.investigator,
        help="Trained Investigator adapter directory.",
    )
    parser.add_argument(
        "--decider",
        type=Path,
        default=RunConfig.decider,
        help="Trained Decider adapter directory.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=RunConfig.seconds,
        help="Wall-clock budget per website (default: 120).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=RunConfig.max_steps,
        help="Maximum investigation steps per website (default: 12).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.max_steps < 1:
        parser.error("--seconds and --max-steps must be positive and finite")
    destination = args.output
    try:
        if args.input_url is not None:
            targets = [("single", checked_url(args.input_url))]
        else:
            targets = read_targets(args.csv)
            destination = destination or Path("results.jsonl")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    config = RunConfig(args.investigator, args.decider, args.seconds, args.max_steps)
    try:
        evaluate(targets, config, destination)
    except (OSError, RuntimeError, EOFError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
