"""Generate resumable community drafts with a CPU model served by local Ollama."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from extensions.text_loader.community_summary_common import (
    SYSTEM,
    digest,
    load_inputs,
    read_json,
    validate_report,
    write_json,
)


MODEL = "qwen3:4b-instruct-2507-q4_K_M"
CONFIG = {
    "backend": "ollama_local",
    "model": MODEL,
    "revision": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
    "prompt_version": "iu_summary_v1",
    "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
    "options": {
        "num_ctx": 16384,
        "num_predict": 1024,
        "temperature": 0,
        "seed": 42,
        "num_gpu": 0,
    },
}
LOG = logging.getLogger("iu_local_summaries")


def _request(path: str, payload: dict | None = None) -> dict:
    """Call only the loopback Ollama service, bypassing system proxy settings."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        "http://127.0.0.1:11434" + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=1800) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Open Ollama on this computer, then rerun this command."
        ) from exc
    if "error" in result:
        raise RuntimeError(f"Ollama: {result['error']}")
    return result


@contextmanager
def _output_lock(output: Path) -> Iterator[None]:
    """Release the output-directory lock when the process stops or is interrupted."""
    with (output / ".worker.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    "Another worker is using this results folder."
                ) from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    "Another worker is using this results folder."
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _schema(context: dict) -> dict:
    """Restrict output fields and citations to the supplied evidence IDs."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": 160},
            "summary": {"type": "string", "minLength": 1, "maxLength": 2000},
            "findings": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "text": {"type": "string", "minLength": 1, "maxLength": 800},
                        "evidence_ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 5,
                            "items": {
                                "type": "string",
                                "enum": [f["id"] for f in context["facts"]],
                            },
                        },
                    },
                    "required": ["text", "evidence_ids"],
                },
            },
        },
        "required": ["title", "summary", "findings"],
    }


def _generate(context: dict) -> dict:
    """Retry an invalid draft once without removing any supplied evidence."""
    correction = ""
    for attempt in range(2):
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(context, ensure_ascii=False) + correction,
            },
        ]
        # Qwen's byte-level tokenizer cannot exceed this conservative input bound.
        prompt_bound = sum(len(m["content"].encode("utf-8")) for m in messages) + 512
        if (
            prompt_bound + CONFIG["options"]["num_predict"]
            > CONFIG["options"]["num_ctx"]
        ):
            raise ValueError(
                "Evidence exceeds the context budget; no facts were truncated."
            )
        response = _request(
            "/api/chat",
            {
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "format": _schema(context),
                "options": CONFIG["options"],
                "keep_alive": "10m",
            },
        )
        try:
            if (
                response.get("done") is not True
                or response.get("done_reason") == "length"
            ):
                raise ValueError("Generation did not finish within the output budget.")
            report = json.loads(response["message"]["content"])
            validate_report(report, context)
            return report
        except (ValueError, TypeError, KeyError) as exc:
            if attempt:
                raise ValueError(
                    "Ollama returned an invalid or incorrectly cited draft."
                ) from exc
            correction = "\nCorrect the JSON and cite only supplied fact IDs. " + str(
                exc
            )
    raise RuntimeError("No valid draft was generated.")


def _run(inputs: Path, output: Path) -> None:
    """Save each completed draft and reject mixed input or model versions."""
    source, contexts = load_inputs(inputs)
    run = {
        "format": "iu_community_summaries_v1",
        "input_bundle_id": source["bundle_id"],
        "analysis_id": source["analysis_id"],
        "communities": len(contexts),
        "config": CONFIG,
        "review_status": "unreviewed",
    }
    run["fingerprint"] = digest(run)
    manifest = output / "manifest.json"
    if manifest.exists() and read_json(manifest) != run:
        raise ValueError(
            "Results belong to another input/model run. Use a new output folder."
        )
    existing = {p.stem for p in (output / "reports").glob("*.json")}
    if existing - set(source["files"]):
        raise ValueError("Unexpected report files in the results folder.")
    models = _request("/api/tags")["models"]
    if not any(
        m["name"] == MODEL and m["digest"] == CONFIG["revision"] for m in models
    ):
        raise RuntimeError(
            f"Expected model is missing or changed. Run: ollama pull {MODEL}"
        )
    LOG.info("Ollama version: %s", _request("/api/version")["version"])
    LOG.info("CPU model: %s; communities: %s", MODEL, len(contexts))
    write_json(manifest, run)
    summary = {
        "status": "partial",
        "communities": len(contexts),
        "written": 0,
        "reused": 0,
        "failed": [],
    }
    write_json(output / "summary.json", summary)
    for index, (path, context) in enumerate(contexts, 1):
        target = output / "reports" / path.name
        try:
            if target.exists():
                saved = read_json(target)
                if (
                    saved["community_id"] != path.stem
                    or saved["input_sha256"] != digest(context)
                    or saved["run_fingerprint"] != run["fingerprint"]
                    or saved["review_status"] != "unreviewed"
                ):
                    raise ValueError("Saved draft conflicts with its source or model.")
                validate_report(saved["report"], context)
                summary["reused"] += 1
            else:
                LOG.info(
                    "Generating %s/%s; community=%s",
                    index,
                    len(contexts),
                    context["cluster_id"],
                )
                report = _generate(context)
                write_json(
                    target,
                    {
                        "community_id": path.stem,
                        "input_sha256": digest(context),
                        "run_fingerprint": run["fingerprint"],
                        "review_status": "unreviewed",
                        "report": report,
                    },
                )
                summary["written"] += 1
        except Exception as exc:
            summary["failed"].append(
                {"community_id": path.stem, "error": f"{type(exc).__name__}: {exc}"}
            )
            write_json(output / "summary.json", summary)
            raise
        write_json(output / "summary.json", summary)
        LOG.info(
            "Processed %s/%s; written=%s; reused=%s",
            index,
            len(contexts),
            summary["written"],
            summary["reused"],
        )
    summary["status"] = "complete"
    write_json(output / "summary.json", summary)
    LOG.info("%s", json.dumps(summary, indent=2))
    LOG.info("LOCAL COMMUNITY SUMMARIES COMPLETE.")


def main() -> None:
    """Run one local CPU worker and retain logs and drafts across restarts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default="data/iu/enrichment_v1/inputs")
    parser.add_argument("--output", default="data/iu/enrichment_v1/results_local")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = output / f"local-summary-{stamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    LOG.info("Log: %s", log_path.resolve())
    try:
        with _output_lock(output):
            _run(Path(args.inputs), output)
    except KeyboardInterrupt:
        LOG.info("Interrupted. Run the same command to reuse completed drafts.")
        raise SystemExit(130) from None
    except Exception:
        LOG.exception("Local summarization stopped. Completed drafts were retained.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
