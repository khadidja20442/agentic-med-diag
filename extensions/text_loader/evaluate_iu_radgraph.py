"""Evaluate assertion classification and evidence retrieval for IU X-ray V2."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import urllib.error
import zipfile
from pathlib import Path

from extensions.text_loader import query_iu_radgraph
from extensions.text_loader.enrich_radgraph import _client
from extensions.text_loader.query_iu_radgraph import (
    ANALYSIS_ID,
    CLASSIFICATION_RULES,
    QUERY,
    generate_answer,
    select_evidence,
)

LABELS = ("present", "absent", "uncertain", "insufficient")
K = 5

# label, study ID, search term, target, gold community ID, gold fact ID, source excerpt
CASES = (
    (
        'present', '91', 'pneumothorax',
        'right pneumothorax',
        '01ce8e5d-2d0f-5254-99a0-536af3d2a4bf', 'F1',
        'There is a moderate sized right pneumothorax',
    ),
    (
        'absent', '209', 'aortic transection',
        'aortic transection',
        '013abba5-38fa-5f07-a979-dd127a068118', 'F1',
        'No evidence of aortic transection',
    ),
    (
        'uncertain', '2689', 'pulmonary lesion',
        'an underlying pulmonary lesion',
        '05e723ed-7517-5be2-83dd-6b2b34653dfb', 'F1',
        'an underlying pulmonary lesion cannot be excluded',
    ),
    (
        'insufficient', '1503', 'prevertebral',
        'prevertebral soft tissue swelling',
        '', '',
        '',
    ),
    (
        'present', '2092', 'rounded opacity',
        'a rounded opacity in the right lower zone',
        '02c13a5f-5d01-5f22-a571-fa1acd511a93', 'F1',
        'there is a rounded opacity in the right lower zone',
    ),
    (
        'absent', '1879', 'cavities',
        'cavitations',
        '00f2b198-c8ca-5107-8760-0c17eb17c79f', 'F1',
        'No cavitations',
    ),
    (
        'uncertain', '1739', 'non-displaced fracture',
        'a nondisplaced fracture along the anterior sternum',
        '12a4ba29-2633-52c2-a8da-1d00ef88bb75', 'F1',
        'may represent an age - indeterminate nondisplaced fracture',
    ),
    (
        'insufficient', '3881', 'tip',
        'an implanted venous port',
        '', '',
        '',
    ),
    (
        'present', '534', 'perihilar scar',
        'left perihilar scarring',
        '16c6d619-5cc9-51e3-b0bd-46e0cdf2042b', 'F1',
        'Left perihilar scarring is noted in the upper lobe',
    ),
    (
        'absent', '3966', 'dislocation',
        'dislocation on the knee examination',
        '02d05857-8ee3-510e-b58b-00986813d464', 'F1',
        'There is no fracture or dislocation',
    ),
    (
        'uncertain', '2220', 'heart failure',
        'mild heart failure',
        '19beacbc-14e3-57da-b076-1a1cd946ea3b', 'F13',
        'Mild heart failure versus volume overload',
    ),
    (
        'insufficient', '2759', 'focal air',
        'focal airspace consolidation',
        '', '',
        '',
    ),
    (
        'present', '1571', 'mass density',
        'a mass density in the left midlung zone',
        '2713ac38-67d0-59a3-a470-011069adc91a', 'F1',
        'A mass density is present in the left midlung zone',
    ),
    (
        'absent', '459', 'radiopaque foreign bodies',
        'radiopaque foreign bodies',
        '056e0256-e7b3-5f66-a2dc-a335187b8bac', 'F1',
        'No radiopaque foreign bodies are present',
    ),
    (
        'uncertain', '101', 'chronic dislocation',
        'chronic dislocation of the left humerus',
        '1cdae8d1-f96c-5c31-b892-1c40e3745f0e', 'F1',
        'probable chronic dislocation of the left humerus',
    ),
    (
        'insufficient', '2383', 'interrupted',
        'interruption of sternotomy wires',
        '', '',
        '',
    ),
    (
        'present', '3839', 'atelectasis',
        'streaky areas of atelectasis',
        '05e8e27b-dace-5cb4-946a-b1f106b6a921', 'F1',
        'streaky areas of atelectasis',
    ),
    (
        'absent', '2340', 'mechanical obstruction',
        'mechanical obstruction',
        '094b5f49-6182-513a-80b8-c8568e60cdcf', 'F1',
        'No mechanical obstruction',
    ),
    (
        'uncertain', '2003', 'calcific tendinitis',
        'right shoulder calcific tendinitis',
        '2936d424-3c07-5179-9f3a-9ff25d09ac3d', 'F1',
        'Possible right shoulder calcific tendinitis',
    ),
    (
        'insufficient', '3527', 'aortic aneurysm',
        'an aortic aneurysm',
        '', '',
        '',
    ),
    (
        'present', '491', 'atelectatic opacities',
        'persistent bibasilar atelectatic opacities',
        '28f66868-82ec-5194-8bc2-5b95b52d2574', 'F1',
        'persistent bibasilar atelectatic opacities',
    ),
    (
        'absent', '1052', 'acute infiltrate',
        'an acute infiltrate',
        '0a3e29e1-e2ad-5a9a-b3bf-348b7dcd5c8a', 'F9',
        'without acute infiltrate',
    ),
    (
        'uncertain', '2618', 'minimal atelectasis',
        'minimal atelectasis as the cause of the left retrocardiac opacity',
        '23069b55-a63c-580e-973b-32f60ff7a10c', 'F1',
        'may represent minimal atelectasis or small focus of airspace disease',
    ),
    (
        'insufficient', '3124', 'bronchiectasis',
        'bronchiectasis',
        '', '',
        '',
    ),
    (
        'present', '802', 'vp shunt tubing',
        'VP shunt tubing',
        '29fe5b26-fd56-5d63-ba63-3b5d3804d47a', 'F1',
        'VP shunt tubing noted',
    ),
    (
        'absent', '798', 'cardiac enlargement',
        'heart enlargement',
        '19beacbc-14e3-57da-b076-1a1cd946ea3b', 'F9',
        'The heart is not enlarged',
    ),
    (
        'uncertain', '1417', 'emphysematous bullae',
        'emphysematous bullae',
        '4c6c449d-5da8-5ca7-8c24-f47893ac6dde', 'F1',
        'could suggest emphysematous bullae',
    ),
    (
        'insufficient', '2611', 'lung abscess',
        'a lung abscess',
        '', '',
        '',
    ),
    (
        'present', '2729', 'bullet fragments',
        'retained bullet fragments',
        '3045b0a3-8613-5b6c-81d8-868c5c7a8c81', 'F1',
        'bullet fragments noted within the left upper and lower lobes',
    ),
    (
        'absent', '3729', 'dilated loops',
        'dilated loops of bowel',
        '1954aab5-174d-5704-b32a-4959fa763b01', 'F12',
        'There are no dilated loops of bowel',
    ),
    (
        'uncertain', '1700', 'lipoma',
        'a lipoma as the cause of the left lateral chest finding',
        '6eee7b27-24b0-57d5-b50a-8fbd04d25ff4', 'F1',
        "may represent the patient ' s lipoma",
    ),
    (
        'insufficient', '3148', 'clavicular fracture',
        'a clavicular fracture',
        '', '',
        '',
    ),
)

def load_cases(path: Path) -> tuple[dict, tuple]:
    """Load a held-out benchmark with one case per unused study."""
    benchmark = json.loads(path.read_text(encoding="utf-8-sig"))
    expected_hash = benchmark.get("frozen_query_sha256_text", "")
    if not benchmark.get("split") or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("Cases file must specify a split and a frozen query SHA-256.")

    fields = ("label", "study_id", "search_term", "target", "community_id", "fact_id", "quote")
    used_studies = {case[1] for case in CASES} | {"2289", "3279", "3626", "999999"}
    cases = []
    for row in benchmark.get("cases", []):
        case = tuple(row.get(field) for field in fields)
        if not all(isinstance(value, str) for value in case):
            raise ValueError("Every case must specify all seven case fields as strings.")
        label, study, term, target, *reference = case
        if label not in LABELS or not study.isdecimal() or not term.strip() or not target.strip():
            raise ValueError(f"Invalid case for study {study!r}.")
        if study in used_studies:
            raise ValueError(f"Study {study} appears more than once or was used in development.")
        valid_reference = all(reference) if label != "insufficient" else not any(reference)
        if not valid_reference:
            raise ValueError(f"Unexpected gold evidence fields for study {study}.")
        used_studies.add(study)
        cases.append(case)
    if not cases:
        raise ValueError("The cases file contains no cases.")
    return benchmark, tuple(cases)


def source_text(value: str) -> str:
    """Normalize whitespace and case for source matching."""
    return " ".join(value.casefold().split())


def matching_evidence(case: tuple, evidence: list[dict]) -> list[str]:
    """Find retrieved references that support the case's adjudicated gold span."""
    _, study, _, _, community, fact, quote = case
    if not community:
        return []
    return [
        item["evidence_id"]
        for item in evidence
        if item["study_id"] == study
        and (
            (item["community_id"], item["fact_id"]) == (community, fact)
            or any(source_text(quote) in source_text(part) for part in item["source_quotes"])
        )
    ]


def score(results: list[dict], retrieval_only: bool) -> dict:
    """Calculate retrieval and classification scores as fractions."""
    retrieval_cases = [row for row in results if row["gold_fact_id"]]
    retrieved = sum(bool(row["supporting_ids"]) for row in retrieval_cases)
    metrics = {
        "cases": len(results),
        "retrieval": {
            "recall_at_5": retrieved / len(retrieval_cases) if retrieval_cases else None,
            "hits": retrieved,
            "scorable_cases": len(retrieval_cases),
            "scope": "term plus study_id",
        },
    }
    if retrieval_only:
        return metrics
    columns = (*LABELS, "invalid")
    matrix = {label: dict.fromkeys(columns, 0) for label in LABELS}
    for row in results:
        matrix[row["gold_label"]][row["predicted_label"]] += 1
    per_class = {}
    for label in LABELS:
        support = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        correct = matrix[label][label]
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else None
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * correct / (support + predicted) if support else None,
            "support": support,
        }
    scores = [item["f1"] for item in per_class.values()]
    metrics["classification"] = {
        "accuracy": sum(matrix[label][label] for label in LABELS) / len(results),
        "macro_f1": sum(scores) / len(scores) if all(v is not None for v in scores) else None,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "invalid_outputs": sum(row["invalid"] for row in matrix.values()),
    }
    return metrics


def diagnose(row: dict) -> list[str]:
    """Separate possible retrieval, classification, and citation problems."""
    checks = []
    if row["gold_fact_id"] and not row["supporting_ids"]:
        checks.append("gold_evidence_missing")
    predicted = row.get("predicted_label")
    if predicted is None:
        return checks
    if predicted == "invalid":
        checks.append("invalid_model_output")
    elif predicted != row["gold_label"]:
        if row["supporting_ids"] or row["gold_label"] == "insufficient":
            checks.append("classification_error_with_available_context")
        else:
            checks.append("wrong_label_after_retrieval_miss")
    if row["supporting_ids"] and predicted in LABELS[:3] and not row["cites_support"]:
        checks.append("gold_support_not_cited")
    return checks


def evaluate_case(case: tuple, evidence: list[dict], args: argparse.Namespace) -> dict:
    """Run a single case and retain evidence needed to audit its score."""
    label, study, term, target, community, fact, quote = case
    question = f"What assertion does the report for study {study} make about {target}?"
    result = {
        "study_id": study,
        "question": question,
        "search_term": term,
        "gold_label": label,
        "gold_community_id": community or None,
        "gold_fact_id": fact or None,
        "gold_quote": quote or None,
        "supporting_ids": matching_evidence(case, evidence),
        "retrieved_evidence": evidence,
    }
    if not args.retrieval_only:
        try:
            answer = generate_answer(
                f"{question}\n\n{CLASSIFICATION_RULES}",
                evidence,
                args.model,
                assertion_query=(term, target),
            )
        except ValueError as exc:
            if isinstance(exc.__cause__, (OSError, urllib.error.HTTPError)):
                raise RuntimeError(str(exc)) from exc
            result.update(predicted_label="invalid", model_error=str(exc), cites_support=False)
        else:
            claims = answer["claims"]
            predicted = "insufficient" if not answer["answerable"] else "invalid"
            if answer["answerable"] and len(claims) == 1:
                text = claims[0]["text"].casefold().strip()
                if text in LABELS[:3]:
                    predicted = text
            result.update(
                predicted_label=predicted,
                answer=answer,
                cites_support=any(
                    claim["evidence_id"] in result["supporting_ids"] for claim in claims
                ),
            )
    result["diagnostics"] = diagnose(result)
    return result


def archive_rows(path: Path) -> list[dict]:
    """Read the final v2 snapshot for a retrieval-only run."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        report_names = sorted(
            name for name in archive.namelist()
            if re.fullmatch(r"reports/[^/]+\.json", name)
        )
        if (
            manifest["analysis_id"] != ANALYSIS_ID
            or len(report_names) != manifest["communities"]
        ):
            raise ValueError("Expected the complete final v2 archive for this analysis.")
        rows = []
        for name in report_names:
            report = json.loads(archive.read(name))
            rows.append({
                "community_id": report["community_id"],
                "title": report["report"]["title"],
                "findings_json": json.dumps(report["report"]["findings"]),
                "audit_json": json.dumps(report["audit"]),
            })
    return rows


async def graph_rows(graph: str) -> list[dict]:
    """Read the active v2 report nodes without modifying the graph."""
    async with _client(graph) as client:
        return await client.execute_query(QUERY, {"analysis_id": ANALYSIS_ID}, read_only=True)


def save_result(path: Path, data: dict) -> None:
    """Save a checkpoint atomically so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args: argparse.Namespace) -> None:
    """Evaluate a fixed benchmark and resume only a matching checkpoint."""
    benchmark, available = load_cases(args.cases_file) if args.cases_file else ({}, CASES)
    if args.limit_cases is not None and not 1 <= args.limit_cases <= len(available):
        raise ValueError(f"--limit-cases must be between 1 and {len(available)}.")
    cases = available[:args.limit_cases]
    records = archive_rows(args.archive) if args.archive else asyncio.run(graph_rows(args.graph))
    if not records:
        raise ValueError("No linked reports were found for the specified analysis.")
    selections = [select_evidence(records, case[2], case[1], K) for case in cases]
    config = {
        "analysis_id": ANALYSIS_ID,
        "model": None if args.retrieval_only else args.model,
        "answer_policy": None if args.retrieval_only else "explicit_possibility_clause_v1",
        "retrieval_only": args.retrieval_only,
        "cases": len(cases),
        "fingerprint": hashlib.sha256(
            json.dumps([cases, selections, CLASSIFICATION_RULES], sort_keys=True).encode()
        ).hexdigest(),
    }
    if benchmark:
        query_source = Path(query_iu_radgraph.__file__).read_text(encoding="utf-8-sig")
        actual_hash = hashlib.sha256(query_source.encode()).hexdigest()
        config.update(
            split=benchmark["split"],
            query_sha256_text=actual_hash,
            query_source_matches_frozen=actual_hash == benchmark["frozen_query_sha256_text"],
        )
        if not config["query_source_matches_frozen"]:
            print("Installed query module differs from the frozen development version.", file=sys.stderr)
    result = {"status": "running", "config": config, "results": []}
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["config"] != config:
            raise ValueError("The existing output belongs to another run. Choose a new --output.")
    done = result["results"]
    if len(done) > len(cases) or any(
        row["study_id"] != case[1] for row, case in zip(done, cases)
    ):
        raise ValueError("The checkpoint has an unexpected case sequence.")
    if done:
        print(f"Resuming after {len(done)} completed cases.", file=sys.stderr)
    for i, (case, evidence) in enumerate(zip(cases, selections, strict=True), start=1):
        if i <= len(done):
            continue
        print(f"[{i}/{len(cases)}] Study {case[1]} | {case[2]}", file=sys.stderr, flush=True)
        done.append(evaluate_case(case, evidence, args))
        save_result(args.output, result)
    result["metrics"] = score(done, args.retrieval_only)
    result["status"] = "complete"
    save_result(args.output, result)
    print(json.dumps(result["metrics"], indent=2))
    print(f"Detailed results: {args.output}", file=sys.stderr)


def main() -> None:
    """Run the benchmark from the project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="iu_text")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--cases-file", type=Path, help="Use a fixed held-out benchmark JSON file.")
    parser.add_argument("--limit-cases", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.output is None:
        name = "results_holdout_v1.json" if args.cases_file else "results.json"
        args.output = Path("data/iu/evaluation") / name
    if args.archive and not args.retrieval_only:
        parser.error("--archive requires --retrieval-only.")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\nCompleted cases are saved in {args.output} if any ran.\n")


if __name__ == "__main__":
    main()
