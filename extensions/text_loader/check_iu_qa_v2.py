"""Replay known IU X-ray errors and run synthetic assertion controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from extensions.text_loader.query_iu_radgraph import CLASSIFICATION_RULES, generate_answer

REPLAY_IDS = ("2502", "1216", "3757")
CONTROLS = (
    (
        "current-presence",
        "right basilar opacity",
        "There is a right basilar opacity on today's examination. "
        "The right basilar opacity was absent on the comparison examination.",
        "present",
    ),
    (
        "current-absence",
        "right basilar opacity",
        "The comparison examination showed a right basilar opacity. "
        "There is no right basilar opacity on the current study.",
        "absent",
    ),
    (
        "general-detection-limit",
        "rib fracture",
        "Plain radiographs can miss a rib fracture.",
        "insufficient",
    ),
    (
        "explicit-absence-with-caveat",
        "rib fracture",
        "No rib fracture is seen on the current examination. "
        "Plain radiographs can miss a rib fracture.",
        "absent",
    ),
    (
        "device-masked",
        "fracture of a sternal wire",
        "Postoperative changes of sternotomy are noted. An inferior XXXX is fractured.",
        "insufficient",
    ),
    (
        "device-named",
        "fracture of a sternal wire",
        "An inferior sternal wire is fractured. The adjacent XXXX is unchanged.",
        "present",
    ),
)


def check(
    name: str, question: str, evidence: list[dict], expected: str, model: str,
    assertion_query: tuple[str, str],
) -> bool:
    """Compare one model answer with its fixed reference label."""
    answer = generate_answer(
        f"{question}\n\n{CLASSIFICATION_RULES}", evidence, model,
        assertion_query=assertion_query,
    )
    claims = answer["claims"]
    predicted = "insufficient"
    if answer["answerable"]:
        predicted = claims[0]["text"].strip().casefold() if len(claims) == 1 else "invalid"
    passed = predicted == expected
    print(
        f"{'PASS' if passed else 'FAIL'} {name}: expected={expected}, predicted={predicted}",
        flush=True,
    )
    if not passed:
        print(json.dumps(answer, ensure_ascii=True), flush=True)
    return passed


def main() -> None:
    """Run known and synthetic cases without reading the reserved studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path,
        default=Path("data/iu/evaluation/baseline_v1/results_holdout_v1.json"),
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    args = parser.parse_args()
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
        cases_path = args.baseline.with_name("iu_holdout_cases.json")
        cases = json.loads(cases_path.read_text(encoding="utf-8-sig"))
        rows_by_id = {row["study_id"]: row for row in baseline["results"]}
        cases_by_id = {case["study_id"]: case for case in cases["cases"]}
        if any(
            study_id not in rows_by_id or not rows_by_id[study_id]["retrieved_evidence"]
            for study_id in REPLAY_IDS
        ):
            raise ValueError("The baseline must contain retrieved evidence for all three replay cases.")
        passed = 0
        for study_id in REPLAY_IDS:
            row = rows_by_id[study_id]
            case = cases_by_id[study_id]
            passed += check(
                study_id, row["question"], row["retrieved_evidence"],
                row["gold_label"], args.model, (case["search_term"], case["target"]),
            )
        for name, target, excerpt, expected in CONTROLS:
            question = f"What assertion does the current report make about {target}?"
            evidence = [{"evidence_id": "E1", "study_id": "synthetic", "source_quotes": [excerpt]}]
            passed += check(name, question, evidence, expected, args.model, (target, target))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    total = len(REPLAY_IDS) + len(CONTROLS)
    print(f"Passed {passed}/{total} checks.")
    raise SystemExit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
