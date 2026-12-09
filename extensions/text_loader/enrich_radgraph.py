"""Persist lexical identities, export cited contexts, and import summary drafts."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from am_diag.common.cypher.loader import load
from am_diag.common.data_models.connection import GraphConnection
from am_diag.db.graph.neo4j import Neo4jClient
from am_diag.db.graph.settings import Neo4jSettings
from extensions.text_loader.community_summary_common import (
    CONFIG,
    digest,
    load_inputs,
    read_json,
    validate_report,
    write_json,
)
from extensions.text_loader.summarize_radgraph_local import CONFIG as LOCAL_CONFIG
from extensions.text_loader.review_community_summaries import (
    CONFIG as REVIEW_CONFIG, validate_review,
)


SOURCE = "iu_xray_reference_report"
SCOPE = "iu_radgraph_v1"


def _client(graph: str) -> Neo4jClient:
    """Use the existing graph registry and its environment-based credentials."""
    registry = read_json(
        Path(os.environ.get("AM_DIAG_REGISTRY_PATH", ".am_diag/registry.json"))
    )
    connection = GraphConnection.model_validate(registry["graphs"][graph]["neo4j"])

    user, password = (
        os.environ.get(name or "")
        for name in (connection.user_env, connection.password_env)
    )

    if connection.backend != "neo4j" or not user or not password:
        raise ValueError("Use the registered Neo4j graph and --env-file .env.")

    return Neo4jClient(
        Neo4jSettings(
            uri=connection.uri,
            user=user,
            password=password,
            database=connection.database,
        )
    )


def _queries() -> dict:
    parts = re.split(r"(?m)^// query: ([a-z_]+)\s*$", load("iu_radgraph_enrich"))
    return dict(zip(parts[1::2], parts[2::2], strict=True))


async def _snapshot(
    client: Neo4jClient, queries: dict, args: argparse.Namespace
) -> tuple:
    """Reject incomplete runs or changed community assignments before writing."""
    final = read_json(Path(args.finalization))
    manifest = read_json(Path(args.bundle) / "manifest.json")
    exported = read_json(Path(args.bundle) / "summary.json")

    if final["status"] != "complete" or exported["status"] != "complete":
        raise ValueError("Complete the export and finalization first.")

    params = {
        "source": SOURCE,
        "scope": SCOPE,
        "run": digest(manifest),
        "analysis_id": final["analysis_id"],
    }

    data = {}

    for name in ("documents", "mentions", "relations", "communities"):
        data[name] = await client.execute_query(queries[name], params, read_only=True)

    if (
        len(data["documents"]) != final["reports"]
        or len({d["study_id"] for d in data["documents"]}) != final["reports"]
        or any(d["run"] != params["run"] for d in data["documents"])
        or len(data["mentions"]) != exported["mentions"]
        or len(data["relations"]) != exported["relations"]
        or len(data["communities"]) != final["communities"]
        or any(
            c["analysis_id"] != params["analysis_id"] or c["run"] != params["run"]
            for c in data["communities"]
        )
    ):
        raise ValueError("Neo4j and the recorded finalization do not match.")

    return final, params, data


def _excerpt(mention: dict, documents: dict) -> dict:
    """Quote a bounded window from the stored tokenized report."""
    tokens = documents[mention["study_id"]]["tokenized_text"].split()
    start, end = mention["start_ix"], mention["end_ix"]

    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start <= end < len(tokens)
        or " ".join(tokens[start : end + 1]) != mention["text"]
    ):
        raise ValueError("A mention no longer matches its stored report span.")

    left, right = max(0, start - 12), min(len(tokens), end + 13)

    return {
        "study_id": mention["study_id"],
        "mention_id": mention["id"],
        "excerpt": " ".join(tokens[left:right]),
        "excerpt_token_start": left,
        "excerpt_token_end_exclusive": right,
    }


def _plans(data: dict, params: dict) -> tuple:
    """Build assertion-aware identities and bounded, source-linked contexts."""
    documents = {d["study_id"]: d for d in data["documents"]}
    communities = {c["id"]: c for c in data["communities"]}
    mentions, canonical, members = {}, [], defaultdict(list)

    for m in data["mentions"]:
        if (
            m["id"] in mentions
            or m["run"] != params["run"]
            or m["study_id"] != m["document_study"]
            or len(m["communities"]) != 1
            or m["communities"][0] not in communities
        ):
            raise ValueError("Invalid mention identity or community membership.")

        label = "::".join(
            [m["kind"], *(["measurement"] if m["measurement"] else []), m["assertion"]]
        )

        if (
            m["raw_label"] != label
            or type(m["measurement"]) is not bool
            or m["kind"] not in {"Anatomy", "Observation"}
            or m["assertion"]
            not in {"definitely present", "definitely absent", "uncertain"}
        ):
            raise ValueError(
                "Mention fields disagree with the original RadGraph label."
            )

        name = re.sub(r"\s+", " ", m["text"]).strip().casefold()
        key = [
            params["run"],
            m["kind"],
            m["assertion"],
            m["measurement"],
            name,
        ]
        canonical_id = str(uuid5(NAMESPACE_URL, f"iu_canonical_v1:{json.dumps(key)}"))

        canonical.append(
            {
                "id": m["id"],
                "canonical_id": canonical_id,
                "canonical_name": name,
            }
        )

        mentions[m["id"]] = {
            **m,
            "canonical_id": canonical_id,
            "canonical_name": name,
        }
        members[m["communities"][0]].append(m["id"])
        _excerpt(m, documents)

    relations = defaultdict(lambda: defaultdict(list))

    for r in data["relations"]:
        a, b = mentions.get(r["head"]), mentions.get(r["tail"])

        if (
            not a
            or not b
            or r["run"] != params["run"]
            or a["study_id"] != b["study_id"]
            or r["type"] not in {"modify", "located_at", "suggestive_of"}
        ):
            raise ValueError("Invalid relation or provenance.")

        if a["communities"] == b["communities"]:
            key = a["canonical_id"], r["type"], b["canonical_id"]
            relations[a["communities"][0]][key].append((a, b))

    contexts = [
        _community_context(
            key,
            c,
            [mentions[m] for m in members[key]],
            relations[key],
            documents,
            params,
        )
        for key, c in communities.items()
    ]

    return canonical, contexts


def _community_context(
    community_id: str,
    community: dict,
    rows: list,
    internal_relations: dict,
    documents: dict,
    params: dict,
) -> dict:
    """Select balanced term and relation evidence for one community draft."""
    if len(rows) != community["mention_count"] or not rows:
        raise ValueError("Community member counts no longer match finalization.")

    term_groups = defaultdict(list)

    for m in rows:
        term_groups[m["canonical_id"]].append(m)

    if len(term_groups) != community["concept_count"]:
        raise ValueError("Community lexical identities differ from finalization.")

    terms = []

    for group in term_groups.values():
        m = group[0]

        terms.append(
            {
                "kind": "term",
                "term": m["canonical_name"],
                "entity_kind": m["kind"],
                "assertion": m["assertion"],
                "raw_label": m["raw_label"],
                "mentions": len(group),
                "studies": len({v["study_id"] for v in group}),
                "evidence": [_excerpt(m, documents)],
            }
        )

    buckets = defaultdict(list)

    for term in terms:
        buckets[term["raw_label"]].append(term)

    selected = []

    for label in sorted(buckets):
        selected.extend(
            sorted(
                buckets[label],
                key=lambda t: (-t["studies"], t["term"]),
            )[:2]
        )

    relation_buckets = defaultdict(list)

    for (_, kind, _), pairs in internal_relations.items():
        a, b = pairs[0]

        relation_buckets[a["assertion"]].append(
            {
                "kind": "relation",
                "type": kind,
                "head": {
                    "term": a["canonical_name"],
                    "assertion": a["assertion"],
                },
                "tail": {
                    "term": b["canonical_name"],
                    "assertion": b["assertion"],
                },
                "mentions": len(pairs),
                "studies": len({p[0]["study_id"] for p in pairs}),
                "evidence": [
                    _excerpt(a, documents),
                    _excerpt(b, documents),
                ],
            }
        )

    for status in sorted(relation_buckets):
        selected.extend(
            sorted(
                relation_buckets[status],
                key=lambda t: (-t["studies"], digest(t)),
            )[:2]
        )

    facts = [{"id": f"F{index}", **fact} for index, fact in enumerate(selected, 1)]

    return {
        "community_id": community_id,
        "cluster_id": community["cluster_id"],
        "analysis_id": params["analysis_id"],
        "facts": facts,
        "coverage": {
            "mentions": len(rows),
            "canonical_terms": len(term_groups),
            "studies": len({m["study_id"] for m in rows}),
            "assertion_labels": dict(Counter(m["raw_label"] for m in rows)),
            "internal_relations": sum(len(v) for v in internal_relations.values()),
            "selected_facts": len(facts),
            "scope": "selected evidence across reports",
        },
    }


async def _prepare(args: argparse.Namespace) -> None:
    """Persist canonical fields and export contexts without changing raw mentions."""
    queries = _queries()

    async with _client(args.graph) as client:
        final, params, data = await _snapshot(client, queries, args)
        canonical, contexts = _plans(data, params)

        expected = {
            "mentions": final["mentions"],
            "normalized_mentions": final["mentions"],
            "canonical_terms": final["lexical_concepts"],
        }

        if len({r["canonical_id"] for r in canonical}) != expected["canonical_terms"]:
            raise ValueError("Canonical term count differs from finalization.")

        async with client.transaction() as tx:
            for start in range(0, len(canonical), 1000):
                batch = canonical[start : start + 1000]

                if await tx.run(queries["canonical"], **params, records=batch) != [
                    {"written": len(batch)}
                ]:
                    raise RuntimeError("Canonicalization rolled back.")

            if await tx.run(queries["verify_canonical"], **params) != [expected]:
                raise RuntimeError("Canonicalization coverage verification failed.")

    output = Path(args.inputs)
    files = {}

    for context in contexts:
        write_json(
            output / "communities" / f"{context['community_id']}.json",
            context,
        )
        files[context["community_id"]] = digest(context)

    manifest = {
        "format": "iu_community_inputs_v1",
        "analysis_id": params["analysis_id"],
        "snapshot_sha256": digest(data),
        "communities": len(contexts),
        "files": files,
    }
    manifest["bundle_id"] = digest(manifest)

    write_json(output / "manifest.json", manifest)

    archive = output.parent / "community_inputs_v1.zip"

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        package.write(output / "manifest.json", "manifest.json")

        for community_id in files:
            path = output / "communities" / f"{community_id}.json"
            package.write(path, f"communities/{path.name}")

    print(
        json.dumps(
            {
                **expected,
                "communities": len(contexts),
                "archive": str(archive),
            },
            indent=2,
        )
    )
    print("COMMUNITY INPUTS READY.")


async def _import(args: argparse.Namespace) -> None:
    """Verify every draft and its source snapshot before activating report links."""
    source, inputs = load_inputs(Path(args.inputs))
    output = Path(args.results)

    manifest = read_json(output / "manifest.json")
    summary = read_json(output / "summary.json")

    if (
        manifest["format"] != "iu_community_summaries_v1"
        or manifest["communities"] != len(inputs)
        or summary["communities"] != len(inputs)
        or manifest["review_status"] != "unreviewed"
        or manifest["config"] not in (CONFIG, LOCAL_CONFIG, REVIEW_CONFIG)
        or manifest["input_bundle_id"] != source["bundle_id"]
        or manifest["analysis_id"] != source["analysis_id"]
        or manifest["fingerprint"]
        != digest({k: v for k, v in manifest.items() if k != "fingerprint"})
        or summary["status"] != "complete"
        or summary["failed"]
        or summary["written"] + summary["reused"] != len(inputs)
    ):
        raise ValueError(
            "The summary output is incomplete or belongs to a different run."
        )

    paths = {p.stem for p in (output / "reports").glob("*.json")}

    if paths != set(source["files"]):
        raise ValueError("Missing or unexpected summary files.")

    records = []

    for path, context in inputs:
        saved = read_json(output / "reports" / path.name)

        if (
            saved["community_id"] != path.stem
            or saved["input_sha256"] != digest(context)
            or saved["run_fingerprint"] != manifest["fingerprint"]
            or saved["review_status"] != "unreviewed"
        ):
            raise ValueError(f"Draft/source mismatch: {path.name}")

        report = saved["report"]
        validate_report(report, context)
        if manifest["config"] == REVIEW_CONFIG:
            validate_review(saved, context)
            correction = manifest["correction"]
            if (correction["input_bundle_id"] != source["bundle_id"]
                or correction["fingerprint"] != digest({k: v for k, v in correction.items() if k != "fingerprint"})
                or set(correction["parent_report_sha256"]) != set(source["files"])):
                raise ValueError("Invalid correction lineage.")

        report_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{manifest['fingerprint']}:{path.stem}",
            )
        )

        records.append(
            {
                "community_id": path.stem,
                "report_id": report_id,
                "props": {
                    "id": report_id,
                    "title": report["title"],
                    "summary": report["summary"],
                    "findings_json": json.dumps(report["findings"]),
                    "evidence_json": json.dumps(context["facts"]),
                    "coverage_json": json.dumps(context["coverage"]),
                    "model": manifest["config"]["model"],
                    "model_revision": manifest["config"]["revision"],
                    "analysis_id": source["analysis_id"],
                    "input_sha256": saved["input_sha256"],
                    "report_sha256": digest(report),
                    "run_fingerprint": manifest["fingerprint"],
                    "report_type": "llm_selected_evidence",
                    "language": "en",
                },
            }
        )

    queries = _queries()

    if manifest["config"] == REVIEW_CONFIG:
        for row, (path, _) in zip(records, inputs, strict=True):
            saved = read_json(output / "reports" / path.name)
            row["props"].update(
                report_type="llm_evidence_notes_v2",
                audit_json=json.dumps(saved["audit"]),
                validation_status=(
                    "source_text_reviewed"
                    if saved["audit"].get("source_review")
                    else "machine_checked"
                ),
                source_review_scope=(
                    saved["audit"].get("source_review", {}).get("scope", "")
                ),
                source_annotation_conflict=any(
                    flag["kind"] == "source_annotation_disagreement"
                    for flag in saved["audit"].get("source_review", {}).get("flags", [])
                ),
                correction_of=str(uuid5(NAMESPACE_URL, f"{correction['parent_fingerprint']}:{path.stem}")),
                original_report_sha256=correction["parent_report_sha256"][path.stem],
            )
    async with _client(args.graph) as client:
        _, params, current = await _snapshot(client, queries, args)

        if digest(current) != source["snapshot_sha256"]:
            raise ValueError(
                "The source graph changed after export; regenerate the contexts."
            )

        await client.execute_query(queries["schema"])

        expected = {
            "communities": len(records),
            "links": len(records),
            "reports": len(records),
        }

        async with client.transaction() as tx:
            if manifest["config"] == REVIEW_CONFIG and await tx.run(
                queries["review_parents"], **params, records=records
            ) != [{"matched": len(records)}]:
                raise ValueError("The active reports differ from the correction source.")
            await tx.run(queries["unlink_reports"], **params)

            if await tx.run(queries["reports"], **params, records=records) != [
                {"written": len(records)}
            ]:
                raise RuntimeError(
                    "Report import rolled back: conflicting or missing records."
                )

            if await tx.run(queries["verify_reports"], **params) != [expected]:
                raise RuntimeError("Report coverage verification failed.")

    print(
        json.dumps(
            {
                "status": "complete",
                **expected,
                "review_status": "unreviewed",
            },
            indent=2,
        )
    )
    print("COMMUNITY REPORT IMPORT COMPLETE.")


def main() -> None:
    """Run local preparation or import without loading an LLM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "import"))
    parser.add_argument("--graph", default="iu_text")
    parser.add_argument("--bundle", default="data/iu/radgraph_v1")
    parser.add_argument(
        "--finalization",
        default="data/iu/finalization_v1/summary.json",
    )
    parser.add_argument("--inputs", default="data/iu/enrichment_v1/inputs")
    parser.add_argument("--results", default="data/iu/enrichment_v1/results")

    args = parser.parse_args()
    asyncio.run(_prepare(args) if args.command == "prepare" else _import(args))


if __name__ == "__main__":
    main()
