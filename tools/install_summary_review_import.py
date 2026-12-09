"""Add the versioned review contract to the existing local importer."""

from pathlib import Path


module = Path("extensions/text_loader/enrich_radgraph.py")
query = Path("am_diag/common/cypher/iu_radgraph_enrich.cypher")
text = module.read_text(encoding="utf-8")
cypher = query.read_text(encoding="utf-8")
changes = [
    (
        "from extensions.text_loader.summarize_radgraph_local "
        "import CONFIG as LOCAL_CONFIG",
        "from extensions.text_loader.summarize_radgraph_local "
        "import CONFIG as LOCAL_CONFIG\n"
        "from extensions.text_loader.review_community_summaries import (\n"
        "    CONFIG as REVIEW_CONFIG, validate_review,\n)",
    ),
    (
        'manifest["config"] not in (CONFIG, LOCAL_CONFIG)',
        'manifest["config"] not in (CONFIG, LOCAL_CONFIG, REVIEW_CONFIG)',
    ),
    (
        "        validate_report(report, context)\n",
        "        validate_report(report, context)\n"
        '        if manifest["config"] == REVIEW_CONFIG:\n'
        "            validate_review(saved, context)\n"
        '            correction = manifest["correction"]\n'
        '            if (correction["input_bundle_id"] != source["bundle_id"]\n'
        '                or correction["fingerprint"] != digest('
        '{k: v for k, v in correction.items() if k != "fingerprint"})\n'
        '                or set(correction["parent_report_sha256"]) '
        '!= set(source["files"])):\n'
        '                raise ValueError("Invalid correction lineage.")\n'
    ),
    (
        "    async with _client(args.graph) as client:\n"
        "        _, params, current =",
        '    if manifest["config"] == REVIEW_CONFIG:\n'
        "        for row, (path, _) in zip(records, inputs, strict=True):\n"
        '            saved = read_json(output / "reports" / path.name)\n'
        '            row["props"].update(\n'
        '                report_type="llm_evidence_notes_v2",\n'
        '                audit_json=json.dumps(saved["audit"]),\n'
        '                validation_status="machine_checked",\n'
        "                correction_of=str(uuid5(NAMESPACE_URL, "
        "f\"{correction['parent_fingerprint']}:{path.stem}\")),\n"
        "                original_report_sha256="
        'correction["parent_report_sha256"][path.stem],\n'
        "            )\n"
        "    async with _client(args.graph) as client:\n"
        "        _, params, current =",
    ),
    (
        "        async with client.transaction() as tx:\n"
        '            await tx.run(queries["unlink_reports"], **params)',
        "        async with client.transaction() as tx:\n"
        '            if manifest["config"] == REVIEW_CONFIG and await tx.run(\n'
        '                queries["review_parents"], **params, records=records\n'
        '            ) != [{"matched": len(records)}]:\n'
        "                raise ValueError("
        '"The active reports differ from the correction source.")\n'
        '            await tx.run(queries["unlink_reports"], **params)',
    ),
]
if "CONFIG as REVIEW_CONFIG" not in text:
    for before, after in changes:
        if text.count(before) != 1:
            raise SystemExit(
                "Importer layout differs. No files changed. Missing: " + before
            )
        text = text.replace(before, after, 1)

source_review_fields = """validation_status=(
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
                ),"""
if "source_review_scope=" not in text:
    before = 'validation_status="machine_checked",'
    if text.count(before) != 1:
        raise SystemExit("Unexpected review metadata. No files changed.")
    text = text.replace(before, source_review_fields, 1)

if "// query: review_parents" not in cypher:
    fragment = Path("am_diag/common/cypher/iu_radgraph_review_parents.cypher")
    cypher = cypher.rstrip() + "\n\n" + fragment.read_text(encoding="utf-8")

compile(text, str(module), "exec")
if text == module.read_text(encoding="utf-8") and cypher == query.read_text(
    encoding="utf-8"
):
    print("Review importer is already current.")
else:
    for path in (module, query):
        backup = path.with_suffix(path.suffix + ".before-review.bak")
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        recent = path.with_suffix(path.suffix + ".before-source-review.bak")
        if not recent.exists():
            recent.write_bytes(path.read_bytes())
    module.write_text(text, encoding="utf-8")
    query.write_text(cypher, encoding="utf-8")
    print("REVIEW IMPORTER INSTALLED.")
