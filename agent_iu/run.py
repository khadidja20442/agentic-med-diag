"""Construit e2_text / e2_vlm puis interroge l'agent du depot. A lancer depuis la racine du depot."""
import argparse, asyncio, json, sys, types
from pathlib import Path

ROOT, HERE = Path.cwd(), Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
WORK = HERE / "work"
VLM_SOURCE = "iu_xray_vlm_description"


def common_ids(reports: Path) -> list[str]:
    ids = sorted((p.stem for p in (HERE / "data/vlm").glob("*.json")
                  if (reports / f"{p.stem}.txt").is_file()), key=int)
    if not ids:
        raise SystemExit(f"Aucun compte rendu trouve dans {reports}")
    return ids


def prepare(reports: Path, ids: list[str]) -> None:
    """Memes examens dans les deux dossiers, au format attendu par le chargeur."""
    for kind in ("text", "vlm"):
        (WORK / kind).mkdir(parents=True, exist_ok=True)
    for s in ids:
        (WORK / "text" / f"{s}.txt").write_text(
            (reports / f"{s}.txt").read_text(encoding="utf-8"), encoding="utf-8")
        d = json.loads((HERE / f"data/vlm/{s}.json").read_text(encoding="utf-8"))["description"]
        findings, _, impression = d.partition("FINDINGS:")[2].partition("IMPRESSION:")
        (WORK / "vlm" / f"{s}.txt").write_text(
            f"INDICATION:\n\n\nFINDINGS:\n{findings.strip()}\n\nIMPRESSION:\n{impression.strip()}",
            encoding="utf-8")


def builder(kind: str) -> types.ModuleType:
    """Copie en memoire de build_text_graph.py : CPU possible, source VLM distincte."""
    code = (ROOT / "extensions/text_loader/build_text_graph.py").read_text(encoding="utf-8")

    def swap(old: str, new: str) -> None:
        nonlocal code
        if old not in code:
            raise SystemExit(f"Le depot a change, texte introuvable : {old}")
        code = code.replace(old, new)

    swap("if not torch.cuda.is_available():", "if False:")
    swap("torch.cuda.get_device_name(0),", '"cuda" if torch.cuda.is_available() else "cpu",')
    swap('.to("cuda")', '.to("cuda" if torch.cuda.is_available() else "cpu")')
    swap('device="cuda",', 'device="cuda" if torch.cuda.is_available() else "cpu",')
    if kind == "vlm":
        swap('"iu_xray_reference_report"', f'"{VLM_SOURCE}"')
    module = types.ModuleType(f"build_{kind}")
    exec(compile(code, module.__name__, "exec"), module.__dict__)

    if kind == "vlm":
        base = module.IUXrayCorpusLoader

        class VLMLoader(base):
            corpus_name = VLM_SOURCE

            def _row_to_document(self, row):
                doc = super()._row_to_document(row)
                doc.title = f"IU X-ray model description {doc.external_id}"
                doc.properties["source_type"] = "model_description"
                return doc

        module.IUXrayCorpusLoader = VLMLoader
    return module


def build(reports: Path) -> None:
    ids = common_ids(reports)
    prepare(reports, ids)
    print(len(ids), "examens communs")
    for kind in ("text", "vlm"):
        asyncio.run(builder(kind).export_reports(argparse.Namespace(
            reports_dir=str(WORK / kind), output=str(WORK / f"bundle_{kind}"),
            expected_count=len(ids))))


def load() -> None:
    for kind in ("text", "vlm"):
        asyncio.run(builder(kind).import_reports(argparse.Namespace(
            bundle=str(WORK / f"bundle_{kind}"), graph=f"e2_{kind}")))


async def ask(limit: int, questions: Path) -> None:
    from am_diag.api import Workspace

    qs = json.loads(questions.read_text(encoding="utf-8"))
    qs = qs[:limit] if limit else qs

    def english(q):
        t = q["type"]
        if t == "presence":
            return f"Does study {q['study']} show {q['label']}? Answer yes or no and cite the source."
        if t == "enumeration":
            return f"Which study identifiers show {q['label']}?"
        if t == "count":
            return f"How many studies show {q['label']}?"
        if t == "cooccurrence":
            return f"Which study identifiers show both {q['labels'][0]} and {q['labels'][1]}?"
        return f"Which is more frequent: {q['labels'][0]} or {q['labels'][1]}?"

    async with Workspace.open() as workspace:
        for kind in ("text", "vlm"):
            out = HERE / f"answers_{kind}.jsonl"
            done = set()
            if out.exists():
                done = {json.loads(l)["id"] for l in out.read_text().splitlines()}
            project = workspace.project(f"e2_{kind}")
            for q in qs:
                if q["id"] in done:
                    continue
                try:
                    answer = await project.answer(english(q))
                except Exception as exc:
                    print(kind, q["id"], "ECHEC :", exc)
                    continue
                row = {"id": q["id"], "type": q["type"], "question": english(q),
                       "gold": q["gold"], **answer.model_dump()}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(kind, q["id"], answer.answer[:150])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["build", "load", "ask"])
    p.add_argument("--reports", type=Path, default=HERE / "data/reports")
    p.add_argument("--questions", type=Path, default=HERE / "data/e2_questions.json")
    p.add_argument("--limit", type=int, default=3, help="0 = toutes les questions")
    a = p.parse_args()
    if a.step == "build":
        build(a.reports)
    elif a.step == "load":
        load()
    else:
        asyncio.run(ask(a.limit, a.questions))
