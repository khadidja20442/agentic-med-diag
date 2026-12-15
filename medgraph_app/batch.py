"""Regenerate reports from real held-out images, optionally with learned ranking.
Run validation first, freeze all settings, then run test once. Never use test reports as context.
"""
import argparse,csv,json,os,zipfile
from pathlib import Path
from PIL import Image
from .core import load_ids, evidence_from_archive, retrieve, report_prompt, citation_check, fingerprint
from .vision import Vision

def main():
    p=argparse.ArgumentParser()
    for k in ('fusion','images','train-ids','eval-ids','communities','checkpoint','thresholds','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--gnn'); p.add_argument('--split',choices=['val','test'],default='val'); p.add_argument('--limit',type=int,default=0); a=p.parse_args()
    train,ev=load_ids(a.train_ids),load_ids(a.eval_ids)
    if train&ev: raise ValueError('Evaluation studies intersect training studies')
    evidence=evidence_from_archive(a.communities,train); ranker=None
    if a.gnn:
        from .graph_learning import Ranker
        ranker=Ranker(a.gnn)
    model=Vision(a.checkpoint,a.thresholds); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with open(a.fusion,encoding='utf-8-sig') as f: rows=[r for r in csv.DictReader(f) if r['split']==a.split and r['study_id'] in ev]
    if not rows: raise ValueError('No matching evaluation studies')
    # Require exact study identifiers from frontal image folder, never use arbitrary filename matches.
    files={p.stem:p for p in Path(a.images).glob('*.png')}; missing=[r['study_id'] for r in rows if r['study_id'] not in files]
    if missing: raise ValueError(f'Missing frontal images: {len(missing)}')
    rows=rows[:a.limit or None]; config={'split':a.split,'ids':[r['study_id'] for r in rows],'train_ids':sorted(train),'gnn':str(a.gnn),'evidence_fingerprint':fingerprint(evidence)}
    manifest=out/'run.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config: raise ValueError('Output belongs to another run')
    manifest.write_text(json.dumps(config,indent=2))
    for n,row in enumerate(rows,1):
        sid=row['study_id']; dest=out/f'{sid}.json'
        if dest.exists():continue
        with Image.open(files[sid]) as image: im=image.convert('RGB')
        pred=model.predict(im); v=pred['or_vector']; baseline=model.generate(im,report_prompt(v,[])); hits=retrieve(baseline,evidence,[k for k,x in v.items() if x],exclude=sid,ranker=ranker) if any(v.values()) else []; report=model.generate(im,report_prompt(v,hits))
        data={'study_id':sid,'or_vector':v,'generated_report':baseline,'graphrag_report':report,'similar_evidence':hits,'verification':citation_check(report,hits),'source':'live regeneration with training-only evidence'}
        tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(dest); print(n,'/',len(rows),flush=True)
    with zipfile.ZipFile(out/'reports.zip','w',zipfile.ZIP_DEFLATED) as z:
        for r in rows:z.write(out/f"{r['study_id']}.json",f"{r['study_id']}.json")
        z.write(manifest,'run.json')
if __name__=='__main__': main()
