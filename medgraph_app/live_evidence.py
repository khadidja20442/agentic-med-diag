"""Build an alternative train-only relation-backed evidence index, not reviewed community summaries."""
import argparse, csv, hashlib, json, re, zipfile
from pathlib import Path
from .core import LABELS, extract, fuse, load_ids, validate_vector


def build_index(archive, train_ids, output):
    allowed = load_ids(train_ids)
    rows, seen = [], set()
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not re.fullmatch(r'studies/\d+\.json', name): continue
            sid = Path(name).stem
            if sid not in allowed: continue
            d = json.loads(z.read(name))
            if str(d['study_id']) != sid or sid in seen: raise ValueError('Invalid study identity')
            seen.add(sid)
            ents = d['annotation']['entities']
            text = d['model_input']
            # Use exact source sentences; require a graph relation and matching affirmative observation.
            for h_id, h in ents.items():
                for rel, t_id in h['relations']:
                    t = ents[t_id]
                    for quote in re.split(r'(?<=[.!?])\s+|\n+', text):
                        if not quote.strip(): continue
                        found = extract(quote)
                        for a in (h, t):
                            if a['label'] != 'Observation::definitely present': continue
                            term = a['tokens']; labels = extract(term)
                            supported=[k for k in LABELS if found[k] and labels[k]]
                            if not supported: continue
                            if not re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',quote,re.I): continue
                            # Both endpoints must occur in the quoted sentence; never infer a relation from another sentence.
                            if not all(re.search(r'(?<!\w)'+re.escape(e['tokens'])+r'(?!\w)',quote,re.I) for e in (h,t)): continue
                            rows.append(dict(study_id=sid, fact_id=f'{sid}:{h_id}:{rel}:{t_id}',community_id=None,head=h['tokens'],tail=t['tokens'],relation=rel,quote=quote.strip(),source='train_radgraph_relation',review_status='unreviewed',supported_labels=supported))
                            break
    unique = {(r['fact_id'],r['quote']):r for r in rows}
    rows = list(unique.values())
    if not rows: raise ValueError('No relation-backed evidence')
    payload={'schema':'train_radgraph_evidence_v1','source_sha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),'train_ids_sha256':hashlib.sha256(Path(train_ids).read_bytes()).hexdigest(),'matched_reports':len(seen),'evidence':rows}
    Path(output).write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    return {'matched_reports':len(seen),'evidence':len(rows),'evidence_studies':len({r['study_id'] for r in rows})}


def load_index(path, train_ids):
    allowed=load_ids(train_ids); d=json.loads(Path(path).read_text(encoding='utf-8'))
    if d.get('schema')!='train_radgraph_evidence_v1' or d.get('train_ids_sha256')!=hashlib.sha256(Path(train_ids).read_bytes()).hexdigest(): raise ValueError('Evidence index does not match training allowlist')
    rows=d['evidence']
    if not rows or any(str(r['study_id']) not in allowed or r.get('source')!='train_radgraph_relation' for r in rows): raise ValueError('Invalid evidence provenance')
    return rows


def build_components(csv_path, replay_path, output):
    with zipfile.ZipFile(replay_path) as z:
        saved={str(d['study_id']):d for n in z.namelist() if n.endswith('.json') for d in [json.loads(z.read(n))]}
    data={}
    with open(csv_path,encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            sid=row['study_id']; dense={k:int(row['densenet_'+k]) for k in LABELS}; med={k:int(row['medgemma_'+k]) for k in LABELS}; vector={k:int(row['or_'+k]) for k in LABELS}
            if sid in data or sid not in saved or saved[sid]['split']!=row['split'] or fuse(dense,med)!=validate_vector(vector) or vector!=saved[sid]['or_vector']: raise ValueError('Replay component mismatch')
            data[sid]={'dense':dense,'med':med,'or_vector':vector,'split':row['split']}
    if set(data)!=set(saved): raise ValueError('Incomplete saved components')
    Path(output).write_text(json.dumps(data),encoding='utf-8');return len(data)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--radgraph',required=True);p.add_argument('--train-ids',required=True);p.add_argument('--fusion',required=True);p.add_argument('--replay',required=True);p.add_argument('--output',required=True);a=p.parse_args(); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    print(build_index(a.radgraph,a.train_ids,out/'train_evidence.json')); print('Saved component predictions:',build_components(a.fusion,a.replay,out/'replay_components.json'))
