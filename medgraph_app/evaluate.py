"""Evaluate saved real reports against masked gold labels. Never invent metrics."""
import argparse,csv,json,zipfile
from pathlib import Path
import numpy as np
from .core import LABELS,extract,load_ids,validate_vector

def evaluate(labels, fusion, reports, test_ids, train_ids, out):
    test,train=load_ids(test_ids),load_ids(train_ids)
    if test & train: raise ValueError('Training and test studies overlap')
    with np.load(labels,allow_pickle=False) as z:
        all_labels=list(z['labels'].astype(str)); cols=[all_labels.index(k) for k in LABELS]; Y=z['Y'][:,cols]; M=z['M'][:,cols].astype(bool)
    with open(fusion,encoding='utf-8-sig',newline='') as f: rows={str(r['study_id']):r for r in csv.DictReader(f) if r['split']=='test'}
    data={}
    with zipfile.ZipFile(reports) as z:
        for n in z.namelist():
            if not n.endswith('.json') or not Path(n).stem.isdigit(): continue
            d=json.loads(z.read(n)); sid=str(d['study_id']);
            if 'graphrag_report' in d and sid in rows and sid in test:
                if sid in data: raise ValueError('Duplicate evaluation study')
                data[sid]=d
    if not data: raise ValueError('No matching evaluated reports')
    ids=sorted(data); idx=[int(rows[s]['global_row']) for s in ids]; y,m=Y[idx],M[idx];
    predictions={'OR':np.array([[validate_vector(data[s]['or_vector'])[l] for l in LABELS] for s in ids]),'image_OR':np.array([[extract(data[s]['generated_report'])[l] for l in LABELS] for s in ids]),'GraphRAG':np.array([[extract(data[s]['graphrag_report'])[l] for l in LABELS] for s in ids])}
    def f1(p,i):
        a,b,c=y[i],p[i],m[i]; tp=((a==1)&(b==1)&c).sum(0); den=((a==1)&c).sum(0)+((b==1)&c).sum(0); return np.divide(2*tp,den,out=np.zeros(len(LABELS)),where=den>0)
    all_i=np.arange(len(ids)); scores={k:{'macro_f1':float(f1(p,all_i).mean()),'per_label':dict(zip(LABELS,f1(p,all_i).tolist()))} for k,p in predictions.items()}; rng=np.random.default_rng(42); delta=[]
    for _ in range(2000):
        i=rng.integers(0,len(ids),len(ids)); delta.append(float((f1(predictions['GraphRAG'],i)-f1(predictions['image_OR'],i)).mean()))
    result={'studies':len(ids),'test_ids_expected':len(test),'missing_test_ids':sorted(test-set(ids)),'metrics':scores,'paired_bootstrap_delta_ci95':np.percentile(delta,[2.5,97.5]).tolist(),'limitation':'Rule-based positive-label extraction, not clinical correctness. Existing generated reports may have been produced using leaky retrieval; rerun live pipeline with train-only evidence before claiming leak-free evaluation.'}; Path(out).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ['labels','fusion','reports','test-ids','train-ids','out']:p.add_argument('--'+k,required=True)
    a=p.parse_args(); evaluate(a.labels,a.fusion,a.reports,a.test_ids,a.train_ids,a.out)
