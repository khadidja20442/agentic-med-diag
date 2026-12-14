"""Reproduce the real-data experiment from the shared IU_Xray_project artifacts.
No reference reports from validation/test are used for R-GCN or retrieval.
No model generation or clinical validation is simulated.
"""
import argparse, csv, json, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from .core import LABELS, load_ids
from .prepare import split, unify

def export_radgraph(archive, train_ids, out):
    allowed=load_ids(train_ids); rows=[]; studies=set(); counts=Counter()
    with zipfile.ZipFile(archive) as z:
        for n in sorted(z.namelist()):
            if not n.startswith('studies/') or not n.endswith('.json'): continue
            d=json.loads(z.read(n)); sid=str(d['study_id'])
            if sid not in allowed: continue
            if sid in studies or Path(n).stem!=sid: raise ValueError('Duplicate/inconsistent RadGraph study ID')
            studies.add(sid); ents=d['annotation']['entities']
            def key(a):
                assertion=a['label'].split('::')[-1]
                return a['tokens']+('' if assertion=='definitely present' else ' ['+assertion+']')
            for h in ents.values():
                for rel,t in h['relations']:
                    a=ents[t]
                    rows.append(dict(study_id=sid,head=key(h),tail=key(a),relation=rel,head_raw=h['tokens'],tail_raw=a['tokens'],head_kind=h['label'].split('::')[0],tail_kind=a['label'].split('::')[0],head_assertion=h['label'].split('::')[-1],tail_assertion=a['label'].split('::')[-1])); counts[rel]+=1
    if not rows: raise ValueError('No matching training-study edges')
    Path(out).write_text(json.dumps(rows))
    return {'train_ids':len(allowed),'matched_reports':len(studies),'missing_reports':len(allowed-studies),'relations':len(rows),'relation_counts':dict(counts)}

def vision_eval(source, output, splits):
    from sklearn.metrics import f1_score,precision_score,recall_score,roc_auc_score
    source,output=Path(source),Path(output)
    with (source/'combined_index.csv').open(encoding='utf-8-sig',newline='') as f:index=list(csv.DictReader(f))
    with (source/'IU_OR_fusion_val_test.csv').open(encoding='utf-8-sig',newline='') as f: fusion=list(csv.DictReader(f))
    with np.load(source/'combined_labels_masks.npz',allow_pickle=False) as z:
        Y,M,L=z['Y'],z['M'].astype(bool),list(z['labels'].astype(str)); globals_=z['global_ids'].astype(str)
    if L!=list(LABELS) or not np.array_equal(globals_,[r['global_id'] for r in index]):raise ValueError('Label/index mismatch')
    with np.load(source/'data_splits.npz',allow_pickle=False) as z: s={k:set(z[k].tolist()) for k in ('train_idx','val_idx','test_idx')}
    with np.load(source/'FINAL_test_iu_predictions.npz',allow_pickle=False) as z: t={k:z[k] for k in z.files}
    with np.load(source/'stage1_validation_predictions.npz',allow_pickle=False) as z: v={k:z[k] for k in z.files}
    if list(t['labels'].astype(str))!=L or list(v['labels'].astype(str))!=L:raise ValueError('Prediction labels mismatch')
    if not np.array_equal(t['thresholds'],v['thresholds']):raise ValueError('Stage1 thresholds do not match test')
    if not np.array_equal(t['y'],Y[t['test_idx']]) or not np.array_equal(t['m'].astype(bool),M[t['test_idx']]):raise ValueError('Test reference mismatch')
    if not np.array_equal(v['y'],Y[v['val_idx']]) or not np.array_equal(v['m'].astype(bool),M[v['val_idx']]):raise ValueError('Validation reference mismatch')
    if set(t['test_idx'])!={i for i in s['test_idx'] if index[i]['dataset'].casefold()=='iu'}:raise ValueError('IU test index mismatch')
    if set(v['val_idx'])!={i for i in s['val_idx'] if index[i]['dataset'].casefold()=='iu'}:raise ValueError('IU validation index mismatch')
    lookup={'val':{int(i):j for j,i in enumerate(v['val_idx'])},'test':{int(i):j for j,i in enumerate(t['test_idx'])}}; preds={'val':(v['probs']>=v['thresholds']).astype(int),'test':(t['probs']>=t['thresholds']).astype(int)}
    seen=set()
    for r in fusion:
        sid=r['study_id']; i=int(r['global_row']); k=r['split']; row=index[i]
        if sid in seen or k not in ('val','test') or i not in s[k+'_idx'] or row['dataset'].casefold()!='iu' or row['global_id']!='IU:'+sid:raise ValueError('Fusion study/index/split mismatch')
        seen.add(sid)
        den=np.array([int(r['densenet_'+l]) for l in L]); med=np.array([int(r['medgemma_'+l]) for l in L]); o=np.array([int(r['or_'+l]) for l in L]);
        if not np.isin(np.concatenate([den,med,o]),[0,1]).all() or not np.array_equal(den,preds[k][lookup[k][i]]) or not np.array_equal(o,den|med):raise ValueError('Stored fusion prediction mismatch')
    def scores(y,m,p,probs=None):
        out={}; auc=[]
        for j,l in enumerate(L):
            valid=m[:,j]; yy=y[valid,j]; pp=p[valid,j]
            a=float(roc_auc_score(yy,probs[valid,j])) if probs is not None and len(set(yy))==2 else None
            if a is not None: auc.append(a)
            out[l]={'f1':float(f1_score(yy,pp,zero_division=0)),'precision':float(precision_score(yy,pp,zero_division=0)),'recall':float(recall_score(yy,pp,zero_division=0)),'support':int(yy.sum()),'supervised':int(valid.sum()),'auroc':a}
        return {'macro_f1':float(np.mean([x['f1'] for x in out.values()])),'macro_precision':float(np.mean([x['precision'] for x in out.values()])),'macro_recall':float(np.mean([x['recall'] for x in out.values()])),'mean_auroc':float(np.mean(auc)) if auc else None,'per_label':out}
    res={'densenet_full_test':{'studies':len(t['test_idx']),**scores(t['y'],t['m'].astype(bool),preds['test'],t['probs'])},'checks':{'index_and_labels_match':True,'split_matches':True,'densenet_binary_predictions_match':True,'or_rule_matches':True,'stage1_thresholds_match':True}}
    with zipfile.ZipFile(output/'or_replay.zip','w',zipfile.ZIP_DEFLATED) as z:
        for r in fusion:
            sid=r['study_id']; vec={l:int(r['or_'+l]) for l in L}; yes=[l for l in L if vec[l]]; no=[l for l in L if not vec[l]]
            text='Saved OR-positive candidates: '+(', '.join(yes) or 'none')+'.\nNot selected by OR: '+(', '.join(no) or 'none')+'.\nUnselected does not establish absence. These are saved classifier outputs, not a generated medical report or diagnosis.'
            z.writestr(sid+'.json',json.dumps({'study_id':sid,'split':r['split'],'or_vector':vec,'description':text,'source':'saved_or_vector'}))
    for k in ('val','test'):
        x=[r for r in fusion if r['split']==k]; idx=np.array([int(r['global_row']) for r in x]); yy=Y[idx]; mm=M[idx]; p={n:np.array([[int(r[n+'_'+l]) for l in L] for r in x]) for n in ('densenet','medgemma','or')}; p['and']=p['densenet']&p['medgemma']; res[k]={'studies':len(x),'systems':{n:scores(yy,mm,pp) for n,pp in p.items()}}
        rng=np.random.default_rng(42); deltas=[]
        def macro(i,q):
            a,b,c=yy[i],mm[i],q[i]; tp=((a==1)&(c==1)&b).sum(0); den=((a==1)&b).sum(0)+((c==1)&b).sum(0); return np.divide(2*tp,den,out=np.zeros(len(L)),where=den>0).mean()
        for _ in range(2000):
            i=rng.integers(0,len(x),len(x)); deltas.append(float(macro(i,p['or'])-macro(i,p['densenet'])))
        res[k]['or_minus_dense_bootstrap_ci95']=np.percentile(deltas,[2.5,97.5]).tolist()
    (output/'vision_evaluation.json').write_text(json.dumps(res,indent=2)); return res

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--skip-train',action='store_true');a=p.parse_args(); src,out=Path(a.source),Path(a.output);out.mkdir(parents=True,exist_ok=True)
    split(src/'combined_index.csv',src/'data_splits.npz',out/'splits')
    train_ids=out/'splits/train_ids.txt'; edges=out/'train_edges.json'; info=export_radgraph(src/'radgraph_v1.zip',train_ids,edges); print(info)
    vision_eval(src,out,out/'splits'); unify(edges,out/'or_replay.zip',out/'multimodal_graph.json',train_ids)
    if not a.skip_train:
        from .graph_learning import train
        result=train(json.loads(edges.read_text()),out/'gnn',a.epochs); print({k:v for k,v in result.items() if k!='history'})
    (out/'data_preparation.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()
