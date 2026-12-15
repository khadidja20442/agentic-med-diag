"""Relation-aware GNN link prediction with held-out edges and unseen-negative sampling.
Train only on source studies from the vision training split. Test here = held-out
concept edges within the training-study graph, not the clinical test set.
"""
import argparse, json, random
from pathlib import Path
from collections import defaultdict
import torch
from torch import nn
from .core import fingerprint

def concept(s): return ' '.join(str(s).lower().split())

class RGCN(nn.Module):
    def __init__(self,n,r,d=48):
        super().__init__(); self.emb=nn.Embedding(n,d); self.weights=nn.Parameter(torch.empty(2*r,d,d)); self.self_layer=nn.Linear(d,d); self.decoder=nn.Embedding(r,d); nn.init.xavier_uniform_(self.weights); nn.init.xavier_uniform_(self.emb.weight); nn.init.xavier_uniform_(self.decoder.weight)
    def encode(self,edges):
        x=self.emb.weight; out=torch.zeros_like(x); degree=x.new_zeros(len(x)); r=len(self.decoder.weight)
        for rel in range(r):
            e=edges[edges[:,1]==rel]
            for a,b,w in [(e[:,0],e[:,2],self.weights[rel]),(e[:,2],e[:,0],self.weights[rel+r])]:
                if len(a):
                    out.index_add_(0,b,x[a]@w); degree.index_add_(0,b,torch.ones_like(b,dtype=x.dtype))
        return torch.nn.functional.normalize(torch.relu(self.self_layer(x)+out/degree.clamp_min(1)[:,None]),dim=1)
    def score(self,z,e): return (z[e[:,0]]*self.decoder(e[:,1])*z[e[:,2]]).sum(1)*10

def train(rows,out,epochs=60,seed=42):
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(min(4,torch.get_num_threads()))
    triples=sorted({(concept(r['head']),str(r['relation']),concept(r['tail'])) for r in rows if concept(r['head']) and concept(r['tail']) and concept(r['head'])!=concept(r['tail'])})
    nodes=sorted({v for h,_,t in triples for v in (h,t)}); rels=sorted({r for _,r,_ in triples}); ni={v:i for i,v in enumerate(nodes)}; ri={v:i for i,v in enumerate(rels)}
    all_edges={(ni[h],ri[r],ni[t]) for h,r,t in triples}; grouped=defaultdict(list)
    # Keep all relations between an unordered node pair in the same partition.
    for e in sorted(all_edges): grouped[tuple(sorted((e[0],e[2])))].append(e)
    groups=list(grouped.values()); random.shuffle(groups)
    if len(groups)<15: raise ValueError('Need at least 15 distinct concept pairs')
    # Reserve edges for training until every node and relation is represented.
    fit=[]; spare=[]; seen_n=set(); seen_r=set()
    for g in groups:
        gn={v for h,r,t in g for v in (h,t)}; gr={r for h,r,t in g}
        if not gn<=seen_n or not gr<=seen_r: fit.extend(g); seen_n|=gn; seen_r|=gr
        else: spare.append(g)
    hold=min(max(1,len(groups)//10),len(spare)//2)
    if hold<1: raise ValueError('Not enough holdout pairs after preserving node/relation coverage')
    val=[e for g in spare[:hold] for e in g]; test=[e for g in spare[hold:2*hold] for e in g]; fit += [e for g in spare[2*hold:] for e in g]
    device='cuda' if torch.cuda.is_available() else 'cpu'; model=RGCN(len(nodes),len(rels)).to(device); opt=torch.optim.Adam(model.parameters(),lr=.015,weight_decay=1e-4)
    def tensor(edges): return torch.tensor(edges,dtype=torch.long,device=device).reshape(-1,3)
    def negatives(edges,forbidden=()):
        used=set(forbidden); result=[]
        for h,r,t in edges:
            for _ in range(300):
                x=(h,r,random.randrange(len(nodes))) if random.random()<.5 else (random.randrange(len(nodes)),r,t)
                if x[0]!=x[2] and x not in all_edges and x not in used: result.append(x); used.add(x); break
            else: raise ValueError('Insufficient distinct negative edges')
        return result
    evn=negatives(val); etn=negatives(test,evn); heldneg=set(evn+etn); ft=tensor(fit)
    def metrics(pos,neg):
        with torch.no_grad():
            z=model.encode(ft); s=model.score(z,tensor(pos+neg)).cpu().numpy()
        y=[1]*len(pos)+[0]*len(neg); return {'auc':float(roc_auc_score(y,s)),'average_precision':float(average_precision_score(y,s))}
    best=-1; best_state=None; history=[]
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad()
        # Mask a random 20% of training edges from message passing each epoch.
        order=torch.randperm(len(ft),device=device); cut=max(1,len(ft)//5); target=ft[order[:cut]]; message=ft[order[cut:]]
        neg=tensor(negatives(target.cpu().tolist(),heldneg)); z=model.encode(message); logits=torch.cat([model.score(z,target),model.score(z,neg)]); y=torch.cat([torch.ones(len(target),device=device),torch.zeros(len(neg),device=device)])
        loss=nn.functional.binary_cross_entropy_with_logits(logits,y); loss.backward(); opt.step(); model.eval(); m=metrics(val,evn)
        history.append({'epoch':epoch,'loss':float(loss.detach()),'validation_auc':m['auc']})
        if m['auc']>best: best=m['auc']; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): z=model.encode(ft).cpu()
    # Frequency baseline using training graph only, relation-specific head/tail frequency.
    from collections import Counter
    hc=Counter((h,r) for h,r,t in fit); tc=Counter((r,t) for h,r,t in fit)
    bs=[hc[h,r]+tc[r,t] for h,r,t in test+etn]; by=[1]*len(test)+[0]*len(etn)
    report={'task':'transductive link prediction on training-study concept graph','nodes':len(nodes),'relations':rels,'train_edges':len(fit),'validation_edges':len(val),'test_edges':len(test),'validation':metrics(val,evn),'test':metrics(test,etn),'frequency_baseline_auc':float(roc_auc_score(by,bs)),'seed':seed,'source_fingerprint':fingerprint(rows),'history':history}
    out=Path(out); out.mkdir(parents=True,exist_ok=True); torch.save({'nodes':nodes,'relations':rels,'embeddings':z,'state_dict':best_state,'source_fingerprint':report['source_fingerprint']},out/'rgcn.pt'); (out/'metrics.json').write_text(json.dumps(report,indent=2)); return report

class Ranker:
    def __init__(self,path):
        d=torch.load(path,map_location='cpu',weights_only=True); self.nodes={v:i for i,v in enumerate(d['nodes'])}; self.z=d['embeddings']
    def similarity(self,label,*terms):
        i=self.nodes.get(concept(label)); js=[self.nodes[concept(t)] for t in terms if concept(t) in self.nodes]
        if i is None or not js: return None
        return max(float(self.z[i]@self.z[j]) for j in js)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--edges',required=True); p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=60); a=p.parse_args(); print(json.dumps(train(json.loads(Path(a.edges).read_text()),a.output,a.epochs),indent=2))
