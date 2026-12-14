import json, zipfile, random
import pytest
from fastapi.testclient import TestClient
from medgraph_app.core import LABELS,extract,fuse,retrieve,evidence_from_archive
from medgraph_app import server

def vec(*yes): return {l:int(l in yes) for l in LABELS}

def test_fusion_negation():
    assert fuse(vec('opacity'),vec('effusion'))==vec('opacity','effusion')
    assert extract('No effusion. Possible opacity. Cardiomegaly.')==vec('cardiomegaly')

def archive(tmp_path):
    path=tmp_path/'community.zip'; rec={'community_id':'c1','audit':{'units':[{'study_id':'1','fact_id':'a','fact':{'head':{'term':'opacity'}},'excerpts':['There is opacity.']},{'study_id':'2','fact_id':'b','fact':{'head':{'term':'opacity'}},'excerpts':['There is opacity.']},{'study_id':'3','fact_id':'c','fact':{'head':{'term':'opacity'}},'excerpts':['No opacity.']}]}}
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('manifest.json',json.dumps({'communities':1})); z.writestr('reports/c1.json',json.dumps(rec))
    return path

def test_train_filter(tmp_path):
    e=evidence_from_archive(archive(tmp_path),{'1','3'}); assert {r['study_id'] for r in e}=={'1','3'}
    assert [r['study_id'] for r in retrieve('opacity',e)]==['1']; assert retrieve('opacity',e,exclude='1')==[]

def test_partial_rejected(tmp_path):
    p=tmp_path/'partial.zip'
    with zipfile.ZipFile(p,'w') as z:z.writestr('manifest.json',json.dumps({'communities':2}))
    with pytest.raises(ValueError): evidence_from_archive(p,{'1'})

def test_api_replay(tmp_path,monkeypatch):
    p=archive(tmp_path); ids=tmp_path/'train.txt';ids.write_text('1\n3\n'); replay=tmp_path/'vision.zip'
    with zipfile.ZipFile(replay,'w') as z:z.writestr('rapports_json/2.json',json.dumps({'study_id':'2','or_vector':vec('opacity'),'generated_report':'Opacity.'}))
    for k,v in {'MEDGRAPH_COMMUNITIES':p,'MEDGRAPH_TRAIN_IDS':ids,'MEDGRAPH_REPLAY':replay,'MEDGRAPH_MODE':'replay'}.items():monkeypatch.setenv(k,str(v))
    for fn in [server.knowledge,server.replay,server.ranker]:fn.cache_clear()
    c=TestClient(server.app); assert c.get('/api/health').status_code==200; assert c.get('/').status_code==200; assert c.get('/api/studies').json()['study_ids']==['2']; d=c.get('/api/studies/2').json(); assert d['mode']=='replay' and d['evidence'][0]['study_id']=='1'; assert c.post('/api/query',json={'question':'opacity'}).json()['evidence']; assert c.post('/api/analyze',files={'file':('x.png',b'bad','image/png')}).status_code==409
    for fn in [server.knowledge,server.replay,server.ranker]:fn.cache_clear()

def test_rgcn(tmp_path):
    from medgraph_app.graph_learning import train,Ranker
    rng=random.Random(7); rows=[]
    for i in range(100):
        h,t=rng.sample(range(25),2); rows.append({'head':f'node {h}','tail':f'node {t}','relation':f'r{i%3}'})
    m=train(rows,tmp_path,epochs=3); assert m['test_edges']>0 and 0<=m['test']['auc']<=1; assert (tmp_path/'rgcn.pt').is_file(); assert Ranker(tmp_path/'rgcn.pt').similarity('node 0','node 1') is not None
