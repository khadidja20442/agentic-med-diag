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


def test_relation_evidence_and_components(tmp_path, monkeypatch):
    import hashlib, io
    from PIL import Image
    from medgraph_app.live_evidence import load_index
    ids=tmp_path/'train.txt'; ids.write_text('1\n')
    payload={'schema':'train_radgraph_evidence_v1','train_ids_sha256':hashlib.sha256(ids.read_bytes()).hexdigest(),'evidence':[{'study_id':'1','fact_id':'1:a','quote':'There is opacity.','head':'opacity','tail':'lung','relation':'located_at','supported_labels':['opacity'],'source':'train_radgraph_relation'}]}
    evidence=tmp_path/'evidence.json'; evidence.write_text(json.dumps(payload))
    assert len(load_index(evidence,ids))==1
    bad={**payload,'evidence':[{**payload['evidence'][0],'study_id':'2'}]}; evidence.write_text(json.dumps(bad))
    with pytest.raises(ValueError): load_index(evidence,ids)
    evidence.write_text(json.dumps(payload))
    replay=tmp_path/'replay.zip'; component=tmp_path/'components.json'
    with zipfile.ZipFile(replay,'w') as z:z.writestr('2.json',json.dumps({'study_id':'2','or_vector':vec('opacity'),'description':'Saved candidates: opacity','source':'saved_or_vector'}))
    component.write_text(json.dumps({'2':{'dense':vec('opacity'),'med':vec(),'or_vector':vec('opacity')}}))
    im=Image.new('RGB',(16,16)); im.save(tmp_path/'2.png')
    for k,v in {'MEDGRAPH_MODE':'replay','MEDGRAPH_TRAIN_EVIDENCE':evidence,'MEDGRAPH_TRAIN_IDS':ids,'MEDGRAPH_REPLAY':replay,'MEDGRAPH_REPLAY_COMPONENTS':component,'MEDGRAPH_ARCHIVE_IMAGES':tmp_path}.items():monkeypatch.setenv(k,str(v))
    for fn in [server.knowledge,server.replay,server.ranker,server.components]:fn.cache_clear()
    try:
        c=TestClient(server.app);d=c.get('/api/studies/2').json()
        assert d['predictions']['dense']==vec('opacity') and d['predictions']['med']==vec()
        assert d['archive_image_available'] and c.get('/api/studies/2/image').status_code==200
        assert c.get('/api/studies/3/image').status_code==404
        assert d['evidence_source']=='train_radgraph_relation' and d['evidence'][0]['study_id']=='1'
        # Test live request wiring with a test double. It is NOT a GPU inference result.
        class TestVision:
            def predict(self,image): return {'dense':vec('opacity'),'med':vec(),'or_vector':vec('opacity'),'image_only_report':'Opacity.'}
            def generate(self,image,prompt):
                assert '[E1]' in prompt
                return 'FINDINGS: Opacity.\nIMPRESSION: Opacity.'
        monkeypatch.setenv('MEDGRAPH_MODE','live');monkeypatch.setattr(server,'vision',lambda:TestVision());b=io.BytesIO();im.save(b,format='PNG')
        r=c.post('/api/analyze',files={'file':('test.png',b.getvalue(),'image/png')});assert r.status_code==200,r.text
        assert r.json()['mode']=='live' and r.json()['study_id'].startswith('upload-') and r.json()['predictions']['dense']==vec('opacity')
    finally:
        for fn in [server.knowledge,server.replay,server.ranker,server.components]:fn.cache_clear()
