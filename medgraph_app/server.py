"""Local same-origin research API. Default replay mode uses real saved artifacts only."""
import io, json, os, threading, uuid, zipfile, re, hashlib
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from .live_evidence import load_index
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from .core import LABELS, validate_vector, load_ids, evidence_from_archive, retrieve, report_prompt, citation_check, graph_view, extract

ROOT=Path(__file__).resolve().parents[1]; app=FastAPI(title='MedGraphRAG research API'); lock=threading.Lock()
Image.MAX_IMAGE_PIXELS=20_000_000

def setting(name):
    val=os.getenv(name)
    if not val: raise RuntimeError(f'Missing {name}; see INTEGRATION.md')
    p=Path(val); 
    if not p.is_file(): raise RuntimeError(f'{name} file not found')
    return p

def partial_research(): return os.getenv('MEDGRAPH_PARTIAL_RESEARCH')=='1' and os.getenv('MEDGRAPH_MODE','replay') in ('replay','unified')

@lru_cache(maxsize=1)
def knowledge():
    if os.getenv('MEDGRAPH_TRAIN_EVIDENCE'):
        return load_index(setting('MEDGRAPH_TRAIN_EVIDENCE'),setting('MEDGRAPH_TRAIN_IDS'))
    return evidence_from_archive(setting('MEDGRAPH_COMMUNITIES'),load_ids(setting('MEDGRAPH_TRAIN_IDS')),partial_research=partial_research())

@lru_cache(maxsize=1)
def components():
    if not os.getenv('MEDGRAPH_REPLAY_COMPONENTS'): return {}
    return json.loads(setting('MEDGRAPH_REPLAY_COMPONENTS').read_text(encoding='utf-8'))

def evidence_source():
    return 'train_radgraph_relation' if os.getenv('MEDGRAPH_TRAIN_EVIDENCE') else 'community_excerpts'

def archive_image(sid):
    folder=os.getenv('MEDGRAPH_ARCHIVE_IMAGES')
    if not folder or not re.fullmatch(r'\d+',sid): return None
    p=Path(folder)/(sid+'.png')
    return p if p.is_file() else None
@lru_cache(maxsize=1)
def ranker():
    if not os.getenv('MEDGRAPH_GNN'): return None
    from .graph_learning import Ranker
    return Ranker(setting('MEDGRAPH_GNN'))
def vision_backend():
    backend=os.getenv('MEDGRAPH_VISION_BACKEND','gpu')
    if backend not in ('gpu','gguf'): raise RuntimeError('Unknown MEDGRAPH_VISION_BACKEND')
    return backend

@lru_cache(maxsize=1)
def vision():
    if vision_backend()=='gguf':
        from .vision_gguf import GGUFVision as Vision
    else:
        from .vision import Vision
    if vision_backend()=='gpu' and os.getenv('MEDGRAPH_MEDGEMMA_PATH'):
        return Vision(setting('MEDGRAPH_DENSENET'),setting('MEDGRAPH_THRESHOLDS'),model_id=os.environ['MEDGRAPH_MEDGEMMA_PATH'])
    return Vision(setting('MEDGRAPH_DENSENET'),setting('MEDGRAPH_THRESHOLDS'))
@lru_cache(maxsize=1)
def replay():
    data={}
    with zipfile.ZipFile(setting('MEDGRAPH_REPLAY')) as z:
        for name in z.namelist():
            if not re.fullmatch(r'(?:[^/]+/)*\d+\.json',name): continue
            d=json.loads(z.read(name)); sid=str(d['study_id'])
            if sid!=Path(name).stem or sid in data: raise ValueError('Duplicate or inconsistent replay study ID')
            validate_vector(d['or_vector']); data[sid]=d
    if not data: raise ValueError('No replay studies')
    return data

def error(e):
    # Do not expose secrets or full tracebacks to the browser.
    return HTTPException(503,'Required research artifacts or runtime are unavailable. Check local server logs and INTEGRATION.md.')

def output(sid,vector,report,evidence,mode,**extra):
    return {'study_id':sid,'mode':mode,'or_vector':vector,'report':report,'evidence':evidence,'citation_check':citation_check(report,evidence),'graph':graph_view(sid,vector,evidence),'warning':'Research prototype; predictions and other-study examples are not medical diagnoses.' + (' Train-only RadGraph relation excerpts; source annotations unreviewed.' if evidence_source()=='train_radgraph_relation' else (' Partial community archive: pending drafts excluded.' if partial_research() else '')),'graph_learning_used':bool(ranker()),'evidence_source':evidence_source(),**extra}

@lru_cache(maxsize=1)
def local_vision():
    from .local_vision import LocalDenseNet
    return LocalDenseNet(setting('MEDGRAPH_DENSENET'),setting('MEDGRAPH_THRESHOLDS'))

def local_readiness():
    import importlib.util
    keys=['MEDGRAPH_DENSENET','MEDGRAPH_THRESHOLDS','MEDGRAPH_TRAIN_IDS','MEDGRAPH_GNN',
          'MEDGRAPH_TRAIN_EVIDENCE' if os.getenv('MEDGRAPH_TRAIN_EVIDENCE') else 'MEDGRAPH_COMMUNITIES']
    missing=[k for k in keys if not os.getenv(k) or not Path(os.environ[k]).is_file()]
    missing.extend(k for k in ('torch','torchvision','numpy') if importlib.util.find_spec(k) is None)
    return {'ready':not missing,'missing':missing}

@app.get('/api/health')
def health():
    mode=os.getenv('MEDGRAPH_MODE','replay');
    from .kaggle_batch import ready
    return {'mode':mode,'kaggle_ready':ready() if mode in ('kaggle','unified') else False,'local_cpu':local_readiness() if mode=='unified' else None,'vision_backend':vision_backend() if mode=='live' else None,'evidence_source':evidence_source(),'research_only':True,'partial_research':partial_research(),'configured':{k:bool(os.getenv(k)) for k in ['MEDGRAPH_COMMUNITIES','MEDGRAPH_TRAIN_IDS','MEDGRAPH_REPLAY','MEDGRAPH_DENSENET','MEDGRAPH_THRESHOLDS','MEDGRAPH_GNN']}}

@app.get('/api/studies')
def studies():
    try: return {'study_ids':sorted(replay(),key=int)}
    except Exception as e: print(type(e).__name__,str(e)); raise error(e) from e

@app.get('/api/studies/{sid}/image')
def study_image(sid:str):
    if sid not in replay() or not (path:=archive_image(sid)): raise HTTPException(404,'Original archived image not configured')
    return FileResponse(path,media_type='image/png',headers={'Cache-Control':'no-store'})

@app.get('/api/studies/{sid}')
def study(sid:str):
    try:
        d=replay().get(sid)
        if d is None: raise HTTPException(404,'Study not in saved artifacts')
        vector=validate_vector(d['or_vector']); old=d.get('generated_report') or d.get('description')
        if not old: raise ValueError('Missing original generated report')
        query_text=' '.join(k for k,v in vector.items() if v) if d.get('source')=='saved_or_vector' else old
        ev=retrieve(query_text,knowledge(),[k for k,v in vector.items() if v],exclude=sid,ranker=ranker()) if any(vector.values()) else []
        pred=components().get(sid)
        if pred is not None:
            from .core import fuse
            if fuse(pred['dense'],pred['med'])!=vector or pred['or_vector']!=vector: raise ValueError('Component prediction mismatch')
        # Stored GraphRAG citations refer to old evidence. Do not relabel as current.
        return output(sid,vector,old,ev,'replay',predictions=pred,archive_image_available=bool(archive_image(sid)),historical_graphrag_report=d.get('graphrag_report'),report_kind=('Saved OR predictions rendered deterministically; not a generated radiology report' if d.get('source')=='saved_or_vector' else 'saved image + OR report; retrieved examples are newly ranked, not its citations'))
    except HTTPException: raise
    except Exception as e: print(type(e).__name__,str(e)); raise error(e) from e

@app.post('/api/analyze')
def analyze(file:UploadFile=File(...),execution:str|None=Form(None)):
    mode=os.getenv('MEDGRAPH_MODE','replay')
    if mode=='unified':
        if execution not in ('local','kaggle'): raise HTTPException(400,'Select local or Kaggle execution')
        mode=execution
    if mode not in ('live','kaggle','local'): raise HTTPException(409,'Live analysis disabled; select an archived study instead')
    raw=file.file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(413,'Maximum image size: 10 MB')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG','WEBP') or im.width*im.height>20_000_000: raise ValueError('Unsupported image')
            source_mime=Image.MIME[im.format]; image=im.convert('RGB')
    except (UnidentifiedImageError,ValueError,OSError,Image.DecompressionBombError): raise HTTPException(400,'Invalid PNG, JPEG or WebP image')
    if mode=='local':
        if not local_readiness()['ready']: raise HTTPException(503,'Local CPU dependencies or research artifacts missing; check launcher.')
        try:
            from .local_vision import summarize_local
            with lock:
                model=local_vision()
                pred=model.predict(image); v=pred['dense']; sid='upload-'+uuid.uuid4().hex
                evbase=knowledge(); r=ranker()
                labels=[k for k,x in v.items() if x]
                ev=retrieve(' '.join(labels),evbase,labels,ranker=r) if labels else []
            return {'study_id':sid,'mode':'local','candidate_vector':v,'predictions':pred,
                    'report':summarize_local(v),'report_kind':'deterministic CPU classification summary; not a generated medical report',
                    'graph':graph_view(sid,v,ev),'evidence':ev,'graph_learning_used':bool(r),
                    'evidence_source':evidence_source(),'vision_backend':'dense_cpu',
                    'vision_model':'DenseNet121','image_sha256':hashlib.sha256(raw).hexdigest(),'image_mime':source_mime,
                    'warning':'Research prototype. Local CPU mode: no MedGemma, no OR fusion, no generated clinical report. Other-study evidence is not a diagnosis.'}
        except Exception as e: print(type(e).__name__,str(e)); raise error(e) from e
    if mode=='kaggle':
        from .kaggle_batch import start
        try: return start(raw,source_mime)
        except RuntimeError as e: raise HTTPException(409,str(e)) from e
    try:
        with lock:
            evbase=knowledge(); r=ranker(); model=vision(); pred=model.predict(image); v=pred['or_vector']; sid='upload-'+uuid.uuid4().hex
            ev=retrieve(pred['image_only_report'],evbase,[k for k,x in v.items() if x],ranker=r) if any(v.values()) else []
            report=model.generate(image,report_prompt(v,ev))
        return output(sid,v,report,ev,'live',predictions=pred,image_sha256=hashlib.sha256(raw).hexdigest(),image_mime=source_mime,vision_backend=vision_backend(),vision_model=model.model_id,report_kind='generated GraphRAG research draft (quantized CPU)' if vision_backend()=='gguf' else 'generated GraphRAG research draft')
    except Exception as e: print(type(e).__name__,str(e)); raise error(e) from e

@app.get('/api/jobs/{job}')
def job_status(job:str):
    if os.getenv('MEDGRAPH_MODE') not in ('kaggle','unified'): raise HTTPException(404,'Kaggle mode disabled')
    from .kaggle_batch import get_job
    try: return get_job(job)
    except FileNotFoundError: raise HTTPException(404,'Unknown job')

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1500)

@app.post('/api/query')
def query(q:Question):
    try:
        ev=retrieve(q.question,knowledge(),ranker=ranker()); return {'answer':('Relevant reference excerpts are listed below. These are other-study examples, not a patient-specific answer.' if ev else 'No supported matching evidence found. The system abstains.'),'evidence':ev,'mode':'extractive retrieval','warning':'Research only; no clinical diagnosis.' + (' Train-only RadGraph relation excerpts; source annotations unreviewed.' if evidence_source()=='train_radgraph_relation' else (' Partial community archive: pending drafts excluded.' if partial_research() else ''))}
    except Exception as e: print(type(e).__name__,str(e)); raise error(e) from e

# Same origin, no CORS; start with loopback host only.
if (ROOT/'frontend').is_dir(): app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
