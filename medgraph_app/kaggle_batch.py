"""Opt-in, private, one-shot research jobs via the official Kaggle CLI.
No tunnel, remote HTTP service, secrets upload, or automatic resubmission.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, tempfile, threading, time, uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'data'/'medgraph'/'kaggle_jobs'
WORKER='medgraphrag-pfe-private-worker'
REPO='https://github.com/khadidja20442/agentic-med-diag.git'
BRANCH='feature/medgraph-system-integration'
ARTIFACTS='medgraphrag-artifacts'
LOCK=threading.Lock()
ACTIVE=None

def cfg():
    owner=os.environ.get('MEDGRAPH_KAGGLE_OWNER','ikhlasseikhlasse')
    source=os.environ.get('MEDGRAPH_KAGGLE_MODEL_KERNEL','').strip()
    if not re.fullmatch(r'[a-z0-9_-]+',owner): raise ValueError('Invalid Kaggle owner')
    if source and not re.fullmatch(re.escape(owner)+r'/[a-z0-9-]+',source): raise ValueError('Model output must belong to your own Kaggle account')
    if source==owner+'/'+WORKER: raise ValueError('Use a separate private notebook for model output')
    return owner,source

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)

def cli(*args,timeout=180):
    # Reuse the authenticated isolated tool environment, including its six dependency.
    uv=shutil.which('uv')
    if not uv: raise RuntimeError('uv not found; install the Kaggle CLI as instructed')
    p=subprocess.run([uv,'tool','run','kaggle',*map(str,args)],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
    if p.returncode: raise RuntimeError('Kaggle CLI failed: '+ ' '.join(map(str,args[:2]))+'; check CLI authentication, quota, network or Kaggle notebook status.')
    return p.stdout

def worker_source(job,probe,model_source):
    # Only nonsecret identifiers are injected. No image bytes or tokens in notebook source.
    settings=repr({'job':job,'probe':probe,'model_source':model_source})
    return 'SETTINGS = '+settings+'\n'+WORKER_CODE

WORKER_CODE = r'''
import os, sys, json, hashlib, subprocess
from pathlib import Path
out=Path('/kaggle/working')/('medgraph-'+SETTINGS['job']+'.json')
try:
    import torch
    from huggingface_hub import hf_hub_download
    assert torch.cuda.is_available(), 'GPU unavailable'
    if SETTINGS['model_source']:
        # User-owned, private notebook output containing the exact accepted HF snapshot.
        matches=[p.parent for p in Path('/kaggle/input').rglob('config.json') if p.parent.name=='medgemma-model']
        if len(matches)!=1 or not list(matches[0].glob('*.safetensors')):
            raise RuntimeError('Private MedGemma snapshot missing')
        os.environ['MEDGRAPH_MEDGEMMA_PATH']=str(matches[0])
    else:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
        hf_hub_download('google/medgemma-4b-it','config.json',token=os.environ['HF_TOKEN'])
    if SETTINGS['probe']:
        out.write_text(json.dumps({'job':SETTINGS['job'],'ok':True,'gpu':torch.cuda.get_device_name(0)}))
    else:
        repo=Path('/kaggle/working/medgraph-live')
        subprocess.run(['git','clone','--branch','feature/medgraph-system-integration','--single-branch','https://github.com/khadidja20442/agentic-med-diag.git',str(repo)],check=True)
        os.chdir(repo);sys.path.insert(0,str(repo))
        subprocess.run([sys.executable,'-m','pip','install','-r','requirements-medgraph-vision.txt'],check=True)
        from medgraph_app.kaggle_workflow import prepare_artifacts, analyze_bytes
        prepare_artifacts(repo)
        from medgraph_app.launch_live import preflight
        app=preflight()
        matches=list(Path('/kaggle/input').rglob('medgraph-input-'+SETTINGS['job']+'.json'))
        if len(matches)!=1: raise RuntimeError('Job manifest missing or ambiguous')
        manifest=json.loads(matches[0].read_text())
        image=matches[0].parent/manifest['file']
        assert image.is_file() and image.parent==matches[0].parent
        raw=image.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest['sha256']
        result=analyze_bytes(app,raw,image.name)
        out.write_text(json.dumps({'job':SETTINGS['job'],'ok':True,'result':result},ensure_ascii=False))
except Exception as exc:
    # No token, private image contents, or raw exception messages in job outputs.
    out.write_text(json.dumps({'job':SETTINGS['job'],'ok':False,'error_type':type(exc).__name__}))
'''

def push_worker(folder,job,probe,owner,source,dataset=None):
    folder.mkdir(parents=True,exist_ok=True)
    meta={'id':owner+'/'+WORKER,'title':'Medgraphrag PFE Private Worker','code_file':'worker.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':True,'machine_shape':'NvidiaTeslaT4','dataset_sources':[] if probe else [owner+'/'+ARTIFACTS,dataset],'competition_sources':[],'kernel_sources':[source] if source else [],'model_sources':[]}
    write(folder/'kernel-metadata.json',meta)
    (folder/'worker.py').write_text(worker_source(job,probe,source),encoding='utf-8')
    reply=cli('kernels','push','-p',folder,'--timeout','3600',timeout=300)
    match=re.search(r'Kernel version\s+(\d+)\s+successfully pushed',reply,re.I)
    if not match or 'not valid' in reply.lower(): raise RuntimeError('Kaggle did not confirm a valid submitted kernel version. Check the private worker notebook.')
    return owner+'/'+WORKER+'/'+match.group(1)

def wait_output(version,job,folder,update=lambda **_:None):
    deadline=time.monotonic()+5400
    name='medgraph-'+job+'.json'
    folder.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<deadline:
        try:
            status=cli('kernels','status',version,timeout=90)
        except (RuntimeError,subprocess.TimeoutExpired):
            update(status='waiting',message='Waiting for Kaggle status; no new submission.')
            time.sleep(20);continue
        m=re.search(r'has status "([^"]+)"',status,re.I)
        value=m.group(1).split('.')[-1].lower() if m else 'unknown'
        if value in ('error','failed','cancelled','canceled'):
            raise RuntimeError('Kaggle worker ended with '+value+'. Check the exact notebook version.')
        if value in ('complete','completed'):
            try:
                cli('kernels','output',version,'-p',folder,'--file-pattern','^'+re.escape(name)+'$','--force',timeout=180)
                p=folder/name
                if p.is_file():
                    d=json.loads(p.read_text(encoding='utf-8'))
                    if d.get('job')!=job: raise RuntimeError('Unexpected job identifier')
                    return d
            except subprocess.TimeoutExpired: pass
        update(status='running' if value=='running' else 'waiting',message='Kaggle: '+value+' (GPU queue, initialization and inference may take time).')
        time.sleep(20)
    raise RuntimeError('Local wait limit reached; remote notebook may still be running. Check its exact version; do not resubmit blindly.')

def probe():
    owner,source=cfg()
    job=uuid.uuid4().hex
    # Clear an old proof before the new attempt, but never delete remote resources.
    marker=STATE/'probe.json';marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        print('Submitting a private GPU access probe (no image upload).',flush=True)
        version=push_worker(folder/'kernel',job,True,owner,source)
        print('Worker version:',version,flush=True)
        d=wait_output(version,job,folder/'output',lambda **x:print(x['message'],flush=True))
    if not d.get('ok'): raise RuntimeError('GPU/model access probe failed: '+str(d.get('error_type','unknown'))+'. HF secrets may not be inherited by API runs. See KAGGLE_BATCH_GUIDE.md.')
    write(marker,{'owner':owner,'source':source,'gpu':d['gpu'],'version':version,'checked_at':time.time()})
    print('PROBE PASSED:',d['gpu'],flush=True)

def ready():
    try:
        d=json.loads((STATE/'probe.json').read_text()); owner,source=cfg()
        return d.get('owner')==owner and d.get('source')==source and time.time()-d.get('checked_at',0)<86400
    except (ValueError,OSError,TypeError): return False

def get_job(job):
    if not re.fullmatch(r'[0-9a-f]{32}',job): raise FileNotFoundError
    return json.loads((STATE/job/'status.json').read_text(encoding='utf-8'))

def start(raw,mime):
    global ACTIVE
    if not ready(): raise RuntimeError('Run the Kaggle GPU access probe first (valid for 24 hours).')
    with LOCK:
        if ACTIVE is not None: raise RuntimeError('One research job at a time.')
        job=uuid.uuid4().hex;folder=STATE/job
        digest=hashlib.sha256(raw).hexdigest()
        owner,source=cfg()
        dataset=owner+'/medgraph-input-'+job[:16]
        status={'job':job,'status':'uploading','message':'Preparing private research input.','dataset':dataset}
        write(folder/'status.json',status)
        ACTIVE=job
    def update(**changes):
        status.update(changes);write(folder/'status.json',status)
    def run():
        global ACTIVE
        try:
            with tempfile.TemporaryDirectory() as tmp:
                work=Path(tmp);input_dir=work/'input';input_dir.mkdir()
                name='image'+{'image/png':'.png','image/jpeg':'.jpg','image/webp':'.webp'}[mime]
                (input_dir/name).write_bytes(raw)
                write(input_dir/('medgraph-input-'+job+'.json'),{'file':name,'sha256':digest})
                write(input_dir/'dataset-metadata.json',{'id':dataset,'title':'Medgraph Input '+job[:16],'licenses':[{'name':'other'}],'description':'Private de-identified research input. No public license granted.'})
                cli('datasets','create','-p',input_dir,'--keep-tabular',timeout=300)
                for _ in range(30):
                    text=cli('datasets','status',dataset,timeout=60).strip().lower()
                    if re.search(r'\bready\b',text): break
                    if re.search(r'\b(error|failed|failure)\b',text): raise RuntimeError('Private dataset creation failed.')
                    time.sleep(10)
                else: raise RuntimeError('Private dataset not ready. Check Kaggle before retrying.')
                update(status='submitting',message='Submitting private GPU research job.')
                version=push_worker(work/'kernel',job,False,owner,source,dataset)
                update(status='waiting',kernel=version,message='Waiting for GPU.')
                d=wait_output(version,job,work/'output',update)
                if not d.get('ok'): raise RuntimeError('GPU worker failed: '+str(d.get('error_type','unknown'))+'. Review private notebook.')
                result=d['result']
                if result.get('mode')!='live' or result.get('vision_backend')!='gpu' or result.get('image_sha256')!=digest: raise RuntimeError('Result does not match this live GPU input.')
                update(status='complete',message='GPU research results ready.',result=result)
        except Exception as e:
            # All expected CLI failures are sanitized; unexpected exceptions do not expose secrets.
            update(status='error',message=str(e) if isinstance(e,RuntimeError) else 'Research job failed ('+type(e).__name__+'). Check Kaggle.')
        finally:
            with LOCK: ACTIVE=None
    threading.Thread(target=run,daemon=True).start()
    return {'job':job,'status':'uploading','message':'Preparing private research input.'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--probe',action='store_true',required=True)
    p.parse_args()
    probe()
