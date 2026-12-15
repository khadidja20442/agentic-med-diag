"""Notebook-only research workflow. No remote service or tunnel."""
import base64, hashlib, json, os, shutil, zipfile, io
from pathlib import Path

REQUIRED = ('train_evidence.json','splits/train_ids.txt','or_replay.zip',
            'replay_components.json','gnn/rgcn.pt','stage1_best.pth',
            'stage1_validation_predictions.npz')

def prepare_artifacts(repo, input_dir='/kaggle/input'):
    root=Path(input_dir); base=Path(repo)/'data/medgraph'
    base.mkdir(parents=True,exist_ok=True)
    # Allow either original archives or Kaggle's extracted directory layout.
    for name,marker in [('MedGraphRAG_data_and_weights','stage1_best.pth'),
                        ('MedGraphRAG_live_additions','train_evidence.json')]:
        archives=list(root.rglob(name+'.zip'))
        markers=list(root.rglob(marker))
        if len(archives)>1 or len(markers)>1:
            raise ValueError('Ambiguous artifact inputs: '+name)
        if archives:
            with zipfile.ZipFile(archives[0]) as z:
                for item in z.infolist():
                    dest=(Path(repo)/item.filename).resolve()
                    if item.filename.startswith('data/medgraph/') and dest.is_relative_to(base.resolve()) and not item.is_dir():
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(item) as src, dest.open('wb') as dst:
                            shutil.copyfileobj(src,dst)
        elif markers:
            shutil.copytree(markers[0].parent,base,dirs_exist_ok=True)
        else:
            raise FileNotFoundError('Attach private artifact dataset: '+name)
    replay=base/'or_replay.zip'
    if not replay.is_file():
        components=json.loads((base/'replay_components.json').read_text(encoding='utf-8'))
        records={}
        for p in root.rglob('*.json'):
            if not p.stem.isdigit() or p.stem not in components: continue
            try: d=json.loads(p.read_text(encoding='utf-8'))
            except (ValueError,OSError): continue
            if not isinstance(d,dict) or str(d.get('study_id'))!=p.stem or d.get('source')!='saved_or_vector' or not d.get('description') or d.get('or_vector')!=components[p.stem]['or_vector']: continue
            if p.stem in records and records[p.stem]!=d: raise ValueError('Conflicting replay record')
            records[p.stem]=d
        if not records or set(records)!=set(components):
            raise ValueError('Incomplete replay reconstruction')
        with zipfile.ZipFile(replay,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for sid,d in sorted(records.items()): z.writestr(sid+'.json',json.dumps(d,ensure_ascii=False))
        print('Recovered replay records:',len(records))
    env={'MEDGRAPH_MODE':'live','MEDGRAPH_VISION_BACKEND':'gpu','MEDGRAPH_PARTIAL_RESEARCH':'0'}
    keys=('MEDGRAPH_TRAIN_EVIDENCE','MEDGRAPH_TRAIN_IDS','MEDGRAPH_REPLAY','MEDGRAPH_REPLAY_COMPONENTS','MEDGRAPH_GNN','MEDGRAPH_DENSENET','MEDGRAPH_THRESHOLDS')
    for k,p in zip(keys,REQUIRED):
        path=base/p
        if not path.is_file(): raise FileNotFoundError(str(path))
        env[k]=str(path.resolve())
    os.environ.update(env)
    print('Private artifacts ready.')

def analyze_bytes(app, raw, filename):
    from fastapi.testclient import TestClient
    if not raw or len(raw)>10*1024*1024: raise ValueError('Choose an image of at most 10 MB')
    with TestClient(app) as client:
        response=client.post('/api/analyze',files={'file':(Path(filename).name,raw,'application/octet-stream')})
    response.raise_for_status()
    result=response.json()
    digest=hashlib.sha256(raw).hexdigest()
    if result.get('mode')!='live' or result.get('vision_backend')!='gpu' or result.get('image_sha256')!=digest:
        raise ValueError('Expected actual GPU inference bound to the submitted bytes. Restart with the updated code.')
    return result

def save_package(result,raw,filename,output_dir='/kaggle/working/live_results'):
    if result.get('image_sha256')!=hashlib.sha256(raw).hexdigest():
        raise ValueError('Result and image do not match')
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    # Random upload identifier avoids exposing patient names in output filenames.
    sid=result['study_id']
    import re
    if not re.fullmatch(r'upload-[0-9a-f]{32}',sid): raise ValueError('Unexpected study identifier')
    package={'schema':'medgraphrag.kaggle.v1','result':result,
             'image':{'name':Path(filename).name,'mime':result['image_mime'],
                      'sha256':result['image_sha256'],'base64':base64.b64encode(raw).decode('ascii')}}
    out=folder/(sid+'.json')
    out.write_text(json.dumps(package,ensure_ascii=False),encoding='utf-8')
    return out

def analyze_path(app,path):
    p=Path(path).resolve()
    if not p.is_file() or not p.is_relative_to(Path('/kaggle/input').resolve()):
        raise ValueError('Choose a private attached input image')
    if p.stat().st_size>10*1024*1024: raise ValueError('Image exceeds 10 MB')
    raw=p.read_bytes();result=analyze_bytes(app,raw,p.name)
    return result,save_package(result,raw,p.name)

def show_workspace(app):
    import ipywidgets as w
    from IPython.display import display, FileLink
    from PIL import Image
    import pandas as pd
    images=sorted(p for p in Path('/kaggle/input').rglob('*') if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
    select=w.Dropdown(options=[('Choose an attached image',None)]+[(str(p.relative_to('/kaggle/input')),str(p)) for p in images],description='Input:',layout=w.Layout(width='95%'))
    upload=w.FileUpload(accept='.png,.jpg,.jpeg,.webp',multiple=False,description='Upload image')
    run=w.Button(description='Analyze on GPU',button_style='primary',icon='play')
    output=w.Output()
    def on_run(_):
        run.disabled=True
        with output:
            output.clear_output(wait=True)
            try:
                if upload.value:
                    item=next(iter(upload.value.values())) if isinstance(upload.value,dict) else upload.value[0]
                    raw=bytes(item['content']);name=item.get('name') or item.get('metadata',{}).get('name','upload.png')
                elif select.value:
                    p=Path(select.value)
                    if p.stat().st_size>10*1024*1024: raise ValueError('Image exceeds 10 MB')
                    raw=p.read_bytes();name=p.name
                else: raise ValueError('Choose or upload one de-identified image')
                print('Running actual GPU inference...')
                result=analyze_bytes(app,raw,name)
                path=save_package(result,raw,name)
                with Image.open(io.BytesIO(raw)) as im:
                    preview=im.copy();preview.thumbnail((450,450));display(preview)
                print(result['warning']);print(result['report'])
                display(pd.DataFrame({'DenseNet121':result['predictions']['dense'],'MedGemma':result['predictions']['med'],'OR fusion':result['or_vector']}))
                print('Evidence:',len(result['evidence']),'| Graph:',len(result['graph']['nodes']),'nodes,',len(result['graph']['edges']),'edges')
                print('Download package from Kaggle Output:',path)
                display(FileLink(str(path)))
            except Exception as e: print(type(e).__name__+': '+str(e))
            finally: run.disabled=False
    run.on_click(on_run)
    display(w.VBox([w.HTML('<b>MedGraphRAG — research GPU workspace</b><p>Use an attached image or upload a de-identified image (upload takes precedence). Keep all results private. Download the JSON package and open it in the Windows interface.</p>'),select,upload,run,output]))
