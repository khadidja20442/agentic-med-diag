"""Derive study split, read Neo4j graph without changing it, and build separate research graph."""
import argparse,csv,json,os,zipfile
from pathlib import Path
from .core import load_ids,validate_vector,LABELS,extract

def split(index,splits,out):
    import numpy as np
    with open(index,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    with np.load(splits,allow_pickle=False) as s:
        groups={}
        for name,key in [('train','train_idx'),('val','val_idx'),('test','test_idx')]:
            ids=set()
            for i in s[key]:
                row=rows[int(i)]; source=str(row.get('dataset',row.get('source',''))).lower()
                if source in ('iu','iu_xray','iu-xray','iuxray','iu x-ray','indiana university'):
                    sid=row.get('study_id') or row.get('uid') or row.get('image_id')
                    if row.get('global_id') and row['global_id'].split(':',1)[-1] != str(sid): raise ValueError('IU global_id does not match study ID')
                    if not sid: raise ValueError('IU row lacks study ID')
                    ids.add(str(sid))
            if not ids: raise ValueError(f'No IU IDs in {name}; check index source column')
            groups[name]=ids
    if any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]): raise ValueError('Study leakage across splits')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for name,ids in groups.items(): (out/f'{name}_ids.txt').write_text('\n'.join(sorted(ids))+'\n')
    print({k:len(v) for k,v in groups.items()})

def driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(os.getenv('MEDGRAPH_NEO4J_URI','bolt://localhost:7687'),auth=(os.getenv('MEDGRAPH_NEO4J_USER','neo4j'),os.environ['NEO4J_PASSWORD']))

READ='''MATCH (d:Document {source:'iu_xray_reference_report'})-[:HAS_RADGRAPH_MENTION]->(h:RadiologyMention)-[r:RADGRAPH_RELATION]->(t:RadiologyMention)
WHERE d.external_id IN $ids AND h.study_id=d.external_id AND t.study_id=d.external_id AND h.radgraph_run=d.radgraph_run AND t.radgraph_run=d.radgraph_run AND r.radgraph_run=d.radgraph_run
RETURN DISTINCT d.external_id AS study_id,h.text AS head,h.kind AS head_kind,h.assertion AS head_assertion,r.type AS relation,t.text AS tail,t.kind AS tail_kind,t.assertion AS tail_assertion'''
def export_edges(ids,out):
    with driver() as d:
        rows=d.execute_query(READ,ids=sorted(load_ids(ids)),routing_='r').records
        values=[r.data() for r in rows]
    if not values: raise ValueError('No RadGraph relations; verify Neo4j import and training IDs')
    # Preserve assertions in concept identity for GNN; head/tail text retained for unified graph.
    for r in values:
        r['head_raw']=r['head']; r['tail_raw']=r['tail']
        for key in ('head','tail'):
            if str(r.get(key+'_assertion','')).lower() not in ('present','definitely present','dp','anatomy','none',''):
                r[key]=f"{r[key]} [{r[key+'_assertion']}]"
    Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(values,indent=2)); print(len(values),'train source relations')

def unify(edges,vision_zip,out,train_ids):
    allowed=load_ids(train_ids); rows=json.loads(Path(edges).read_text()); nodes={}; links=[]
    def node(key,**props): nodes[key]={'id':key,**props}
    def link(a,b,typ,**props): links.append({'source':a,'target':b,'type':typ,**props})
    for row in rows:
        sid=str(row['study_id']);
        if sid not in allowed: raise ValueError('Nontraining reference in unified graph')
        study='study:'+sid; doc='report:'+sid; node(study,kind='study',label=sid); node(doc,kind='reference_report',label=sid); link(study,doc,'HAS_REFERENCE_REPORT')
        a='concept:'+row['head']; b='concept:'+row['tail']; node(a,kind='assertion_aware_concept',label=row['head']); node(b,kind='assertion_aware_concept',label=row['tail']); link(doc,a,'MENTIONS'); link(doc,b,'MENTIONS'); link(a,b,'REFERENCE_RELATION',relation=row['relation'],study_id=sid)
    with zipfile.ZipFile(vision_zip) as z:
        for n in sorted(z.namelist()):
            if not n.endswith('.json') or not Path(n).stem.isdigit(): continue
            r=json.loads(z.read(n)); sid=str(r['study_id']); v=validate_vector(r['or_vector']); study='study:'+sid; img='image:'+sid; node(study,kind='study',label=sid); node(img,kind='image_prediction_source',label=sid); link(study,img,'HAS_IMAGE_PREDICTION')
            for label,positive in v.items():
                if not positive: continue
                p='prediction:'+sid+':'+label; node(p,kind='unverified_model_prediction',label=label); link(img,p,'MODEL_PREDICTS');
                for c in list(nodes):
                    if c.startswith('concept:') and c.removeprefix('concept:').lower()==label: link(p,c,'LABEL_MATCH_NOT_CLINICAL_FACT')
    # Deduplicate exactly identical relations, preserve study provenance.
    graph={'nodes':list(nodes.values()),'edges':[json.loads(x) for x in sorted({json.dumps(e,sort_keys=True) for e in links})]}; Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(graph,indent=2)); print(len(graph['nodes']),len(graph['edges']))

def import_overlay(path,namespace):
    graph=json.loads(Path(path).read_text());
    # Separate node label and scoped IDs; no deletes or modifications to original graph.
    with driver() as d:
        d.execute_query('CREATE CONSTRAINT medgraph_overlay_id IF NOT EXISTS FOR (n:MedGraphOverlay) REQUIRE (n.namespace,n.id) IS UNIQUE')
        for i in range(0,len(graph['nodes']),500): d.execute_query('UNWIND $rows AS row MERGE (n:MedGraphOverlay {namespace:$ns,id:row.id}) SET n += row',rows=graph['nodes'][i:i+500],ns=namespace)
        for i in range(0,len(graph['edges']),500): d.execute_query('UNWIND $rows AS row MATCH (a:MedGraphOverlay {namespace:$ns,id:row.source}),(b:MedGraphOverlay {namespace:$ns,id:row.target}) MERGE (a)-[r:MEDGRAPH_LINK {type:row.type,study_id:coalesce(row.study_id,\'\'),relation:coalesce(row.relation,\'\')}]->(b)',rows=graph['edges'][i:i+500],ns=namespace)
    print('Imported research overlay namespace:',namespace)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('split'); s.add_argument('--index',required=True); s.add_argument('--splits',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('export'); s.add_argument('--train-ids',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('unify'); s.add_argument('--edges',required=True); s.add_argument('--vision-zip',required=True); s.add_argument('--train-ids',required=True); s.add_argument('--out',required=True)
    s=sub.add_parser('import-overlay'); s.add_argument('--graph',required=True); s.add_argument('--namespace',required=True)
    a=p.parse_args()
    if a.cmd=='split': split(a.index,a.splits,a.out)
    elif a.cmd=='export': export_edges(a.train_ids,a.out)
    elif a.cmd=='unify': unify(a.edges,a.vision_zip,a.out,a.train_ids)
    else: import_overlay(a.graph,a.namespace)
