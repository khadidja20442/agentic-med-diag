"""Score real saved MedGemma descriptions against IU reference text.

Lexical proxy: lowercase word tokens, corpus BLEU-4, mean ROUGE-L F1.
This is not the paper's exact scorer, dataset cohort or generation procedure.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

def tokens(text):
    return re.findall(r"\b\w+\b", text.lower())

def grams(words, n):
    return Counter(tuple(words[i:i+n]) for i in range(len(words)-n+1))

def bleu4(pairs):
    matches=[0]*4
    counts=[0]*4
    hyp_len=ref_len=0
    for pred, ref in pairs:
        hyp_len+=len(pred); ref_len+=len(ref)
        for n in range(1,5):
            a,b=grams(pred,n),grams(ref,n)
            matches[n-1]+=sum((a & b).values())
            counts[n-1]+=sum(a.values())
    if not all(matches) or not all(counts) or not hyp_len:return 0.0
    return math.exp(min(0,1-ref_len/hyp_len)+sum(math.log(a/b) for a,b in zip(matches,counts))/4)

def rouge_l(pred, ref):
    row=[0]*(len(ref)+1)
    for word in pred:
        last=0
        for j,target in enumerate(ref,1):
            prev=row[j]
            row[j]=last+1 if word==target else max(row[j],row[j-1])
            last=prev
    return 2*row[-1]/max(1,len(pred)+len(ref))

def evaluate(saved, references):
    pairs={"M1":[],"M15":[]}
    skipped={}
    with zipfile.ZipFile(saved) as z, zipfile.ZipFile(references) as refs:
        manifest=json.loads(z.read("run_manifest.json"))
        used={k:set() for k in pairs}
        for name in z.namelist():
            if not name.startswith("records/") or not name.endswith(".json"):continue
            r=json.loads(z.read(name)); sid=str(r["study_id"]); arm=r["arm"]
            if arm not in pairs:continue
            if sid in used[arm]:raise ValueError("Duplicate study")
            try: reference=json.loads(refs.read(f"studies/{sid}.json"))["model_input"]
            except KeyError: skipped[arm]=skipped.get(arm,0)+1; continue
            if not r["description"].strip() or not reference.strip():continue
            used[arm].add(sid); pairs[arm].append((tokens(r["description"]),tokens(reference)))
    if used["M1"]!=used["M15"] or not used["M1"]:raise ValueError("Unequal evaluation cohorts")
    return {"dataset":manifest["dataset"],"dataset_revision":manifest["dataset_revision"],
            "gpu_of_saved_generation":manifest["gpu"],"model_ids":manifest["models"],
            "reference":"RadGraph model_input, findings plus impression where present",
            "scoring":"Lowercase regex word tokens; unsmoothed corpus BLEU-4; mean ROUGE-L F1.",
            "limitations":"Distinct 42-study frozen image holdout; frontal/lateral or both, not RADAR 3199 frontal studies. Scores are not official RADAR evaluator; no graph-generated descriptions.",
            "methods":{name:{"n":len(values),"bleu4":bleu4(values),"rouge_l":sum(rouge_l(a,b) for a,b in values)/len(values)} for name,values in pairs.items()},
            "skipped_missing_reference":skipped,
            "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (saved,references)}}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    r=evaluate(a.data/"medgemma_final_holdout_results.zip",a.data/"radgraph_v1.zip")
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"lexical.json").write_text(json.dumps(r,indent=2)+"\n")
    with (a.out/"lexical_metrics.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","method","metric","value","n","provenance"])
        for name,metrics in r["methods"].items():
            for metric in ("bleu4","rouge_l"):
                w.writerow(["frozen_image_holdout",name,metric,metrics[metric],metrics["n"],"fresh_scoring_of_saved_text"])
    print(json.dumps(r,indent=2))
