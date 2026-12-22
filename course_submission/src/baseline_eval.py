"""Run the CPU paper-inspired ablation and improvement on the real saved IU split."""
import argparse
import csv
import hashlib
import json
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
import yaml

from .model import load_data, RadarProxy
from .amelioration import fit_policy, masked_f1, predict_policy, METHODS, deduplicated_retrieval

ROOT = Path(__file__).resolve().parents[1]

def score(group, p):
    y, m = group["y"], group["mask"]
    tp = int((y & p & m).sum()); fp = int((~y & p & m).sum()); fn = int((y & ~p & m).sum())
    return dict(macro_f1=float(masked_f1(y, p, m).mean()),
                micro_f1=2*tp/max(1, 2*tp+fp+fn), precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), tp=tp, fp=fp, fn=fn,
                per_label=masked_f1(y, p, m).tolist())

def profile(fn, repeats, n):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter()-start)*1000/n)
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, dict(median_ms_per_study=float(np.median(times)),
                        p95_batch_amortized_ms_per_study=float(np.percentile(times,95)),
                        python_peak_mib=peak/2**20, vram_mib=0)

def bootstrap(g, a, b, seed, n):
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = rng.integers(0,len(a),len(a))
        sub = {k: g[k][i] for k in ("y","mask")}
        deltas.append(score(sub,b[i])["macro_f1"]-score(sub,a[i])["macro_f1"])
    return np.percentile(deltas,[2.5,97.5]).tolist()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=ROOT/"configs/default.yaml")
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args=p.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    path=args.data or (ROOT/Path(cfg["data_dir"]))
    data=load_data(path)
    model=RadarProxy(data.train_y,data.train_mask,cfg["top_k"],cfg["smoothing"])
    val, test=data.groups["val"],data.groups["test"]
    policy=fit_policy(model,val)
    functions=lambda g: {"densenet":lambda:g["densenet"].copy(),
        "medgemma":lambda:g["medgemma"].copy(), "agreement":lambda:g["densenet"] & g["medgemma"],
        "or":lambda:g["densenet"] | g["medgemma"],
        "radar_proxy":lambda:model.predict(g["densenet"],g["medgemma"]),
        "deduplicated_kl":lambda:deduplicated_retrieval(model,g["densenet"],g["medgemma"])[0],
        "gated":lambda:model.gated(g["densenet"],g["medgemma"]),
        "calibrated_gate":lambda:predict_policy(model,g,policy)}
    results={}; preds={}; profiles={}
    for split,g in data.groups.items():
        preds[split]={};results[split]={}
        for method,fn in functions(g).items():
            pred=fn(); preds[split][method]=pred
            results[split][method]=score(g,pred)
            if split=="test":
                _, profiles[method]=profile(fn,cfg["profile_repeats"],len(pred))
    # Check exact agreement on both validation and test cohorts.
    distinct_profiles={}
    for split,g in data.groups.items():
        direct=model.retrieve(g["densenet"])
        _,optimized=deduplicated_retrieval(model,g["densenet"],g["medgemma"])
        if not np.array_equal(direct,optimized) or not np.array_equal(preds[split]["radar_proxy"],preds[split]["deduplicated_kl"]):
            raise ValueError("Optimized retrieval changed the exact neighbor IDs or output")
        distinct_profiles[split]=len(np.unique(g["densenet"],axis=0))
    rng=cfg["seed"]; boot=cfg["bootstrap_repeats"]
    pairs={a+"_to_"+b:bootstrap(test,preds["test"][a],preds["test"][b],rng,boot)
           for a,b in [("agreement","radar_proxy"),("radar_proxy","gated"),("or","calibrated_gate"),("radar_proxy","calibrated_gate")]}
    # Aggregate real failure examples only; do not publish patient reports or IDs.
    old=preds["test"]["radar_proxy"]; new=preds["test"]["gated"]
    corrected=(old & ~new & ~test["y"] & test["mask"]).sum(0)
    removed_true=(old & ~new & test["y"] & test["mask"]).sum(0)
    provenance={n:hashlib.sha256((path/n).read_bytes()).hexdigest() for n in
                ("combined_labels_masks.npz","data_splits.npz","IU_OR_fusion_val_test.csv")}
    report=dict(seed=rng,labels=data.labels,train_studies=len(data.train_ids),
                val_studies=len(val["ids"]),test_studies=len(test["ids"]),
                policy=dict(zip(data.labels,[METHODS[i] for i in policy])),
                metrics=results,profiles=profiles,paired_delta_ci95=pairs,
                unique_expert_profiles=distinct_profiles,exact_neighbor_ids_verified=True,
                removed_false_positives=dict(zip(data.labels,corrected.tolist())),
                removed_true_positives=dict(zip(data.labels,removed_true.tolist())),
                artifacts_sha256=provenance,hardware=dict(platform=platform.platform(),
                python=platform.python_version(),cpu=platform.processor() or platform.machine(),
                logical_cpus=psutil.cpu_count(),ram_gib=round(psutil.virtual_memory().total/2**30,2),
                note="CPU-only saved-vector processing; latency excludes images, LLMs and loading. tracemalloc tracks Python/NumPy allocation, not total RSS."),
                limitations="Nine-label masked proxy; no generated report, no GPU inference, no direct RADAR benchmark reproduction.")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"experiment.json").write_text(json.dumps(report,indent=2)+"\n")
    with (args.out/"metrics.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","method","metric","value","n","provenance"])
        for split,methods in results.items():
            n=len(data.groups[split]["ids"])
            for method,metrics in methods.items():
                for k,v in metrics.items():
                    if k=="per_label":
                        for lab,x in zip(data.labels,v):w.writerow([split,method,"f1_"+lab,x,n,"fresh_saved_vector_evaluation"])
                    else:w.writerow([split,method,k,v,n,"fresh_saved_vector_evaluation"])
                if split=="test":
                    for k,v in profiles[method].items():w.writerow([split,method,k,v,n,"fresh_CPU_profile"])
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
