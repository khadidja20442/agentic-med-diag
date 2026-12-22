"""RADAR-inspired observation-level reproduction using saved visual predictions.

The final LLM is not rerun here. Labels proxy the semi-structured findings in
RADAR sections 2.2, 3.1 and 3.2; the returned vector is not a clinical report.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

@dataclass
class Data:
    labels: list[str]
    train_y: np.ndarray
    train_mask: np.ndarray
    train_ids: np.ndarray
    groups: dict

def load_data(path: Path) -> Data:
    """Read source artifacts and validate identity, split and binary vectors."""
    with np.load(path / "combined_labels_masks.npz", allow_pickle=False) as a:
        y, mask = a["Y"], a["M"].astype(bool)
        ids = a["global_ids"].astype(str)
        labels = a["labels"].astype(str).tolist()
    with np.load(path / "data_splits.npz", allow_pickle=False) as s:
        split = {k: s[k + "_idx"] for k in ("train", "val", "test")}
    all_idx = np.concatenate(list(split.values()))
    if len(np.unique(all_idx)) != len(all_idx) or set(all_idx) != set(range(len(ids))):
        raise ValueError("Split overlap or incomplete index")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate global IDs")
    train = split["train"][np.char.startswith(ids[split["train"]], "IU:")]
    seen = set()
    groups = {}
    with (path / "IU_OR_fusion_val_test.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for key in ("val", "test"):
        selected = [x for x in rows if x["split"] == key]
        if not selected:
            raise ValueError(f"No {key} rows")
        idx = np.array([int(x["global_row"]) for x in selected])
        if not set(idx).issubset(set(split[key])):
            raise ValueError("Fusion index is not in declared split")
        for i, row in zip(idx, selected):
            if ids[i] != "IU:" + row["study_id"] or i in seen:
                raise ValueError("Mismatched or duplicated study ID")
            seen.add(i)
        values = {}
        for name in ("densenet", "medgemma", "or"):
            v = np.array([[int(row[f"{name}_{label}"]) for label in labels] for row in selected])
            if not np.isin(v, [0, 1]).all():
                raise ValueError("Nonbinary prediction")
            values[name] = v.astype(bool)
        if not np.array_equal(values["or"], values["densenet"] | values["medgemma"]):
            raise ValueError("Saved OR is inconsistent")
        groups[key] = dict(ids=ids[idx], y=y[idx].astype(bool), mask=mask[idx], **values)
    return Data(labels, y[train].astype(bool), mask[train], ids[train], groups)

class RadarProxy:
    """Training-only profile bank; negative KL ranking from paper section 3.2."""

    def __init__(self, train_y, train_mask, top_k=2, smoothing=0.05):
        self.top_k = top_k
        self.smoothing = smoothing
        if not 1 <= top_k <= len(train_y) or not 0 < smoothing < 1:
            raise ValueError("Invalid retrieval settings")
        self.positive = train_y & train_mask
        prevalence = (self.positive.sum(0) + 1) / (train_mask.sum(0) + 2)
        # Adaptation: unknown labels get training prevalence, not a negative label.
        profile = np.where(train_mask, train_y, prevalence)
        self.log_profiles = np.log(self.normalize(profile))

    def normalize(self, scores):
        smoothed = scores.astype(float) + self.smoothing
        return smoothed / smoothed.sum(axis=-1, keepdims=True)

    def retrieve(self, expert):
        # KL(q||p) = sum(q log q) - q @ log(p); first term is constant per query.
        q = self.normalize(expert)
        scores = np.round(q @ self.log_profiles.T, decimals=12)  # stable numerical ties
        return np.argsort(-scores, axis=1, kind="stable")[:, :self.top_k]

    def stages(self, expert, vlm):
        # Section 3.1: observation agreement (PF).
        pf = expert & vlm
        # Section 3.2: positive retrieved information excluding PF.
        neighbors = self.retrieve(expert)
        sf = self.positive[neighbors].any(axis=1) & ~pf
        return pf, sf

    def predict(self, expert, vlm):
        pf, sf = self.stages(expert, vlm)
        return pf | sf

    def gated(self, expert, vlm):
        pf, sf = self.stages(expert, vlm)
        # Extension: do not turn another study's finding into a current finding
        # unless at least one current-image prediction proposes that observation.
        return pf | (sf & (expert | vlm))
