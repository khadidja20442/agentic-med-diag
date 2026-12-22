"""Validation-calibrated evidence gate; never select the policy using test labels."""
import numpy as np

METHODS = ("gated", "or", "densenet", "medgemma", "agreement")

def masked_f1(y, p, m):
    tp = (y & p & m).sum(axis=0)
    den = (y & m).sum(axis=0) + (p & m).sum(axis=0)
    return np.divide(2 * tp, den, out=np.zeros(y.shape[1]), where=den > 0)

def variants(model, group):
    expert, vlm = group["densenet"], group["medgemma"]
    return {"gated": model.gated(expert, vlm),
            "or": expert | vlm, "densenet": expert, "medgemma": vlm,
            "agreement": expert & vlm}

def fit_policy(model, validation):
    options = variants(model, validation)
    scores = np.stack([masked_f1(validation["y"], options[name], validation["mask"])
                       for name in METHODS])
    # NumPy argmax resolves ties by the fixed priority above.
    return np.argmax(scores, axis=0)

def predict_policy(model, group, policy):
    expert, vlm = group["densenet"], group["medgemma"]
    # A rejected retrieval route must not execute at inference time.
    output = np.zeros_like(expert)
    for index, method in enumerate(METHODS):
        cols = policy == index
        if not cols.any():
            continue
        if method == "gated":
            value = model.gated(expert, vlm)
        elif method == "or":
            value = expert | vlm
        elif method == "densenet":
            value = expert
        elif method == "medgemma":
            value = vlm
        else:
            value = expert & vlm
        output[:, cols] = value[:, cols]
    return output


def deduplicated_retrieval(model, expert, vlm):
    """Compute the same KL retrieval once per distinct binary expert profile.

    This changes only execution scheduling: returned neighbor IDs and SF must
    match the direct batch implementation. No test label is used.
    """
    unique, inverse = np.unique(expert, axis=0, return_inverse=True)
    neighbors = model.retrieve(unique)[inverse]
    pf = expert & vlm
    sf = model.positive[neighbors].any(axis=1) & ~pf
    return pf | sf, neighbors
