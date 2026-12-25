"""
src/key_gate_factorial.py

Separating the key space from the gating rule (third round, Reviewer 7, comment 5).

Table 6 compares GRACE with the atom-space read, which differ in key space, gate, value,
intervention layer and editing procedure at once. Here only two factors vary:

  key space   sentence   MiniLM embedding of "rewrite prompt + new target" (the read's key);
              prompt     MiniLM embedding of the rewrite prompt alone (same key text as GRACE);
              hidden     GPT-2 last-token input activation of layer 9's MLP on the rewrite
                         prompt (GRACE's key), compared by negative Euclidean distance as in GRACE;
  gate        absolute   best score >= theta;
              margin     best score - second score >= gamma.

Everything else is fixed. All 500 records are stored at once, thresholds maximize Youden's J on
records 500-999, evaluation is on records 0-499, and when a gate fires the top-1 record's target
embedding is mixed into the final hidden state with lambda = 0.6 (one fixed value, no training).
Because score scales differ between key spaces, candidate thresholds are the 0.25%-spaced
quantiles of the calibration scores rather than a fixed grid.

Usage (from the repository root):
    python src/key_gate_factorial.py
Writes results/key_gate_factorial.json and results/details/key_gate_factorial_outputs/.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from counterfact_retrieval_benchmark import load_counterfact
from counterfact_rome_benchmark import first_subtoken_id
from roas_analysis import roc_auc, youden_threshold

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER, LAM = 9, 0.60
OUT_DIR = os.path.join("results", "details", "key_gate_factorial_outputs")


def queries_of(r):
    req = r["requested_rewrite"]
    return ([("rewrite", req["prompt"].format(req["subject"]))]
            + [("paraphrase", p) for p in r["paraphrase_prompts"][:2]]
            + [("neighborhood", p) for p in r["neighborhood_prompts"][:2]])


@torch.no_grad()
def forward_all(model, tok, texts):
    """Layer-9 MLP input at the last token, and the final hidden state (post ln_f) there."""
    keys, finals, cap = [], [], {}
    handle = model.transformer.h[LAYER].mlp.c_fc.register_forward_hook(lambda m, i, o: cap.__setitem__("k", i[0][:, -1, :].detach()))
    for t in texts:
        h = model.transformer(tok.encode(t, return_tensors="pt").to(DEVICE)).last_hidden_state[:, -1, :]
        keys.append(cap["k"][0].cpu()); finals.append(h[0].cpu())
    handle.remove()
    return torch.stack(keys), torch.stack(finals)


def top2(q, k, metric):
    s = (q @ k.T) if metric == "cosine" else -torch.cdist(q.double(), k.double())
    v, i = torch.topk(s.double(), 2, dim=1)
    return v[:, 0].numpy(), v[:, 1].numpy(), i[:, 0].numpy()


def main():
    from sentence_transformers import SentenceTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE).eval()
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
    records = load_counterfact(1000)
    encode = lambda x: enc.encode(x, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False).cpu()

    qt, qtext, qrec = [], [], []
    for i, r in enumerate(records):
        for t, text in queries_of(r):
            qt.append(t); qtext.append(text); qrec.append(i)
    qt, qrec = np.array(qt), np.array(qrec)
    prompts = [r["requested_rewrite"]["prompt"].format(r["requested_rewrite"]["subject"]) for r in records]
    targets = [r["requested_rewrite"]["target_new"]["str"].strip() for r in records]
    new_id = np.array([first_subtoken_id(tok, r["requested_rewrite"]["target_new"]["str"]) for r in records])
    true_id = np.array([first_subtoken_id(tok, r["requested_rewrite"]["target_true"]["str"]) for r in records])

    q_sent = encode(qtext)
    q_hid, q_final = forward_all(model, tok, qtext)
    rewrite_rows = np.where(qt == "rewrite")[0]            # one per record, in record order
    spaces = {"sentence": (q_sent, encode([f"{p} {t}" for p, t in zip(prompts, targets)]), "cosine"),
              "prompt": (q_sent, encode(prompts), "cosine"),
              "hidden": (q_hid, q_hid[rewrite_rows], "neg_euclidean")}
    W = model.lm_head.weight.detach().cpu()
    base_logp = q_final @ W.T
    result = {"model": "gpt2", "layer": LAYER, "lambda": LAM, "injected_value": "token embedding of the top-1 record's target",
              "calibration_records": "500-999", "evaluation_records": "0-499", "cells": {}}

    ev, ca = qrec < 500, qrec >= 500
    ids_new, ids_true, kind = new_id[qrec[ev]], true_id[qrec[ev]], qt[ev]

    def score(logits):
        n = np.arange(len(logits))
        L = logits.numpy()
        pn, pt, am = L[n, ids_new], L[n, ids_true], L.argmax(1) == ids_new
        return {"efficacy": float((pn > pt)[kind == "rewrite"].mean()), "rewrite_argmax": float(am[kind == "rewrite"].mean()),
                "paraphrase_score": float((pn > pt)[kind == "paraphrase"].mean()), "paraphrase_argmax": float(am[kind == "paraphrase"].mean()),
                "neighborhood_score": float((pt > pn)[kind == "neighborhood"].mean())}

    result["unedited"] = score(base_logp[torch.from_numpy(ev)])
    for name, (q, k, metric) in spaces.items():
        s1c, s2c, _ = top2(q[torch.from_numpy(ca)], k[500:], metric)
        s1, s2, top = top2(q[torch.from_numpy(ev)], k[:500], metric)
        for gate in ("absolute", "margin"):
            sc, se = (s1c, s1) if gate == "absolute" else (s1c - s2c, s1 - s2)
            pos_c = qt[ca] != "neighborhood"
            thr, _ = youden_threshold(sc, pos_c, np.unique(np.quantile(sc, np.linspace(0, 1, 401))))
            fire, ok, para, neigh = se >= thr, top == qrec[ev], kind == "paraphrase", kind == "neighborhood"
            h = q_final[torch.from_numpy(ev)].clone()
            f = torch.from_numpy(fire)
            h[f] = (1 - LAM) * h[f] + LAM * W[torch.from_numpy(new_id[top[fire]])]
            cell = {"metric": metric, "threshold": float(thr), "auc": roc_auc(se, kind != "neighborhood"),
                    "paraphrase_top1": float(ok[para].mean()), "rewrite_activation": float((fire & ok)[kind == "rewrite"].mean()),
                    "paraphrase_activation": float((fire & ok)[para].mean()), "paraphrase_wrong_record": float((fire & ~ok)[para].mean()),
                    "neighborhood_false_activation": float(fire[neigh].mean()), **score(h @ W.T)}
            result["cells"][f"{name}/{gate}"] = cell
            print(f"{name + '/' + gate:18s}", {a: (round(100 * b, 1) if a not in ("metric", "threshold") else b) for a, b in cell.items()}, flush=True)
    print("unedited", {a: round(100 * b, 1) for a, b in result["unedited"].items()})
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in ("results/key_gate_factorial.json", os.path.join(OUT_DIR, "key_gate_factorial.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
