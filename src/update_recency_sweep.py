"""
src/update_recency_sweep.py

Is retraction needed for updating? (third round, Reviewer 7, comment 7.)

Appending a contradicting atom with recency weight w overrides the old record for query x iff
w K_x(new) > K_x(old), i.e. s_old - s_new < tau log w. The paper tested one weight on five facts.
Here 500 CounterFact records of a 1,000-record store are updated from target_true to target_new:

  append(w)   the old record "prompt target_true" stays, "prompt target_new" is appended with mass w;
  retract     the old record is deleted, then the new one is inserted with mass 1.

Reported per query type of the updated records:
  override    the new record outweighs the old one;
  top_mass    the new record has the largest mass in the whole store.
Side effect: the share of rewrite and paraphrase queries of the 500 *unedited* records whose
largest mass is on an updated record.

Usage (from the repository root):
    python src/update_recency_sweep.py
Writes results/update_recency_sweep.json and results/details/update_recency_sweep_outputs/.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import margin_gate_scaling as M
from counterfact_retrieval_benchmark import load_counterfact

WEIGHTS = (1.0, 1.5, 2.5, 5.0, 10.0, 30.0, 100.0, 1000.0)
TAU = 0.07
N_UPDATE, N_KEEP = 500, 500
SEEDS = (0, 1, 2)
OUT_DIR = os.path.join("results", "details", "update_recency_sweep_outputs")


def one_seed(records, emb, encoder, seed):
    keys, queries, q_type, q_rec = emb
    idx = np.random.default_rng(seed).permutation(len(records))[:N_UPDATE + N_KEEP]
    olds = []
    for i in idx:
        req = records[i]["requested_rewrite"]
        olds.append(f"{req['prompt'].format(req['subject'])} {req['target_true']['str'].strip()}")
    old = encoder.encode(olds, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False).to(M.DEVICE)
    new = torch.from_numpy(keys[idx[:N_UPDATE]]).to(M.DEVICE)
    local = -np.ones(len(records), dtype=np.int64)
    local[idx] = np.arange(len(idx))
    out = {}
    for qt in ("rewrite", "paraphrase"):
        sel = np.where((local[q_rec] >= 0) & (q_type == qt))[0]
        rec = torch.from_numpy(local[q_rec[sel]]).to(M.DEVICE)
        q = torch.from_numpy(queries[sel]).to(M.DEVICE)
        s_old, s_new = (q @ old.T).double() / TAU, (q @ new.T).double() / TAU
        upd = rec < N_UPDATE
        r = rec[upd]
        rows = {}
        for w in WEIGHTS:
            ln = s_new + np.log(w)
            both = torch.cat([s_old, ln], dim=1)
            top = both.argmax(1)
            rows[f"append_{w:g}"] = {
                "override": float((ln[upd].gather(1, r[:, None]) > s_old[upd].gather(1, r[:, None])).float().mean()),
                "top_mass": float((top[upd] == r + s_old.shape[1]).float().mean()),
                "unedited_captured": float((top[~upd] >= s_old.shape[1]).float().mean())}
        kept = s_old.clone()
        kept[:, :N_UPDATE] = float("-inf")
        top = torch.cat([kept, s_new], dim=1).argmax(1)
        rows["retract_then_insert"] = {"override": 1.0, "top_mass": float((top[upd] == r + s_old.shape[1]).float().mean()),
                                       "unedited_captured": float((top[~upd] >= s_old.shape[1]).float().mean())}
        gap = (s_old[upd].gather(1, r[:, None]) - s_new[upd].gather(1, r[:, None]))[:, 0]
        rows["weight_needed"] = {f"p{p}": float(torch.exp(torch.quantile(gap, p / 100))) for p in (50, 90, 95, 99, 100)}
        out[qt] = rows
    return out


def main():
    from sentence_transformers import SentenceTransformer
    records = load_counterfact(10 ** 9)
    emb = M.embeddings("counterfact", records, M.MINILM)
    enc = SentenceTransformer(M.MINILM, device=M.DEVICE)
    runs = [one_seed(records, emb, enc, s) for s in SEEDS]
    result = {"tau": TAU, "updated": N_UPDATE, "unedited": N_KEEP, "seeds": SEEDS, "condition": "s_old - s_new < tau log w"}
    for qt in ("rewrite", "paraphrase"):
        result[qt] = {k: {m: {"mean": float(np.mean([r[qt][k][m] for r in runs])), "std": float(np.std([r[qt][k][m] for r in runs], ddof=1))}
                          for m in runs[0][qt][k]} for k in runs[0][qt]}
        print(qt)
        for k, v in result[qt].items():
            print(f"  {k:20s}", {m: round(x["mean"], 3) for m, x in v.items()})
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in ("results/update_recency_sweep.json", os.path.join(OUT_DIR, "update_recency_sweep.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
