"""
src/certificate_utility.py

What the two certificates give on real sentence embeddings (third round, Reviewer 5, comment 2;
Reviewer 7, comment 4).

  truncation   k_eps of Corollary 1 for CounterFact rewrite and paraphrase queries against
               stores of MiniLM keys, instead of random vectors in R^128. Values are unit-norm
               GPT-2 token embeddings of the targets (V_max = 1), so the certified depth can be
               compared with the smallest k whose *measured* truncation error is <= eps.
  screening    the insertion-time radius r_i of Proposition 2 as a warning signal: records are
               ranked by r_i, which needs only the stored keys and the canonical query, and we
               ask how well a small radius predicts that a later paraphrase retrieves the wrong
               record. Baseline: the highest cosine between the new key and any stored key.

Usage (from the repository root):
    python src/certificate_utility.py
Writes results/certificate_utility.json and results/details/certificate_utility_outputs/.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import margin_gate_scaling as M
from counterfact_retrieval_benchmark import load_counterfact
from counterfact_rome_benchmark import first_subtoken_id
from roas_analysis import roc_auc

TAUS = (0.05, 0.07, 0.10)
EPS = (0.01, 0.05, 0.10)
SIZES = {"counterfact": (500, 2000, 10000), "zsre": (500, 2000, 9000)}
SEEDS = (0, 1, 2)
N_QUERIES = 300          # per store and query type, for the measured error
DEVICE = M.DEVICE
OUT_DIR = os.path.join("results", "details", "certificate_utility_outputs")


def store(emb, order, n, qt):
    keys, queries, q_type, q_rec = emb
    idx = order[:n]
    local = -np.ones(len(keys), dtype=np.int64)
    local[idx] = np.arange(n)
    sel = np.where((local[q_rec] >= 0) & (q_type == qt))[0]
    return torch.from_numpy(keys[idx]).to(DEVICE), torch.from_numpy(queries[sel]).to(DEVICE), \
        torch.from_numpy(local[q_rec[sel]]).to(DEVICE), idx


def truncation(emb, values, n, qt, seed=0):
    order = np.random.default_rng(seed).permutation(len(emb[0]))
    k, q, _, idx = store(emb, order, n, qt)
    pick = torch.from_numpy(np.random.default_rng(seed).permutation(len(q))[:N_QUERIES]).to(DEVICE)
    v = values[torch.from_numpy(idx).to(DEVICE)]
    rows = {}
    for tau in TAUS:
        cert = {e: [] for e in EPS}
        meas = {e: [] for e in EPS}
        for x in q[pick]:
            p, o = torch.softmax((k @ x).double() / tau, 0).sort(descending=True)
            mass = p.cumsum(0)
            bound = 2.0 * (1.0 - mass).clamp_min(0)
            part = (p[:, None] * v[o].double()).cumsum(0)          # partial sums of the read
            err = (part[-1] - part / mass[:, None]).norm(dim=1)
            for e in EPS:
                cert[e].append(int((bound > e).sum()) + 1)
                # smallest k from which the measured error stays within eps
                bad = torch.nonzero(err > e)
                meas[e].append(int(bad[-1]) + 2 if len(bad) else 1)
        rows[str(tau)] = {str(e): {"certified_mean": float(np.mean(cert[e])), "certified_median": float(np.median(cert[e])),
                                   "certified_fraction": float(np.mean(cert[e]) / n),
                                   "measured_mean": float(np.mean(meas[e])), "measured_median": float(np.median(meas[e]))}
                          for e in EPS}
    return rows


def screening(dataset, emb, n, seed):
    order = np.random.default_rng(seed).permutation(len(emb[0]))
    k, q0, own0, _ = store(emb, order, n, "rewrite")
    radius = torch.empty(n, device=DEVICE)
    kk = torch.empty(n, device=DEVICE)
    for i in range(0, n, 512):
        s = q0[i:i + 512] @ k.T
        o = own0[i:i + 512]
        g = k[o] @ k.T
        d = (2 - 2 * g).clamp_min(1e-12).sqrt()
        r = (s.gather(1, o[:, None]) - s) / d
        r.scatter_(1, o[:, None], float("inf"))
        radius[o] = r.min(1).values
        g.scatter_(1, o[:, None], -1.0)
        kk[o] = g.max(1).values
    k, qp, ownp, _ = store(emb, order, n, "paraphrase")
    wrong = torch.cat([(qp[i:i + 1024] @ k.T).argmax(1) != ownp[i:i + 1024] for i in range(0, len(qp), 1024)]).cpu().numpy()
    r = radius[ownp].cpu().numpy().astype(float)
    c = kk[ownp].cpu().numpy().astype(float)
    cut = np.quantile(radius.cpu().numpy(), 0.10)
    low = r <= cut
    return {"wrong_rate": float(wrong.mean()), "auc_radius": roc_auc(-r, wrong), "auc_max_key_cosine": roc_auc(c, wrong),
            "wrong_rate_lowest_decile": float(wrong[low].mean()), "wrong_rate_rest": float(wrong[~low].mean()),
            "share_of_errors_in_lowest_decile": float(wrong[low].sum() / max(wrong.sum(), 1)),
            "median_radius": float(np.median(radius.cpu().numpy()))}


def main():
    records = load_counterfact(10 ** 9)
    emb = M.embeddings("counterfact", records, M.MINILM)
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    E = GPT2LMHeadModel.from_pretrained("gpt2").get_input_embeddings().weight.detach()
    ids = torch.tensor([first_subtoken_id(tok, r["requested_rewrite"]["target_new"]["str"]) for r in records])
    values = F.normalize(E[ids], dim=-1).to(DEVICE)
    result = {"encoder": M.MINILM, "values": "unit-norm GPT-2 token embeddings of the targets", "queries_per_cell": N_QUERIES,
              "truncation": [], "screening": {}}
    for n in SIZES["counterfact"]:
        for qt in ("rewrite", "paraphrase"):
            r = truncation(emb, values, n, qt)
            result["truncation"].append({"N": n, "query_type": qt, "by_tau": r})
            print(f"N={n:5d} {qt:10s} eps=.05 " + " | ".join(
                f"tau {t}: cert {r[t]['0.05']['certified_mean']:.0f} ({100 * r[t]['0.05']['certified_fraction']:.1f}%) med {r[t]['0.05']['certified_median']:.0f}"
                f" measured {r[t]['0.05']['measured_mean']:.0f} med {r[t]['0.05']['measured_median']:.0f}" for t in r), flush=True)
    for ds, sizes in SIZES.items():
        e = emb if ds == "counterfact" else M.embeddings(ds, M.load_zsre(), M.MINILM)
        result["screening"][ds] = []
        for n in sizes:
            runs = [screening(ds, e, n, s) for s in SEEDS]
            row = {"N": n, **{k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in runs[0]}}
            result["screening"][ds].append(row)
            print(ds, n, {k: round(v["mean"], 3) for k, v in row.items() if k != "N"}, flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in ("results/certificate_utility.json", os.path.join(OUT_DIR, "certificate_utility.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
