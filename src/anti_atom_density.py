"""
src/anti_atom_density.py

When does a matched anti-atom trigger fallback? (third round, Reviewer 7, comments 1 and 2;
Reviewer 5, comment 3.)

With a = K_x(w*) m and Z_o the kernel mass of the remaining records, the net signed mass of the
anti-atom read is Z_o / (Z_o + 2a), so the rule "answer from memory iff net mass >= 1/2" falls
back iff Z_o < 2a. This script measures how often that holds on real sentence embeddings.

  store sweep    For every record of a CounterFact or zsRE store of size N, its matched
                 anti-atom is added and the record's own rewrite and paraphrase queries are
                 tested. The net mass is computed
                   full     over all N keys,
                   top10    over the 10 highest-scoring positive keys, with the anti-atom of a
                            retrieved record always fetched with it (the ANN setting),
                 at decision temperatures TAUS. As tau -> 0 the rule becomes "fall back iff the
                 nearest stored key is a retracted one", so its rate tends to top-1 recall.
  collateral     The cost side: one *other* record is retracted, the one with the highest score
                 on the query, and we count queries that fall back although their own record is
                 still stored. This is the worst single retraction for that query.
  local density  CounterFact, N = 500: c extra keys are added around every record and the
                 retraction is tested again. Three kinds of neighbor:
                   competing  same prompt, another record's target of the same relation
                              (competing factual associations),
                   similar    same relation template, another subject and target
                              (semantically similar records),
                   restated   the record's own statement in the other prompts CounterFact gives
                              for it (generation prompts; closely related keys).

Usage (from the repository root):
    python src/anti_atom_density.py
Writes results/anti_atom_density.json and results/details/anti_atom_density_outputs/.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import margin_gate_scaling as M
from counterfact_retrieval_benchmark import load_counterfact

TAUS = (0.01, 0.03, 0.05, 0.07, 0.10)
SIZES = {"counterfact": (500, 2000, 10000), "zsre": (500, 2000, 9000)}
SEEDS = (0, 1, 2)
TOPK = 10
COUNTS = (0, 1, 2, 3, 5, 10)
DEVICE = M.DEVICE
OUT_DIR = os.path.join("results", "details", "anti_atom_density_outputs")


def log_rest(scores: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
    """log sum_j exp(scores_j) over all columns except `drop` (one per row)."""
    s = scores.clone()
    s.scatter_(1, drop[:, None], float("-inf"))
    return torch.logsumexp(s, dim=1)


def falls_back(sims: torch.Tensor, retracted: torch.Tensor, tau: float) -> torch.Tensor:
    """Z_o < 2a, evaluated in log space."""
    s = sims.double() / tau
    a = s.gather(1, retracted[:, None])[:, 0]
    return log_rest(s, retracted) < np.log(2.0) + a


def store_sweep(dataset, emb, order, n):
    keys, queries, q_type, q_rec = emb
    idx = order[:n]
    local = -np.ones(len(keys), dtype=np.int64)
    local[idx] = np.arange(n)
    k = torch.from_numpy(keys[idx]).to(DEVICE)
    out = {}
    for qt in ("rewrite", "paraphrase"):
        sel = np.where((local[q_rec] >= 0) & (q_type == qt))[0]
        own_all = torch.from_numpy(local[q_rec[sel]]).to(DEVICE)
        acc = {f"{m}_{t}": [] for m in ("full", "top10", "collateral_full", "collateral_top10") for t in TAUS}
        top1 = []
        for i in range(0, len(sel), 1024):
            sims = torch.from_numpy(queries[sel[i:i + 1024]]).to(DEVICE) @ k.T
            own = own_all[i:i + 1024]
            top1.append(sims.argmax(1) == own)
            masked = sims.clone()
            masked.scatter_(1, own[:, None], float("-inf"))
            other = masked.argmax(1)
            vals, ind = torch.topk(sims, TOPK, dim=1)
            for t in TAUS:
                acc[f"full_{t}"].append(falls_back(sims, own, t))
                acc[f"collateral_full_{t}"].append(falls_back(sims, other, t))
                for name, r in (("top10", own), ("collateral_top10", other)):
                    hit = ind == r[:, None]
                    pos = hit.float().argmax(1)
                    # not among the candidates: the pair is never read and there is no fallback
                    acc[f"{name}_{t}"].append(hit.any(1) & falls_back(vals, pos, t))
        out[qt] = {"top1_recall": float(torch.cat(top1).float().mean()),
                   **{key: float(torch.cat(v).float().mean()) for key, v in acc.items()}}
    return out


def local_density(records, emb, encoder, n=500, seed=0):
    keys, queries, q_type, q_rec = emb
    rng = np.random.default_rng(seed)
    by_rel = {}
    for r in records:
        by_rel.setdefault(r["requested_rewrite"]["relation_id"], []).append(r["requested_rewrite"])
    texts = {k: [] for k in ("competing", "similar", "restated")}
    cmax = max(COUNTS)
    for r in records[:n]:
        req = r["requested_rewrite"]
        new = req["target_new"]["str"].strip()
        prompt = req["prompt"].format(req["subject"])
        pool = by_rel[req["relation_id"]]
        targets = sorted({q["target_new"]["str"].strip() for q in pool} | {q["target_true"]["str"].strip() for q in pool})
        targets = [t for t in targets if t != new]
        pick = rng.permutation(len(targets))[:cmax]
        comp = [f"{prompt} {targets[j]}" for j in pick]
        others = [q for q in pool if q["subject"] != req["subject"]]
        sim = [f"{others[j]['prompt'].format(others[j]['subject'])} {others[j]['target_new']['str'].strip()}"
               for j in rng.permutation(len(others))[:cmax]]
        rest = [f"{p} {new}" for p in dict.fromkeys(r["generation_prompts"])][:cmax]
        for kind, lst in (("competing", comp), ("similar", sim), ("restated", rest)):
            texts[kind].append(lst)
    k = torch.from_numpy(keys[:n]).to(DEVICE)
    out = {}
    for kind, lists in texts.items():
        flat = [t for lst in lists for t in lst]
        e = encoder.encode(flat, convert_to_numpy=True, normalize_embeddings=True, batch_size=256, show_progress_bar=False)
        extra = np.full((n, cmax, keys.shape[1]), np.nan, dtype=np.float32)
        p = 0
        for i, lst in enumerate(lists):
            extra[i, :len(lst)] = e[p:p + len(lst)]
            p += len(lst)
        out[kind] = {"mean_available": float(np.mean([len(x) for x in lists]))}
        for qt in ("rewrite", "paraphrase"):
            sel = np.where((q_rec < n) & (q_type == qt))[0]
            rec = q_rec[sel]
            q = torch.from_numpy(queries[sel]).to(DEVICE)
            base = q @ k.T
            own = torch.from_numpy(rec).to(DEVICE)
            ex = torch.from_numpy(extra[rec]).to(DEVICE)
            exs = torch.einsum("qd,qcd->qc", q, ex)
            rows = []
            for c in COUNTS:
                ok = (~torch.isnan(exs[:, :c])).all(1) if c else torch.ones(len(rec), dtype=torch.bool, device=DEVICE)
                if not ok.any():
                    continue
                sims = torch.cat([base, exs[:, :c]], dim=1)[ok]
                own_s = sims.gather(1, own[ok][:, None])[:, 0]
                row = {"added": c, "queries": int(ok.sum()),
                       "own_is_nearest": float((sims.argmax(1) == own[ok]).float().mean()),
                       "mean_gap_to_added": float((own_s[:, None] - exs[ok][:, :c]).mean()) if c else None}
                vals, ind = torch.topk(sims, TOPK, dim=1)
                hit = ind == own[ok][:, None]
                for t in TAUS:
                    row[f"full_{t}"] = float(falls_back(sims, own[ok], t).float().mean())
                    row[f"top10_{t}"] = float((hit.any(1) & falls_back(vals, hit.float().argmax(1), t)).float().mean())
                rows.append(row)
            out[kind][qt] = rows
    return out


def main():
    result = {"rule": "fallback iff Z_o < 2a (net signed mass < 1/2)", "taus": TAUS, "topk": TOPK,
              "encoder": M.MINILM, "seeds": SEEDS, "store_sweep": {}}
    cf = None
    for ds, sizes in SIZES.items():
        records = load_counterfact(10 ** 9) if ds == "counterfact" else M.load_zsre()
        emb = M.embeddings(ds, records, M.MINILM)
        if ds == "counterfact":
            cf = (records, emb)
        rows = []
        for n in sizes:
            runs = [store_sweep(ds, emb, np.random.default_rng(s).permutation(len(records)), n) for s in SEEDS]
            row = {"N": n}
            for qt in ("rewrite", "paraphrase"):
                row[qt] = {key: {"mean": float(np.mean([r[qt][key] for r in runs])),
                                 "std": float(np.std([r[qt][key] for r in runs], ddof=1))} for key in runs[0][qt]}
            rows.append(row)
            for qt in ("rewrite", "paraphrase"):
                f = lambda m: "/".join(f"{100 * row[qt][f'{m}_{t}']['mean']:5.1f}" for t in TAUS)
                print(f"{ds:11s} N={n:5d} {qt:10s} top1 {100 * row[qt]['top1_recall']['mean']:.1f} | full {f('full')} | "
                      f"top10 {f('top10')} | coll full {f('collateral_full')} | coll top10 {f('collateral_top10')}", flush=True)
        result["store_sweep"][ds] = rows

    from sentence_transformers import SentenceTransformer
    result["local_density"] = local_density(cf[0], cf[1], SentenceTransformer(M.MINILM, device=DEVICE))
    for kind, d in result["local_density"].items():
        for qt in ("rewrite", "paraphrase"):
            for r in d[qt]:
                print(f"{kind:9s} {qt:10s} c={r['added']:2d} n={r['queries']} nearest {100 * r['own_is_nearest']:.1f} gap {r['mean_gap_to_added']} | full "
                      + "/".join(f"{100 * r[f'full_{t}']:5.1f}" for t in TAUS) + " | top10 "
                      + "/".join(f"{100 * r[f'top10_{t}']:5.1f}" for t in TAUS))
    os.makedirs(OUT_DIR, exist_ok=True)
    for path in ("results/anti_atom_density.json", os.path.join(OUT_DIR, "anti_atom_density.json")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
