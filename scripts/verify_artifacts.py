"""Validate the scope and schema of the committed RoAS result artifacts.

This is deliberately lightweight: it performs no model downloads and does not
claim to reproduce floating-point values. It protects against accidentally
publishing partial benchmark outputs after an exploratory run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path: str) -> dict[str, Any]:
    path = ROOT / relative_path
    if not path.is_file():
        raise AssertionError(f"Missing required artifact: {relative_path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def probability(value: float, name: str) -> None:
    require(0.0 <= value <= 1.0, f"{name} must be in [0, 1], found {value}")


def validate_calibration() -> None:
    artifact = load_json("results/counterfact_calibration_results.json")
    require(artifact["calibration_set_size"] == 500, "Calibration split must contain 500 records")
    require(artifact["test_set_size"] == 500, "Test split must contain 500 records")
    probability(artifact["calibration_auc"], "Calibration AUC")
    probability(artifact["test_auc"], "Test AUC")
    require(0.0 < artifact["optimal_threshold"] < 1.0, "Calibration threshold must be in (0, 1)")
    for name in ("fixed_0_60_results", "calibrated_results"):
        require(set(artifact[name]) == {"rewrite", "paraphrase", "neighborhood"}, f"{name} query groups are incomplete")


def validate_steering() -> None:
    artifact = load_json("results/decoupled_steering_results.json")
    require(artifact["num_records"] == 50, "Steering study must contain 50 records")
    require(artifact["calibrated_threshold"] == 0.55, "Steering threshold must match the reported calibration")
    for metric in ("rewrite_efficacy_score", "rewrite_argmax_accuracy", "paraphrase_score", "paraphrase_argmax_accuracy"):
        for system in ("base_gpt2", "steered_gpt2"):
            values = artifact[metric][system]
            probability(values["mean"], f"{metric}.{system}.mean")
            require(len(values["ci_95"]) == 2, f"{metric}.{system} must include a two-sided CI")


def validate_rank_one_baseline() -> None:
    artifact = load_json("results/counterfact_rome_results.json")
    require(artifact["num_records"] == 500, "Rank-one baseline must contain 500 records")
    require(artifact["covariance_corpus_texts"] == 1500, "Rank-one covariance corpus must contain 1,500 texts")
    for metric in ("efficacy_score", "canonical_argmax_accuracy", "paraphrase_score", "neighborhood_score"):
        probability(artifact[metric], metric)


def validate_grace_baseline() -> None:
    artifact = load_json("results/counterfact_grace_results.json")
    require("1.0" in artifact["sequential"] and "1.0" in artifact["reset"], "GRACE artifact must contain eps_init=1.0 runs")
    for protocol in ("sequential", "reset"):
        for run in artifact[protocol].values():
            require(run["num_records"] == 500, "GRACE runs must contain 500 records")
            for metric in ("efficacy_score", "paraphrase_score", "neighborhood_score",
                           "paraphrase_activation_rate", "neighborhood_false_activation_rate"):
                probability(run[metric], f"grace.{protocol}.{metric}")


def validate_routing() -> None:
    artifact = load_json("results/tri_space_seed_sweep.json")
    require(artifact["metadata"]["seeds"] == [40, 41, 42, 43, 44], "Routing seeds must match the reported five-seed sweep")
    aggregate = artifact["surface_matched_aggregate"]
    require(set(aggregate) == {"context", "corpus", "parameter"}, "Routing task families are incomplete")
    for family, metrics in aggregate.items():
        for metric in ("task_accuracy", "route_accuracy", "dedicated_space_ablated_accuracy"):
            probability(metrics[metric]["mean"], f"{family}.{metric}")


def validate_cancellation() -> None:
    artifact = load_json("results/signed_cancellation_stress_results.json")
    config = artifact["config"]
    require(config["trials"] == 50, "Signed-cancellation run must have 50 trials per condition")
    require(config["background_sizes"] == [10, 100, 1000], "Signed-cancellation background sizes do not match the manuscript")
    require(len(artifact["results"]) == 60, "Signed-cancellation artifact must contain 60 conditions")
    require(all(row["bound_coverage"] == 1.0 for row in artifact["results"]), "Signed-cancellation bound coverage failed")


def validate_manuscript_language() -> None:
    manuscript = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    require("do not call it ROME" in manuscript, "Manuscript must state that the rank-one baseline is not ROME")
    require("not an end-to-end comparison with RAG or with model editors" in manuscript, "Manuscript must state the GPT-2 study scope")
    require("not a probability measure" in manuscript, "Manuscript must distinguish signed from probability measures")
    require("GRACE" in manuscript and "counterfact_grace" not in manuscript, "Manuscript must report the GRACE comparison")


def optional(relative_path: str):
    """Revision artifacts are validated when present; their absence is reported, not fatal."""
    path = ROOT / relative_path
    if not path.is_file():
        print(f"[pending] {relative_path} not found; run the corresponding revision script.")
        return None
    return load_json(relative_path)


def validate_failure_analysis() -> None:
    artifact = optional("results/counterfact_failure_analysis.json")
    if artifact is None:
        return
    sub = artifact["submitted_keys"]
    for point in ("at_0.60", "at_theta_star"):
        for qtype in ("rewrite", "paraphrase", "neighborhood"):
            rates = {k: v for k, v in sub[point][qtype].items() if k != "count"}
            require(abs(sum(rates.values()) - 1.0) < 1e-9, f"{point}.{qtype} buckets must partition the queries")
    cert = artifact["query_side_certificate"]["coverage"]
    require(all(row["certificate_violations"] == 0 for row in cert.values()),
            "Query-side certificate must have zero violations")


def validate_abstention() -> None:
    artifact = optional("results/tri_space_abstention.json")
    if artifact is None:
        return
    require(artifact["seeds"] == [40, 41, 42, 43, 44], "Abstention study must use the five routing seeds")
    for family in ("context", "corpus", "parameter"):
        probability(artifact["aggregate"][family]["coverage"]["mean"], f"abstention.{family}.coverage")


def validate_unified_scorer() -> None:
    artifact = optional("results/counterfact_unified_gpt2.json")
    if artifact is None:
        return
    require(artifact["records"] == 500, "Unified scorer must cover the 500 evaluation records")
    for system in ("base", "read"):
        for metric in ("efficacy_score", "paraphrase_score", "neighborhood_score"):
            probability(artifact["systems"][system][metric], f"unified.{system}.{metric}")


def validate_revision3() -> None:
    density = load_json("results/anti_atom_density.json")
    require(set(density["store_sweep"]) == {"counterfact", "zsre"}, "Fallback sweep must cover both datasets")
    require(set(density["local_density"]) == {"competing", "similar", "restated"}, "Local-density study is incomplete")
    for name in ("counterfact", "zsre", "counterfact_bge", "zsre_bge"):
        sweep = load_json(f"results/{name}_margin_scaling.json")
        require(len(sweep["orderings"]) == 4, f"{name}: margin sweep must report four orderings")
    factorial = load_json("results/key_gate_factorial.json")
    require(len(factorial["cells"]) == 6, "Key/gate study must have three key spaces and two gates")
    margin = load_json("results/counterfact_unified_gpt2_margin.json")
    require(margin["gate"] == "margin" and margin["records"] == 500, "Table 6 margin column must cover 500 records")
    base = load_json("results/counterfact_unified_gpt2.json")["systems"]["base"]
    for metric in ("efficacy_score", "paraphrase_score", "neighborhood_score"):
        require(margin["systems"]["base"][metric] == base[metric], "Both Table 6 runs must share the unedited scores")
    load_json("results/certificate_utility.json")
    load_json("results/update_recency_sweep.json")


def main() -> None:
    validators = (
        validate_calibration,
        validate_steering,
        validate_rank_one_baseline,
        validate_grace_baseline,
        validate_routing,
        validate_cancellation,
        validate_manuscript_language,
        validate_failure_analysis,
        validate_abstention,
        validate_unified_scorer,
        validate_revision3,
    )
    for validator in validators:
        validator()
    print(f"Validated {len(validators)} manuscript and artifact invariants.")


if __name__ == "__main__":
    main()