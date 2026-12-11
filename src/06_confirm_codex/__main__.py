"""Run the independent estimators, then compare their results with T21--T32.

Usage: python -m src.06_confirm_codex
The comparison happens only after all independent estimates have been calculated.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

from . import common, compare, firm, price


def _git_blob(spec: str) -> bytes:
    return subprocess.check_output(["git", "show", spec], cwd=common.ROOT)


def main() -> None:
    hashes = common.verify_inputs()  # Any mismatch stops before loading outcomes.
    for commit in ("17dff1c", "b43ddd5"):
        subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                       cwd=common.ROOT, check=True)
    signals = common.trust_dates()
    p = price.run(signals=signals)
    f = firm.run(signals=signals)
    common.verify_inputs()  # Also catch an input change during execution.
    price.save(p)
    verdicts = compare.decide(p, f)
    comparison, summary = compare.build(p, f, verdicts)
    target = compare.save(comparison, verdicts)
    manifest = {
        "specifications": {
            "research_design.md": hashlib.sha256((common.ROOT / "docs/research_design.md").read_bytes()).hexdigest(),
            "17dff1c:docs/hypotheses_H4plus.md": hashlib.sha256(_git_blob("17dff1c:docs/hypotheses_H4plus.md")).hexdigest(),
            "b43ddd5:logs/deviations.md": hashlib.sha256(_git_blob("b43ddd5:logs/deviations.md")).hexdigest(),
        },
        "verified_confirmation_files": hashes,
        "trust_signal_user_exception": "H3 only: inputs/trust_signals.csv explicitly authorized in this chat",
        "trust_signal_sha256": hashlib.sha256((common.ROOT / "inputs/trust_signals.csv").read_bytes()).hexdigest(),
        "attention_sd_ddof": 1, "attention_discovery_sd": common.attention_scales(),
        "event_and_log_assets_sd_ddof": 1,
        "price_covariance": {"estimator": "PanelOLS", "entity_effects": True,
                             "cluster_entity": True, "cluster_time": True,
                             "debiased": True, "auto_df": True, "count_effects": True, "group_debias": False},
        "price_contrast_df": "min(entity_count,date_count)-1, also used for supplementary lag contrasts",
        "firm_covariance": {"date_cluster": True, "use_correction": True, "df_correction": True, "use_t": False},
        "permutation": {"iterations": 500, "seed": 42, "rng": "numpy.default_rng",
                        "universe": "eligible regression dates", "statistic": "absolute coefficient",
                        "p_formula": "(exceedances+1)/(500+1)", "used_for_verdicts": False},
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "scipy", "statsmodels", "linearmodels")},
        "comparison": summary,
    }
    common.OUT.mkdir(parents=True, exist_ok=True)
    (common.OUT / "replication_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"comparison_file": str(target), **summary}, ensure_ascii=True))
    print(verdicts.to_json(orient="records", force_ascii=True))


if __name__ == "__main__":
    main()
