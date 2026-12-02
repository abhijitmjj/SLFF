"""Unit tests for slff.snr_experiment and verification of generated PDF figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from slff.snr_experiment import (
    ModelConfig,
    forward_cache,
    generate_sparse_factor_dgp,
    init_params,
    loss_and_grads,
    refine_code,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / "replication" / "studies" / "audit_upgrades"
FIG_DIR = REPO_ROOT / "paper" / "figures"


def _finite_diff_check(mode: str, use_bypass: bool) -> None:
    cfg = ModelConfig(input_dim=8, width=6, latent=5, outputs=3, use_context_bypass=use_bypass)
    params = init_params(cfg, seed=17)
    rng = np.random.default_rng(19)
    x = rng.standard_normal((12, cfg.input_dim))
    y = rng.standard_normal((12, cfg.outputs))

    fixed_target = None
    if mode == "teacher":
        cache = forward_cache(params, x, cfg.threshold, use_bypass)
        fixed_target = refine_code(cache["h"], cache["z"], y, params["d_w"], cfg.lam, cfg.mu, cfg.steps)

    _, grads = loss_and_grads(params, x, y, mode, cfg, fixed_target=fixed_target)
    eps = 1e-6
    for name, arr in params.items():
        if not use_bypass and name.startswith("c"):
            assert np.allclose(grads[name], 0.0)
            continue
        flat = arr.ravel()
        g_flat = grads[name].ravel()
        # Check up to 10 deterministic entries per tensor (avoid softshrink kink at exact threshold)
        for idx in range(min(len(flat), 10)):
            orig = flat[idx]
            flat[idx] = orig + eps
            l_plus, _ = loss_and_grads(params, x, y, mode, cfg, fixed_target=fixed_target)
            flat[idx] = orig - eps
            l_minus, _ = loss_and_grads(params, x, y, mode, cfg, fixed_target=fixed_target)
            flat[idx] = orig
            num_g = (l_plus - l_minus) / (2.0 * eps)
            assert np.isclose(g_flat[idx], num_g, rtol=1e-4, atol=1e-6), (
                f"Grad mismatch in {mode}/{name}[{idx}]: analytic={g_flat[idx]}, num={num_g}"
            )


def test_analytical_gradients_match_finite_differences() -> None:
    for mode in ("direct", "teacher"):
        for bypass in (True, False):
            _finite_diff_check(mode, bypass)


def test_proximal_refinement_monotonic_energy_descent() -> None:
    cfg = ModelConfig(input_dim=12, width=8, latent=8, outputs=3)
    params = init_params(cfg, seed=5)
    rng = np.random.default_rng(6)
    x = rng.standard_normal((20, cfg.input_dim))
    y = rng.standard_normal((20, cfg.outputs))
    cache = forward_cache(params, x, cfg.threshold, True)
    h, enc, d_w = cache["h"], cache["z"], params["d_w"]

    def energy(z: np.ndarray) -> np.ndarray:
        res = h + z @ d_w.T - y
        return 0.5 * np.sum(res**2, axis=1) + cfg.lam * np.sum(np.abs(z), axis=1) + 0.5 * cfg.mu * np.sum((z - enc) ** 2, axis=1)

    prev = energy(enc)
    for k in range(1, 11):
        zk = refine_code(h, enc, y, d_w, cfg.lam, cfg.mu, k)
        cur = energy(zk)
        assert (cur <= prev + 1e-10).all()
        prev = cur


def test_dgp_predictability_calibration() -> None:
    dgp = generate_sparse_factor_dgp(r2_true=0.35, seed=11, n_train=4000, n_val=500, n_test=4000, input_dim=60)
    y = dgp["y_test"]
    sig = dgp["signal_test"]
    emp_r2 = 1.0 - np.mean((y - sig) ** 2) / np.mean(y**2)
    assert abs(emp_r2 - 0.35) < 0.04


def test_snr_transition_outputs_and_figures_exist() -> None:
    df = pd.read_csv(AUDIT_DIR / "snr_transition_summary.csv")
    pb = df[df["architecture"] == "pure_bottleneck"].set_index("r2_true")
    # High SNR shows strong alignment and factor recovery; commodity SNR collapses
    assert pb.loc[0.60, "r2_encoder_teacher_align_mean"] > 0.50
    assert pb.loc[0.002, "r2_encoder_teacher_align_mean"] < 0.08
    assert pb.loc[0.60, "teacher_vs_direct_gain_pct_mean"] > 0.0
    assert pb.loc[0.002, "teacher_vs_direct_gain_pct_mean"] < 0.0

    for name in ("snr_transition.pdf", "ridge_penalty_audit.pdf", "econometric_inference_summary.pdf"):
        pdf = FIG_DIR / name
        assert pdf.is_file(), f"Missing generated figure: {pdf}"
        assert pdf.stat().st_size > 5000
        assert pdf.read_bytes()[:4] == b"%PDF"
