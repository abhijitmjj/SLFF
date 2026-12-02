"""Controlled synthetic SNR transition experiment for hindsight-supervised sparse coding.

Implements the exact compact Bottleneck architecture, proximal sparse-coding refinement
solver, and matched teacher vs. direct AdamW training objective of `src/model_run.py` in
deterministic pure NumPy (with finite-difference-verified analytical gradients).

Sweeps true predictability R^2_true in {0.60, 0.35, 0.15, 0.05, 0.01, 0.002} across
multiple seeds to map the regime transition from genuine sparse-factor recovery (high SNR)
to noise injection and shrinkage dominance (commodity-like low SNR).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SNR_GRID: tuple[float, ...] = (0.60, 0.35, 0.15, 0.05, 0.01, 0.002)
DEFAULT_SEEDS: tuple[int, ...] = (11, 29, 47, 73, 101)


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters matching the compact SLFF architecture in src/model_run.py."""

    input_dim: int = 60
    width: int = 16
    latent: int = 16
    outputs: int = 3
    threshold: float = 0.06
    lam: float = 0.04
    mu: float = 0.1
    steps: int = 10
    beta: float = 1.0
    encoder_l1: float = 0.005
    lr: float = 0.004
    weight_decay: float = 1e-3
    grad_clip: float = 2.0
    batch_size: int = 128
    max_epochs: int = 40
    patience: int = 6
    use_context_bypass: bool = True


def softshrink(x: np.ndarray, lambd: float) -> np.ndarray:
    """Element-wise soft thresholding matching torch.nn.functional.softshrink."""
    return np.sign(x) * np.maximum(np.abs(x) - lambd, 0.0)


def init_params(cfg: ModelConfig, seed: int) -> dict[str, np.ndarray]:
    """PyTorch-equivalent Kaiming-uniform linear layer initialization."""
    rng = np.random.default_rng(seed)

    def linear(in_f: int, out_f: int, bias: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        bound = 1.0 / np.sqrt(in_f)
        w = rng.uniform(-bound, bound, size=(out_f, in_f)).astype(np.float64)
        b = rng.uniform(-bound, bound, size=(out_f,)).astype(np.float64) if bias else None
        return w, b

    c1_w, c1_b = linear(cfg.input_dim, cfg.width)
    c2_w, c2_b = linear(cfg.width, cfg.outputs)
    e1_w, e1_b = linear(cfg.input_dim, cfg.width)
    e2_w, e2_b = linear(cfg.width, cfg.latent)
    d_w, _ = linear(cfg.latent, cfg.outputs, bias=False)
    assert c1_b is not None and c2_b is not None and e1_b is not None and e2_b is not None
    return {
        "c1_w": c1_w,
        "c1_b": c1_b,
        "c2_w": c2_w,
        "c2_b": c2_b,
        "e1_w": e1_w,
        "e1_b": e1_b,
        "e2_w": e2_w,
        "e2_b": e2_b,
        "d_w": d_w,
    }


def forward_cache(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    threshold: float,
    use_context_bypass: bool = True,
) -> dict[str, np.ndarray]:
    """Forward pass returning intermediate activations for exact backprop."""
    c_pre = x @ params["c1_w"].T + params["c1_b"]
    c_act = np.tanh(c_pre)
    if use_context_bypass:
        h = c_act @ params["c2_w"].T + params["c2_b"]
    else:
        h = np.zeros((len(x), params["d_w"].shape[0]), dtype=np.float64)

    e_pre = x @ params["e1_w"].T + params["e1_b"]
    e_act = np.tanh(e_pre)
    e_lin = e_act @ params["e2_w"].T + params["e2_b"]
    z = softshrink(e_lin, threshold)
    code_out = z @ params["d_w"].T
    pred = h + code_out
    return {
        "x": x,
        "c_act": c_act,
        "h": h,
        "e_act": e_act,
        "e_lin": e_lin,
        "z": z,
        "code_out": code_out,
        "pred": pred,
    }


def refine_code(
    h: np.ndarray,
    encoded: np.ndarray,
    y: np.ndarray,
    d_w: np.ndarray,
    lam: float,
    mu: float,
    steps: int,
) -> np.ndarray:
    """Exact proximal gradient solver matching src/model_run.py::Bottleneck.refine.

    Minimizes E(z) = 0.5 ||y - h - D z||_2^2 + lam ||z||_1 + 0.5 mu ||z - encoded||_2^2
    with Frobenius-majorized step size alpha = 1 / (||D||_F^2 + mu).
    """
    alpha = 1.0 / (float(np.sum(d_w * d_w)) + mu)
    z = encoded.copy()
    for _ in range(steps):
        grad = (h + z @ d_w.T - y) @ d_w + mu * (z - encoded)
        z = softshrink(z - alpha * grad, alpha * lam)
    return z


def loss_and_grads(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    mode: str,
    cfg: ModelConfig,
    fixed_target: np.ndarray | None = None,
) -> tuple[float, dict[str, np.ndarray]]:
    """Exact loss and analytical gradients for 'direct' or 'teacher' mode.

    When `fixed_target` is supplied in 'teacher' mode, uses that detached target
    directly (enabling exact finite-difference gradient verification).
    """
    cache = forward_cache(params, x, cfg.threshold, cfg.use_context_bypass)
    h, z, e_lin = cache["h"], cache["z"], cache["e_lin"]
    n, out_dim = y.shape
    lat_dim = z.shape[1]

    if mode == "teacher":
        target = (
            refine_code(h, z, y, params["d_w"], cfg.lam, cfg.mu, cfg.steps)
            if fixed_target is None
            else fixed_target
        )
        recon = h + target @ params["d_w"].T
        diff_r = recon - y
        diff_z = z - target
        loss = (
            float(np.mean(diff_r * diff_r))
            + cfg.beta * float(np.mean(diff_z * diff_z))
            + cfg.encoder_l1 * float(np.mean(np.abs(z)))
        )
        d_recon = (2.0 / (n * out_dim)) * diff_r
        d_h = d_recon if cfg.use_context_bypass else np.zeros_like(h)
        d_dw = d_recon.T @ target
        d_z = (2.0 * cfg.beta / (n * lat_dim)) * diff_z + (cfg.encoder_l1 / (n * lat_dim)) * np.sign(z)
    elif mode == "direct":
        diff_p = cache["pred"] - y
        loss = float(np.mean(diff_p * diff_p)) + cfg.encoder_l1 * float(np.mean(np.abs(z)))
        d_pred = (2.0 / (n * out_dim)) * diff_p
        d_h = d_pred if cfg.use_context_bypass else np.zeros_like(h)
        d_dw = d_pred.T @ z
        d_z = d_pred @ params["d_w"] + (cfg.encoder_l1 / (n * lat_dim)) * np.sign(z)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Backprop through context MLP
    d_c2_w = d_h.T @ cache["c_act"]
    d_c2_b = d_h.sum(axis=0)
    d_c_act = d_h @ params["c2_w"]
    d_c_pre = d_c_act * (1.0 - cache["c_act"] ** 2)
    d_c1_w = d_c_pre.T @ x
    d_c1_b = d_c_pre.sum(axis=0)

    # Backprop through softshrink and encoder MLP
    d_e_lin = d_z * (np.abs(e_lin) > cfg.threshold).astype(np.float64)
    d_e2_w = d_e_lin.T @ cache["e_act"]
    d_e2_b = d_e_lin.sum(axis=0)
    d_e_act = d_e_lin @ params["e2_w"]
    d_e_pre = d_e_act * (1.0 - cache["e_act"] ** 2)
    d_e1_w = d_e_pre.T @ x
    d_e1_b = d_e_pre.sum(axis=0)

    grads = {
        "c1_w": d_c1_w,
        "c1_b": d_c1_b,
        "c2_w": d_c2_w,
        "c2_b": d_c2_b,
        "e1_w": d_e1_w,
        "e1_b": d_e1_b,
        "e2_w": d_e2_w,
        "e2_b": d_e2_b,
        "d_w": d_dw,
    }
    return loss, grads


def generate_sparse_factor_dgp(
    r2_true: float,
    seed: int,
    n_train: int = 1600,
    n_val: int = 400,
    n_test: int = 1000,
    input_dim: int = 24,
    n_true_factors: int = 4,
    outputs: int = 3,
) -> dict[str, np.ndarray]:
    """Generate a multi-horizon sparse latent-factor DGP with exact predictability R^2_true.

    True signal combines a linear baseline context h_true(x) (35% variance share) and
    4 sparse thresholded nonlinear latent factors z_true(x) (65% variance share), scaled so
    Var(signal) = R^2_true and Var(noise) = 1 - R^2_true per horizon (persistence MSE = 1.0).
    """
    rng = np.random.default_rng(seed + 7000)
    n_total = n_train + n_val + n_test

    # Mildly autocorrelated stationary inputs mimicking financial feature blocks
    phi = 0.35
    x = np.zeros((n_total, input_dim), dtype=np.float64)
    innov = rng.standard_normal((n_total, input_dim))
    scale_innov = np.sqrt(1.0 - phi * phi)
    x[0] = innov[0]
    for t in range(1, n_total):
        x[t] = phi * x[t - 1] + scale_innov * innov[t]

    # True sparse latent factors driven by distinct sparse combinations of inputs
    u_true = np.zeros((input_dim, n_true_factors), dtype=np.float64)
    for k in range(n_true_factors):
        cols = np.arange(k * 4, (k + 1) * 4)
        vec = rng.standard_normal(len(cols))
        u_true[cols, k] = vec / np.linalg.norm(vec)
    raw_z = np.tanh(x @ u_true)
    # Enforce genuine sparsity (~45% active coordinates per timestamp)
    z_true = softshrink(raw_z, 0.35)
    z_true = z_true / np.maximum(z_true.std(axis=0, keepdims=True), 1e-8)

    # Horizon-specific dictionary loadings + mild linear context component
    w_true = np.array(
        [
            [1.0, 0.6, 0.0, -0.4],
            [0.4, 0.9, 0.7, 0.0],
            [0.0, 0.3, 1.0, 0.8],
        ],
        dtype=np.float64,
    )
    if outputs != 3 or n_true_factors != 4:
        w_true = rng.standard_normal((outputs, n_true_factors))

    b_ctx = np.zeros((input_dim, outputs), dtype=np.float64)
    b_ctx[16:20, :] = rng.standard_normal((4, outputs)) / 2.0
    h_part = x @ b_ctx
    z_part = z_true @ w_true.T

    # Standardize components on full population distribution, then mix 35% context + 65% sparse factors
    h_std = h_part / np.maximum(h_part.std(axis=0, keepdims=True), 1e-8)
    z_std = z_part / np.maximum(z_part.std(axis=0, keepdims=True), 1e-8)
    signal = np.sqrt(0.35) * h_std + np.sqrt(0.65) * z_std
    signal = signal / np.maximum(signal.std(axis=0, keepdims=True), 1e-8)

    eps = rng.standard_normal((n_total, outputs))
    y = np.sqrt(r2_true) * signal + np.sqrt(1.0 - r2_true) * eps

    # Training-only input standardization (identical hygiene to empirical pipeline)
    x_tr = x[:n_train]
    mu_x = x_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-8)
    x_norm = np.clip((x - mu_x) / sd_x, -8.0, 8.0)

    s1 = slice(0, n_train)
    s2 = slice(n_train, n_train + n_val)
    s3 = slice(n_train + n_val, n_total)
    return {
        "x_train": x_norm[s1],
        "y_train": y[s1],
        "x_val": x_norm[s2],
        "y_val": y[s2],
        "x_test": x_norm[s3],
        "y_test": y[s3],
        "z_true_test": z_true[s3],
        "signal_test": np.sqrt(r2_true) * signal[s3],
    }


def train_model(
    mode: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: ModelConfig,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Train matched 'direct' or 'teacher' compact network with AdamW & validation early stopping."""
    params = init_params(cfg, seed)
    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    rng = np.random.default_rng(seed + 100)

    best_val = float("inf")
    best_epoch = 0
    best_params = {k: v.copy() for k, v in params.items()}
    step = 0
    n = len(x_train)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(1, cfg.max_epochs + 1):
        perm = rng.permutation(n)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            _, grads = loss_and_grads(params, x_train[idx], y_train[idx], mode, cfg)
            # Global L2 gradient clipping
            sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
            gnorm = np.sqrt(sq_norm)
            if gnorm > cfg.grad_clip:
                scale = cfg.grad_clip / (gnorm + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}
            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for k, p in params.items():
                g = grads[k]
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                # Decoupled weight decay (AdamW)
                p *= 1.0 - cfg.lr * cfg.weight_decay
                p -= cfg.lr * (m_state[k] / bc1) / (np.sqrt(v_state[k] / bc2) + eps)

        val_pred = forward_cache(params, x_val, cfg.threshold, cfg.use_context_bypass)["pred"]
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        if val_mse < best_val - 1e-7:
            best_val = val_mse
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in params.items()}
        if epoch - best_epoch >= cfg.patience:
            break

    return best_params, {"best_epoch": float(best_epoch), "val_mse": best_val}


def matched_factor_recovery(z_true: np.ndarray, z_hat: np.ndarray) -> float:
    """Mean absolute Pearson correlation after optimal one-to-one Hungarian matching."""
    k_true = z_true.shape[1]
    k_hat = z_hat.shape[1]
    corr_mat = np.zeros((k_true, k_hat), dtype=np.float64)
    for i in range(k_true):
        si = z_true[:, i].std()
        if si < 1e-12:
            continue
        for j in range(k_hat):
            sj = z_hat[:, j].std()
            if sj < 1e-12:
                continue
            corr_mat[i, j] = abs(float(np.corrcoef(z_true[:, i], z_hat[:, j])[0, 1]))
    rr, cc = linear_sum_assignment(-corr_mat)
    return float(np.mean(corr_mat[rr, cc]))


def evaluate_snr_cell(
    r2_true: float,
    seed: int,
    cfg: ModelConfig,
) -> dict[str, float]:
    """Run one matched (teacher, direct) synthetic experiment at a given R^2_true and seed."""
    data = generate_sparse_factor_dgp(r2_true=r2_true, seed=seed, input_dim=cfg.input_dim, outputs=cfg.outputs)
    p_dir, info_dir = train_model("direct", data["x_train"], data["y_train"], data["x_val"], data["y_val"], cfg, seed)
    p_tea, info_tea = train_model("teacher", data["x_train"], data["y_train"], data["x_val"], data["y_val"], cfg, seed)

    y_te = data["y_test"]
    y_va = data["y_val"]
    c_dir_te = forward_cache(p_dir, data["x_test"], cfg.threshold, cfg.use_context_bypass)
    c_tea_te = forward_cache(p_tea, data["x_test"], cfg.threshold, cfg.use_context_bypass)
    c_dir_va = forward_cache(p_dir, data["x_val"], cfg.threshold, cfg.use_context_bypass)
    c_tea_va = forward_cache(p_tea, data["x_val"], cfg.threshold, cfg.use_context_bypass)

    # Oracle hindsight refinement on test set for teacher
    z_ref_te = refine_code(c_tea_te["h"], c_tea_te["z"], y_te, p_tea["d_w"], cfg.lam, cfg.mu, cfg.steps)
    oracle_pred = c_tea_te["h"] + z_ref_te @ p_tea["d_w"].T

    rmse_persist = float(np.sqrt(np.mean(y_te**2)))
    rmse_bayes = float(np.sqrt(np.mean((y_te - data["signal_test"]) ** 2)))
    rmse_dir = float(np.sqrt(np.mean((c_dir_te["pred"] - y_te) ** 2)))
    rmse_tea = float(np.sqrt(np.mean((c_tea_te["pred"] - y_te) ** 2)))
    rmse_tea_zero = float(np.sqrt(np.mean((c_tea_te["h"] - y_te) ** 2)))
    rmse_dir_zero = float(np.sqrt(np.mean((c_dir_te["h"] - y_te) ** 2)))
    rmse_oracle = float(np.sqrt(np.mean((oracle_pred - y_te) ** 2)))

    # Encoder-teacher alignment R^2 on test set (identical definition to src/evaluate.py)
    sse_align = float(np.sum((c_tea_te["z"] - z_ref_te) ** 2))
    sst_align = float(np.sum((z_ref_te - z_ref_te.mean(axis=0, keepdims=True)) ** 2))
    r2_align = 1.0 - sse_align / sst_align if sst_align > 1e-12 else float("nan")

    # Optimal validation shrinkage weights clipped to [0, 1]
    def val_shrink(f_va: np.ndarray, f_te: np.ndarray) -> tuple[float, float]:
        denom = float(np.mean(f_va * f_va))
        w = float(np.clip(np.mean(y_va * f_va) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
        r = float(np.sqrt(np.mean((w * f_te - y_te) ** 2)))
        return w, r

    w_tea, rmse_tea_shrunk = val_shrink(c_tea_va["pred"], c_tea_te["pred"])
    w_dir, rmse_dir_shrunk = val_shrink(c_dir_va["pred"], c_dir_te["pred"])

    rms_tea = float(np.sqrt(np.mean(c_tea_te["pred"] ** 2)))
    rms_dir = float(np.sqrt(np.mean(c_dir_te["pred"] ** 2)))
    rms_code = float(np.sqrt(np.mean(c_tea_te["code_out"] ** 2)))

    p_init = init_params(cfg, seed)
    c_init_te = forward_cache(p_init, data["x_test"], cfg.threshold, cfg.use_context_bypass)
    return {
        "architecture": "full_bypass" if cfg.use_context_bypass else "pure_bottleneck",
        "r2_true": float(r2_true),
        "seed": float(seed),
        "rmse_persistence": rmse_persist,
        "rmse_bayes_oracle": rmse_bayes,
        "rmse_direct": rmse_dir,
        "rmse_teacher": rmse_tea,
        "rmse_teacher_zero_code": rmse_tea_zero,
        "rmse_direct_zero_code": rmse_dir_zero,
        "rmse_hindsight_oracle": rmse_oracle,
        "teacher_vs_direct_gain_pct": 100.0 * (1.0 - rmse_tea / rmse_dir),
        "teacher_vs_persist_gain_pct": 100.0 * (1.0 - rmse_tea / rmse_persist),
        "direct_vs_persist_gain_pct": 100.0 * (1.0 - rmse_dir / rmse_persist),
        "code_contribution_gain_pct": 100.0 * (1.0 - rmse_tea / rmse_tea_zero),
        "direct_code_contribution_gain_pct": 100.0 * (1.0 - rmse_dir / rmse_dir_zero),
        "hindsight_recon_gain_pct": 100.0 * (1.0 - rmse_oracle / rmse_tea),
        "r2_encoder_teacher_align": r2_align,
        "factor_recovery_teacher": matched_factor_recovery(data["z_true_test"], c_tea_te["z"]),
        "factor_recovery_direct": matched_factor_recovery(data["z_true_test"], c_dir_te["z"]),
        "factor_recovery_init_floor": matched_factor_recovery(data["z_true_test"], c_init_te["z"]),
        "active_coords_teacher": float((np.abs(c_tea_te["z"]) > 1e-3).sum(axis=1).mean()),
        "val_shrink_weight_teacher": w_tea,
        "val_shrink_weight_direct": w_dir,
        "shrunk_teacher_vs_direct_gain_pct": 100.0 * (1.0 - rmse_tea_shrunk / rmse_dir_shrunk),
        "rms_ratio_teacher_over_direct": rms_tea / max(rms_dir, 1e-12),
        "rms_code_over_actual": rms_code / max(rmse_persist, 1e-12),
        "best_epoch_teacher": info_tea["best_epoch"],
        "best_epoch_direct": info_dir["best_epoch"],
    }


def run_snr_experiment(
    out_dir: Path,
    snr_grid: Sequence[float] = SNR_GRID,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    cfg: ModelConfig | None = None,
) -> dict[str, Path]:
    """Run full synthetic SNR sweep across both architectures, all SNR levels, and seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = cfg or ModelConfig()
    configs = [
        ModelConfig(**{**base_cfg.__dict__, "use_context_bypass": True}),
        ModelConfig(**{**base_cfg.__dict__, "use_context_bypass": False}),
    ]
    rows = [
        evaluate_snr_cell(r2, seed, arch_cfg)
        for arch_cfg in configs
        for r2 in snr_grid
        for seed in seeds
    ]
    detail = pd.DataFrame(rows)

    metric_cols = [c for c in detail.columns if c not in ("architecture", "r2_true", "seed")]
    agg = detail.groupby(["architecture", "r2_true"], as_index=False)[metric_cols].agg(["mean", "std"])
    flat_cols = ["architecture", "r2_true"] + [f"{c}_{stat}" for c, stat in agg.columns[2:]]
    summary = (
        pd.DataFrame(agg.to_numpy(), columns=flat_cols)
        .sort_values(["architecture", "r2_true"], ascending=[True, False])
        .reset_index(drop=True)
    )
    for col in flat_cols[1:]:
        summary[col] = pd.to_numeric(summary[col])

    detail_path = out_dir / "snr_transition_by_seed.csv"
    summary_path = out_dir / "snr_transition_summary.csv"
    json_path = out_dir / "snr_transition_summary.json"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    keep_cols = [
        "architecture",
        "r2_true",
        "teacher_vs_persist_gain_pct_mean",
        "teacher_vs_direct_gain_pct_mean",
        "code_contribution_gain_pct_mean",
        "hindsight_recon_gain_pct_mean",
        "r2_encoder_teacher_align_mean",
        "factor_recovery_teacher_mean",
        "factor_recovery_init_floor_mean",
        "val_shrink_weight_teacher_mean",
        "rms_ratio_teacher_over_direct_mean",
    ]
    payload = {
        "snr_grid": list(snr_grid),
        "seeds": list(seeds),
        "config": base_cfg.__dict__,
        "summary_by_snr": summary[keep_cols].to_dict("records"),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    return {"detail": detail_path, "summary": summary_path, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication/studies/audit_upgrades"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()
    paths = run_snr_experiment(args.out.resolve(), seeds=args.seeds)
    df = pd.read_csv(paths["summary"])
    cols = [
        "architecture",
        "r2_true",
        "teacher_vs_persist_gain_pct_mean",
        "teacher_vs_direct_gain_pct_mean",
        "code_contribution_gain_pct_mean",
        "hindsight_recon_gain_pct_mean",
        "r2_encoder_teacher_align_mean",
        "factor_recovery_teacher_mean",
        "val_shrink_weight_teacher_mean",
        "rms_ratio_teacher_over_direct_mean",
    ]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
