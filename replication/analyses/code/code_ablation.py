"""Reliance on an issued latent code: paired zero-code and refitted history-only controls.

Run: python code_ablation.py --root PATH_TO_REPLICATION --out OUTPUT_DIRECTORY
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def train_history(core, x, y, train, validation, settings, seed):
    # Loading the same initialization gives the context identical starting weights.
    torch.manual_seed(seed)
    model = core.Bottleneck(x.shape[1], x.shape[2], settings.patch, settings.latent,
                            y.shape[1], settings.width).context
    blocks = x.reshape(len(x), x.shape[1] // settings.patch, settings.patch, x.shape[2])
    summary = torch.cat((blocks.mean(2), blocks[:, :, -1, :]), dim=-1).flatten(1)
    x_train, y_train = summary[train], y[train]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=1e-3)
    generator = torch.Generator().manual_seed(seed + 100)
    best, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, settings.epochs + 1):
        model.train()
        for batch in torch.randperm(len(x_train), generator=generator).split(settings.batch):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x_train[batch]), y_train[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = F.mse_loss(model(summary[validation]), y[validation]).item()
        if score < best - 1e-7:
            best, best_epoch = score, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(state)
    return model, summary, dict(epoch=best_epoch, val_normalized_mse=best,
                                parameters=sum(p.numel() for p in model.parameters()))


def dated_results(root, out, core):
    records, fits = [], []
    for period, folder in (("historical", "output"), ("later", "output_2026")):
        path = root / folder
        source = pd.read_csv(path / "predictions.csv", parse_dates=["date"])
        saved = source.loc[source.model.isin(["slff", "direct_sparse"])]
        config = json.loads((path / "model_config.json").read_text())["assets"]
        for asset, values in config.items():
            settings = SimpleNamespace(**values)
            prices = core.panel(root / "data" / Path(settings.prices).name)
            features = core.panel(root / "data" / Path(settings.features).name)
            data = core.dataset(prices, features, asset, settings.window, settings.horizons,
                                settings.vol_window)
            y = torch.from_numpy(data["ys"])
            for fold in settings.years:
                train, valid, test = core.split_masks(data, fold, settings.train_years)
                if settings.test_start:
                    test &= data["dates"] >= pd.Timestamp(settings.test_start)
                if settings.test_end:
                    test &= data["ends"][:, -1] <= np.datetime64(settings.test_end)
                x, _ = core.standardize(data["x"], train)
                scales = data["scales"][test]
                dates = data["dates"][test]
                for seed in settings.seeds:
                    meta = dict(period=period, asset=asset, fold=fold, seed=seed)
                    m, patches, info = train_history(core, x, y, train, valid, settings, seed)
                    fits.append({**meta, "model": "retrained_h", **info})
                    with torch.no_grad():
                        retrained = m(patches[test]).numpy() * scales
                    prediction = pd.DataFrame({
                        **meta, "date": np.repeat(dates, len(settings.horizons)),
                        "target_date": data["ends"][test].ravel(),
                        "horizon": np.tile(settings.horizons, len(dates)),
                        "actual": data["y"][test].ravel(),
                        "scale": scales.ravel(), "retrained_h": retrained.ravel()
                    })
                    for kind in ("slff", "direct_sparse"):
                        model, info = core.train_network(kind, x, y, train, valid, settings, seed)
                        model.eval()
                        with torch.no_grad():
                            h, z = model.encode(x[test])
                            c = model.dictionary(z)
                            full = (h + c).numpy() * scales
                            frozen = h.numpy() * scales
                            increment = c.numpy() * scales
                        ref = saved[(saved.asset == asset) & (saved.fold == fold) &
                                    (saved.seed == seed) & (saved.model == kind)]
                        expected = ref.pivot(index="date", columns="horizon", values="prediction")
                        expected = expected.loc[dates, settings.horizons].to_numpy()
                        error = np.max(np.abs(full - expected))
                        np.testing.assert_allclose(full, expected, rtol=1e-8, atol=1e-10)
                        np.testing.assert_allclose(full - frozen, increment,
                                                   rtol=7e-4, atol=5e-5)
                        fits.append({**meta, "model": kind, **info, "max_refit_error": error})
                        prediction[kind] = full.ravel()
                        prediction[kind + "_zero"] = frozen.ravel()
                    records.append(prediction)
                print(period, asset, fold, flush=True)
    frame = pd.concat(records, ignore_index=True)
    frame.to_csv(out / "code_predictions.csv.gz", index=False)
    pd.DataFrame(fits).to_csv(out / "code_fits.csv", index=False)
    return frame


def calculate(frame, root, out, draws):
    from evaluate import block_samples, holm, stable_rng, split_blocks, load_calendar
    comparisons, decompositions = [], []
    for (period, asset, horizon), sample in frame.groupby(["period", "asset", "horizon"]):
        losses = sample[["fold", "date"]].copy()
        for column in ["slff", "slff_zero", "direct_sparse", "direct_sparse_zero", "retrained_h"]:
            losses[column] = (sample.actual - sample[column]) ** 2
        losses["persistence"] = sample.actual ** 2
        daily = losses.groupby(["fold", "date"], sort=True).mean()
        dates = daily.index.to_frame(index=False)
        calendar_path = "prices.csv" if period == "historical" else "prices_to_2026_10.csv"
        calendar = load_calendar(root / "data" / calendar_path)[asset]
        segments = split_blocks(dates.date, dates.fold, calendar.get_indexer(dates.date))
        boot = block_samples(daily.to_numpy(), segments, max(20, horizon), draws,
                             stable_rng(("code", period, asset, horizon))) / len(daily)
        boot = pd.DataFrame(boot, columns=daily.columns)
        means = daily.mean()
        for model in ["slff", "direct_sparse"]:
            full, zero = sample[model], sample[model + "_zero"]
            c = full - zero
            correction = 2 * np.mean((sample.actual - zero) * c)
            penalty = np.mean(c ** 2)
            improvement = means[model + "_zero"] - means[model]
            np.testing.assert_allclose(correction - penalty, improvement, rtol=1e-10, atol=1e-10)
            decompositions.append(dict(period=period, asset=asset, horizon=horizon, model=model,
                origins=len(daily), rmse_full=np.sqrt(means[model]),
                rmse_zero=np.sqrt(means[model + "_zero"]), rmse_retrained=np.sqrt(means.retrained_h),
                rms_code=np.sqrt(penalty), rms_actual=np.sqrt(means.persistence),
                rms_code_over_actual=np.sqrt(penalty / means.persistence),
                twice_residual_crossmoment=correction, code_second_moment=penalty,
                delta_mse=improvement,
                residual_code_corr=np.corrcoef(sample.actual - zero, c)[0, 1]))
            for baseline in [model + "_zero", "retrained_h"]:
                observed = means[baseline] - means[model]
                diffs = boot[baseline] - boot[model]
                gain = 100 * (1 - np.sqrt(boot[model] / boot[baseline]))
                ci = np.quantile(gain, [0.025, 0.975])
                comparisons.append(dict(period=period, asset=asset, horizon=horizon,
                    model=model, reference="zero" if baseline.endswith("_zero") else "retrained_h",
                    days=len(daily), folds=dates.fold.nunique(), segments=len(segments),
                    gain_pct=100*(1 - np.sqrt(means[model] / means[baseline])),
                    gain_ci_lower=ci[0], gain_ci_upper=ci[1],
                    p=(1 + np.count_nonzero(np.abs(diffs - observed) >= abs(observed))) / (draws + 1),
                    draws=draws))
    compared = pd.DataFrame(comparisons)
    compared["p_holm"] = compared.groupby(["period", "model", "reference"]).p.transform(holm)
    separated = pd.DataFrame(decompositions)
    compared.to_csv(out / "code_comparisons.csv", index=False)
    separated.to_csv(out / "code_decomposition.csv", index=False)
    return separated, compared


def render(separated, compared, out):
    lines = [r'\begin{table}[tbp]\centering\small',
             r'\caption{Effect of the issued code in the compact teacher-trained model. Three RMSE columns show native price units in the historical folds. $G_0$ is the percentage reduction in RMSE of the full forecast relative to fixing its code at zero. $G_R$ uses the independently fitted history-only network as the reference. Each number uses seed losses averaged on the same dates. The later period has 152 origins per market.}',
             r'\label{tab:code-zero}\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{lrrrrrrrr}\toprule',
             r' & & \multicolumn{5}{c}{Historical folds} & \multicolumn{2}{c}{Later period} \\',
             r'\cmidrule(lr){3-7}\cmidrule(lr){8-9}',
             r'Market & $q$ & Full & Zero & Refitted & $G_0$ (\%) & $G_R$ (\%) & $G_0$ (\%) & $G_R$ (\%) \\ \midrule']
    summary = separated.query("model == 'slff'").set_index(["period", "asset", "horizon"])
    effects = compared.query("model == 'slff'").set_index(["period", "asset", "horizon", "reference"])
    for asset in ("copper", "wti", "gold"):
        for q in (1, 5, 22):
            row = summary.loc["historical", asset, q]
            precision = 4 if asset == "copper" else 2
            numbers = [f"{row[key]:.{precision}f}" for key in ("rmse_full", "rmse_zero", "rmse_retrained")]
            numbers.extend(f"{effects.loc[(p, asset, q, b), 'gain_pct']:+.2f}"
                           for p in ("historical", "later") for b in ("zero", "retrained_h"))
            market = ("WTI" if asset == "wti" else asset.capitalize()) if q == 1 else ""
            lines.append(" & ".join([market, str(q)] + numbers) + r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (out / "code_table.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=49999)
    parser.add_argument("--score-only", action="store_true")
    a = parser.parse_args()
    a.root, a.out = a.root.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.root / "src"))
    import model_run as core
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.score_only:
        frame = pd.read_csv(a.out / "code_predictions.csv.gz", parse_dates=["date", "target_date"])
    else:
        frame = dated_results(a.root, a.out, core)
    summary, compared = calculate(frame, a.root, a.out, a.draws)
    render(summary, compared, a.out)


if __name__ == "__main__":
    main()
