"""CLI script to train, benchmark, and visualize rainfall prediction models."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from rainfall_prediction import RainfallDataProcessor
from rainfall_prediction.models import SUPPORTED_MODELS

DEFAULT_MODEL_KWARGS: dict[str, dict] = {
    "cnn_lstm": {
        "lookback": 8,
        "cnn_channels": 16,
        "kernel_size": 3,
        "lstm_hidden": 16,
        "dense_hidden": 8,
        "lr": 0.015,
        "epochs": 25,
        "seed": 0,
    },
    "cnn_xgb": {
        "lookback": 8,
        "cnn_channels": 16,
        "kernel_size": 3,
        "latent_dim": 8,
        "cnn_epochs": 20,
        "cnn_lr": 0.015,
        "n_estimators": 60,
        "max_depth": 3,
        "learning_rate": 0.05,
        "seed": 0,
    },
}


def train_and_evaluate_season(
    season: str,
    models_to_run: list[str],
    data_dir: Path,
    results_dir: Path,
    split_year: int = 2010,
    lookback: int = 8,
    map_year: int = 2015,
    n_jobs: int = 6,
) -> dict[str, xr.Dataset]:
    """Train requested models for one season, save NetCDF/CSV metrics, and plot figures."""
    data_path = data_dir / "processed" / f"{season}.nc"
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")

    metrics_dir = results_dir / "metrics"
    fig_dir = results_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with xr.open_dataset(data_path) as data:
        dp = RainfallDataProcessor(data)
        x_train, y_train, x_test, y_test = dp.train_test_split(
            split_year=split_year, lookback=lookback
        )

        results: dict[str, xr.Dataset] = {}
        for name in models_to_run:
            t0 = time.time()
            kw = DEFAULT_MODEL_KWARGS.get(name, {})
            res = dp.train_test_model(
                name, x_train, y_train, x_test, y_test, n_jobs=n_jobs, **kw
            )
            cache_file = results_dir / f"{season}_{name.upper()}.nc"
            res.to_netcdf(cache_file)
            results[name.upper()] = res
            print(
                f"{name.upper()} ({season}) [{time.time() - t0:.1f}s] -> "
                f"MAE: {float(res['MAE'].mean()):.2f}%, "
                f"MAE_MM: {float(res['MAE_MM'].mean()):.1f}mm"
            )

        results["Climatology"] = dp.train_test_climatology(y_train, y_test)

    summary_rows = [
        {
            "Model": model_name,
            "MAE (%)": float(res["MAE"].mean()),
            "RMSE (%)": float(res["RMSE"].mean()),
            "MAE (mm)": float(res["MAE_MM"].mean()),
            "RMSE (mm)": float(res["RMSE_MM"].mean()),
        }
        for model_name, res in results.items()
    ]
    df_summary = pd.DataFrame(summary_rows).sort_values("MAE (mm)")
    df_summary.to_csv(metrics_dir / f"{season}_comparison_summary.csv", index=False)
    print(f"\n=== {season} Summary ===\n{df_summary.to_string(index=False)}")

    _generate_figures(season, y_test, results, df_summary, fig_dir, map_year)
    return results


def _generate_figures(
    season: str,
    y_test: xr.DataArray,
    results: dict[str, xr.Dataset],
    df_summary: pd.DataFrame,
    fig_dir: Path,
    map_year: int,
) -> None:
    test_years = y_test.year.values
    obs_mean = y_test.mean(dim=("latitude", "longitude"))

    # 1. Temporal comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_years, obs_mean.values, "k-o", lw=2.5, label="Observed", zorder=5)
    for name, res in results.items():
        pred_mean = res["PREDICTIONS"].mean(dim=("latitude", "longitude"))
        ax.plot(test_years, pred_mean.values, marker="s", ms=5, label=name)
    ax.set_title(f"{season} Spatial Mean Rainfall: Observed vs Models")
    ax.set_xlabel("Year")
    ax.set_ylabel("Seasonal Rainfall (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{season}_temporal_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Error bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_summary))
    width = 0.35
    ax.bar(x - width / 2, df_summary["MAE (mm)"], width, label="MAE (mm)")
    ax.bar(x + width / 2, df_summary["RMSE (mm)"], width, label="RMSE (mm)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_summary["Model"], rotation=30, ha="right")
    ax.set_ylabel("Error (mm)")
    ax.set_title(f"Model Error Comparison ({season})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{season}_model_metrics_bar.png", dpi=200)
    plt.close(fig)

    # 3. Spatial MAE maps (for up to 2 non-climatology models)
    plot_models = [m for m in results if m != "Climatology"][:2]
    if plot_models:
        fig, axes = plt.subplots(
            1, len(plot_models), figsize=(6 * len(plot_models), 6), sharey=True, squeeze=False
        )
        mae_vmax = 600 if season == "JJAS" else 300
        last_im = None
        for ax, name in zip(axes[0], plot_models, strict=True):
            last_im = results[name]["MAE_MM"].plot(
                ax=ax,
                x="longitude",
                y="latitude",
                vmin=0,
                vmax=mae_vmax,
                cmap="plasma",
                add_colorbar=False,
            )
            ax.set_title(f"{name} MAE (mm)")
        if last_im is not None:
            cbar = fig.colorbar(
                last_im, ax=axes[0], orientation="horizontal", fraction=0.06, pad=0.15
            )
            cbar.set_label("Mean Absolute Error (mm)")
        fig.suptitle(f"Spatial MAE (mm) ({season})")
        fig.savefig(fig_dir / f"{season}_spatial_mae_maps.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate rainfall prediction models.")
    parser.add_argument("--seasons", nargs="+", default=["JJAS", "OND"], choices=["JJAS", "OND"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cnn_lstm", "cnn_xgb"],
        choices=list(SUPPORTED_MODELS),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--split-year", type=int, default=2010)
    parser.add_argument("--lookback", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=6)
    args = parser.parse_args()

    for season in args.seasons:
        train_and_evaluate_season(
            season=season,
            models_to_run=args.models,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            split_year=args.split_year,
            lookback=args.lookback,
            n_jobs=args.n_jobs,
        )


if __name__ == "__main__":
    main()

