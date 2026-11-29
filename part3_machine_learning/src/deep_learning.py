"""Deep learning and explainability: an LSTM forecaster, explained with SHAP on a surrogate tree.

Run on Google Colab with colab/Part3_DeepLearning_MLflow.ipynb (the saved notebook keeps its outputs).
To run it on your own machine instead:
    pip install torch shap
    python -m src.deep_learning
Results go to outputs/metrics/ (lstm_metrics.csv, lstm_surrogate_importance.csv) and the SHAP charts
to outputs/figures/ (lstm_shap_importance.png, lstm_shap_beeswarm.png).

Design choices:
- Forecasting, not classification: the LSTM takes the previous 24 hours and predicts the next hour.
- Windows never cross a data gap (the Sep 2014 - May 2015 hole), so every sequence is contiguous.
- Chronological split: train windows end in 2017, test windows fall in 2018.
- Baseline: persistence (the next hour equals the current hour).
- SHAP is applied to a gradient-boosted surrogate, which the brief permits when the network is hard to explain.
"""
import logging

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

LOOKBACK = 24
SEQ_FEATURES = ["traffic_volume", "temp", "rain_1h", "clouds_all", "hour_sin", "hour_cos", "is_weekend"]


def contiguous_segments(df: pd.DataFrame) -> list:
    """Return (start, end) index pairs for runs of consecutive hours with no gap."""
    gaps = df["date_time"].diff() != pd.Timedelta(hours=1)
    seg_id = gaps.cumsum()
    return [(g.index.min(), g.index.max()) for _, g in df.groupby(seg_id)]


def make_windows(df: pd.DataFrame, values: np.ndarray):
    X, y, idx = [], [], []
    for start, end in contiguous_segments(df):
        for t in range(start + LOOKBACK, end + 1):
            if t - LOOKBACK < start:
                continue
            X.append(values[t - LOOKBACK:t])
            y.append(values[t, 0])  # traffic_volume is column 0
            idx.append(t)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(idx)


def train_lstm(X_tr, y_tr, X_te, seed: int):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class Forecaster(nn.Module):
        def __init__(self, n_features: int):
            super().__init__()
            self.lstm = nn.LSTM(n_features, 32, batch_first=True)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = Forecaster(X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    for epoch in range(5):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(xb)
        logger.info("LSTM epoch %d training MSE %.4f", epoch + 1, total / len(ds))
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X_te)).numpy()
    return model, pred


def run() -> dict:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler

    from src.features import build_frame
    from src.data_prep import load_clean

    frame = build_frame(load_clean()).reset_index(drop=True)
    years = frame["date_time"].dt.year
    scaler = StandardScaler().fit(frame.loc[years <= config.TRAIN_END_YEAR, SEQ_FEATURES])
    values = scaler.transform(frame[SEQ_FEATURES]).astype(np.float32)
    X, y, idx = make_windows(frame, values)
    target_years = frame.loc[idx, "date_time"].dt.year.to_numpy()
    tr, te = target_years <= config.TRAIN_END_YEAR, target_years == config.TEST_YEAR
    logger.info("LSTM windows: %d train, %d test (contiguous 24-hour sequences only)", tr.sum(), te.sum())

    mu, sd = scaler.mean_[0], scaler.scale_[0]  # traffic_volume is column 0
    model, pred_s = train_lstm(X[tr], y[tr], X[te], config.SEED)
    actual = frame.loc[idx[te], "traffic_volume"].to_numpy()
    pred = pred_s * sd + mu
    persistence = frame.loc[idx[te] - 1, "traffic_volume"].to_numpy()
    lstm_mae = mean_absolute_error(actual, pred)
    naive_mae = mean_absolute_error(actual, persistence)
    logger.info("LSTM 2018 MAE %.1f vs persistence %.1f", lstm_mae, naive_mae)

    # Surrogate: a gradient-boosted tree that mimics the LSTM, so SHAP can explain it.
    summary = lambda w: np.column_stack([w[:, -1, :], w[:, :, 0].mean(1), w[:, :, 0].std(1), w[:, :, 0].min(1), w[:, :, 0].max(1)])
    names = [f"last_{f}" for f in SEQ_FEATURES] + ["mean_traffic_24h", "std_traffic_24h", "min_traffic_24h", "max_traffic_24h"]
    S_tr, S_te = summary(X[tr]), summary(X[te])
    surrogate = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=config.SEED)
    surrogate.fit(S_tr, model_predict_train(model, X[tr]))
    fidelity = r2_score(pred_s, surrogate.predict(S_te))
    logger.info("Surrogate fidelity on 2018 (R2 against the LSTM): %.3f", fidelity)

    try:
        import shap
        explainer = shap.TreeExplainer(surrogate)
        sv = explainer.shap_values(S_te[:2000])
        importance = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
        method = "SHAP (TreeExplainer on surrogate)"
        _save_shap_beeswarm(shap, sv, S_te[:2000], names)
    except ImportError:
        logger.warning("shap not installed; falling back to impurity-based importance on the surrogate")
        importance = pd.Series(surrogate.feature_importances_, index=names).sort_values(ascending=False)
        method = "impurity importance on surrogate (SHAP not installed)"

    importance.to_csv(config.METRIC_DIR / "lstm_surrogate_importance.csv", header=["mean_abs_importance"])
    _save_importance_chart(importance, method)
    pd.DataFrame([{"model": "lstm", "mae_2018": lstm_mae, "fidelity_r2_surrogate": fidelity,
                   "persistence_mae_2018": naive_mae, "explain_method": method}]
                 ).to_csv(config.METRIC_DIR / "lstm_metrics.csv", index=False)
    return {"lstm_mae": lstm_mae, "persistence_mae": naive_mae, "fidelity": fidelity, "importance": importance}


LABELS = {
    "last_traffic_volume": "Traffic, previous hour", "last_temp": "Temperature, previous hour",
    "last_rain_1h": "Rainfall, previous hour", "last_clouds_all": "Cloud cover, previous hour",
    "last_hour_sin": "Hour of day (sine)", "last_hour_cos": "Hour of day (cosine)",
    "last_is_weekend": "Weekend flag, previous hour", "mean_traffic_24h": "24-hour mean traffic",
    "std_traffic_24h": "24-hour traffic spread (std)", "min_traffic_24h": "24-hour min traffic",
    "max_traffic_24h": "24-hour max traffic",
}


def _save_importance_chart(importance: pd.Series, method: str) -> None:
    """Horizontal bar chart of mean absolute SHAP importance, largest at the top."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.FIGURE_DIR / "lstm_shap_importance.png"
    data = importance.sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([LABELS.get(n, n) for n in data.index], data.values, color="#2a6f97")
    ax.set_xlabel("Mean |SHAP value| (scaled traffic units)")
    ax.set_title("What drives the LSTM's traffic forecast\n" + method, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def _save_shap_beeswarm(shap, values, data, names) -> None:
    """SHAP summary (beeswarm) plot: each dot is one 2018 hour, colour shows the input's value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = config.FIGURE_DIR / "lstm_shap_beeswarm.png"
    try:
        shap.summary_plot(values, data, feature_names=[LABELS.get(n, n) for n in names], show=False)
        plt.title("SHAP values for the LSTM surrogate, 2018 test hours", fontsize=11)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        logger.info("Saved figure: %s", path)
    except Exception as exc:  # a plotting problem should never stop the pipeline
        logger.warning("SHAP beeswarm plot not saved (%s)", exc)
    finally:
        plt.close("all")


def model_predict_train(model, X_tr):
    import torch
    with torch.no_grad():
        return model(torch.from_numpy(X_tr)).numpy()


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    run()
