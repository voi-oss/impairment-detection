from typing import List, Optional

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import signal
from scipy.signal import filtfilt, firwin
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests


def reshape_to_numpy(
    data: pd.DataFrame, features: List[str], max_timestamps: Optional[int] = None
) -> np.ndarray:
    """Reshape grouped time series data into a 3D numpy array.

    Returns array of shape (n_instances, n_timestamps, n_features).
    """
    grouped_data = (
        data.groupby("ride_id")[features].apply(lambda x: x.values).reset_index()
    )

    time_series = grouped_data.iloc[:, 1].values

    if max_timestamps is None:
        max_timestamps = max(len(ts) for ts in time_series)

    n_features = len(features)

    reshaped_data = np.full((len(time_series), max_timestamps, n_features), np.nan)

    for i, ts in enumerate(time_series):
        reshaped_data[i, : len(ts), :] = ts

    return reshaped_data


def interpolate_missing_values(
    data: np.ndarray,
    method: str,
    limit: Optional[int] = None,
) -> np.ndarray:
    """Interpolate missing values in time series data.

    Only interpolates up to the last valid value to avoid trailing NaNs.
    """
    interpolated_data = data.copy()

    for ride_idx in range(data.shape[0]):
        for feat_idx in range(data.shape[2]):
            series = pd.Series(interpolated_data[ride_idx, :, feat_idx])

            last_valid_idx = series.last_valid_index()
            if last_valid_idx is not None:
                series_to_interpolate = series.iloc[: last_valid_idx + 1]
                interpolated_series = series_to_interpolate.interpolate(
                    method=method, limit=limit
                )
                interpolated_data[
                    ride_idx, : last_valid_idx + 1, feat_idx
                ] = interpolated_series.values

    return interpolated_data


def lowpass_filter(
    data: np.ndarray,
    accel_indices: List[int],
    gyro_indices: List[int],
    accel_cutoff: float,
    accel_order: int,
    gyro_cutoff: float,
    gyro_order: int,
    fs: float,
) -> np.ndarray:
    """Apply FIR lowpass filters to denoise accelerometer and gyroscope data."""
    denoised_data = data.copy()

    if accel_indices:
        filter_coeffs = firwin(accel_order + 1, accel_cutoff, fs=fs, window="hamming")
        denoised_data[:, :, accel_indices] = filtfilt(
            filter_coeffs, 1.0, data[:, :, accel_indices], axis=1
        )

    if gyro_indices:
        filter_coeffs = firwin(gyro_order + 1, gyro_cutoff, fs=fs, window="hamming")
        denoised_data[:, :, gyro_indices] = filtfilt(
            filter_coeffs, 1.0, data[:, :, gyro_indices], axis=1
        )

    return denoised_data


def compute_spectrograms(
    data_np_clean: np.ndarray, sampling_rate: float, nperseg: int, noverlap: int
) -> np.ndarray:
    """Compute spectrograms for all features of all rides.

    Returns array of shape (n_rides, n_time_windows, n_features, n_frequencies).
    """
    n_rides = data_np_clean.shape[0]
    n_features = data_np_clean.shape[2]

    all_rides_spectrograms = []

    for ride_idx in range(n_rides):
        ride_data = data_np_clean[ride_idx]

        spectrograms_list = []

        for feat_idx in range(n_features):
            signal_data = ride_data[:, feat_idx]

            frequencies, times, Sxx = signal.spectrogram(
                signal_data, fs=sampling_rate, nperseg=nperseg, noverlap=noverlap
            )
            spectrograms_list.append(Sxx.T)

        ride_spectrograms = np.stack(spectrograms_list, axis=1)
        all_rides_spectrograms.append(ride_spectrograms)

    spectrograms_array = np.stack(all_rides_spectrograms, axis=0)
    return spectrograms_array


def sober_baseline_centring(
    X: np.ndarray, labels: pd.DataFrame
) -> tuple[np.ndarray, pd.DataFrame]:
    """Centre each rider's trials on their first sober trial, then drop that trial.

    `labels` must be row-aligned with `X` and have a RangeIndex.
    """
    sober = labels[labels["run"] == "Sober"].sort_values("trial")
    calib = sober.groupby("participant_id").head(1).index
    ref = pd.DataFrame(X[calib], index=labels.loc[calib, "participant_id"])
    X_c = X - ref.loc[labels["participant_id"]].values
    keep = ~labels.index.isin(calib)
    return X_c[keep], labels[keep].reset_index(drop=True)


def dose_correlation(
    X: np.ndarray, labels: pd.DataFrame, alternative: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spearman partial correlation between each column of `X` and dose.

    Controls for participant (indicator variables) and trial order (1-6, linear
    practice trend). One-sided `alternative` ("less" for PE, "greater" for SD),
    Holm-corrected across columns. Returns r, adjusted p-values and two-sided
    95% CIs (unadjusted).
    """
    dose = labels["run"].map({"Sober": 0, "Low": 1, "High": 2}).to_numpy()
    trial_order = 2 * dose + labels["trial"].to_numpy()
    dummies = pd.get_dummies(
        labels["participant_id"].to_numpy(), prefix="s", drop_first=True
    ).astype(float)
    rs, ps, cis = [], [], []
    for j in range(X.shape[1]):
        df = pd.concat(
            [
                pd.DataFrame({"y": X[:, j], "dose": dose, "trial_order": trial_order}),
                dummies,
            ],
            axis=1,
        )
        kwargs = dict(
            data=df,
            x="dose",
            y="y",
            covar=["trial_order", *dummies.columns],
            method="spearman",
        )
        res = pg.partial_corr(**kwargs, alternative=alternative)
        rs.append(float(res["r"].iloc[0]))
        ps.append(float(res["p_val"].iloc[0]))
        # one-sided calls give a half-open CI; take the 95% CI from a two-sided call
        cis.append(pg.partial_corr(**kwargs)["CI95"].iloc[0])
    return np.array(rs), multipletests(ps, method="holm")[1], np.array(cis)


def select_channels(
    X: np.ndarray, labels: pd.DataFrame, alternative: str, alpha: float = 0.05
) -> np.ndarray:
    """Boolean mask of channels associated with dose (see `dose_correlation`)."""
    return dose_correlation(X, labels, alternative)[1] < alpha


def top_channel(X: np.ndarray, labels: pd.DataFrame, alternative: str) -> np.ndarray:
    """Boolean mask of the single channel most associated with dose (see `dose_correlation`)."""
    r = dose_correlation(X, labels, alternative)[0]
    mask = np.zeros(X.shape[1], bool)
    mask[np.argmin(r) if alternative == "less" else np.argmax(r)] = True
    return mask


def detection_report(
    y_true: np.ndarray,
    score: np.ndarray,
    pids: np.ndarray,
    rng: np.random.Generator,
    max_fpr: float = 0.1,
    n_boot: int = 1000,
) -> None:
    """Print AuROC and recall at FPR <= `max_fpr` (on Sober trials) for Sober vs
    impaired (Low+High) and Sober vs High, with 95% CIs from a bootstrap clustered
    over participants. `score` is the impairment score (higher = more impaired).
    """
    tasks = {"Sober vs impaired (Low+High)": ["Low", "High"], "Sober vs High": ["High"]}

    def metrics(yt, s, pos):
        m = np.isin(yt, [*pos, "Sober"])
        y = np.isin(yt[m], pos)
        fpr, tpr, _ = roc_curve(y, s[m])
        return roc_auc_score(y, s[m]), tpr[fpr <= max_fpr].max()

    point = np.array([metrics(y_true, score, pos) for pos in tasks.values()])
    unique_pids = np.unique(pids)
    boot = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        rows = np.concatenate([np.flatnonzero(pids == p) for p in sampled])
        boot.append([metrics(y_true[rows], score[rows], pos) for pos in tasks.values()])
    ci = np.quantile(boot, [0.025, 0.975], axis=0)

    print("LOPO CV (95% CIs from clustered bootstrap)")
    for i, task in enumerate(tasks):
        auroc, recall = (
            "{:.2f} [{:.2f}, {:.2f}]".format(point[i, j], ci[0, i, j], ci[1, i, j])
            for j in (0, 1)
        )
        print("\n" + task)
        print("  AuROC:                " + auroc)
        print("  Recall at FPR <= {:.1f}: {}".format(max_fpr, recall))


def time_avg_pooling(spectrograms_array: np.ndarray) -> np.ndarray:
    """Average spectrograms over time dimension and flatten to feature vector.

    Returns array of shape (n_rides, n_features * n_frequencies).
    """
    X_sum = np.nansum(spectrograms_array, axis=1)
    X_count = np.sum(~np.isnan(spectrograms_array), axis=1)
    X_mean_t = np.divide(X_sum, X_count, where=X_count > 0, out=np.zeros_like(X_sum))

    X_feat = X_mean_t.reshape(spectrograms_array.shape[0], -1)
    return X_feat
