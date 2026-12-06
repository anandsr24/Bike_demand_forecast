"""Unified leakage-safe 24-hour forecasting interface, four models, and what-if simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from src.config import FORECAST_HORIZON_HOURS, MODEL_DISPLAY_NAMES, RANDOM_SEED
from src.data_preprocessing import build_calendar_frame, extract_observed_holidays
from src.feature_engineering import FEATURE_COLUMNS, _observed_history_mask, build_forecast_features


@dataclass
class ForecastResult:
    """Standardized 24-hour forecast output container."""

    forecast_origin: pd.Timestamp
    target_date: pd.Timestamp
    model_key: str
    model_name: str
    forecast_df: pd.DataFrame

    @property
    def total_predicted(self) -> float:
        return float(self.forecast_df["predicted_cnt"].sum())


class SeasonalNaiveForecaster:
    """Model A: Predicts each hour using the observed count from 7 days earlier.

    Includes a deterministic fallback chain when the t-168h slot was unobserved
    in UCI `hour.csv` (e.g., 3am/4am zero-rental omissions or Hurricane Sandy).
    """

    model_key = "seasonal_naive"

    def __init__(self, seasonal_lag_hours: int = 168) -> None:
        self.seasonal_lag_hours = seasonal_lag_hours

    def fit(self, history_df: pd.DataFrame) -> "SeasonalNaiveForecaster":
        return self

    def predict_24h(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        holiday_dates: set[str] | None = None,
    ) -> pd.DataFrame:
        origin = pd.Timestamp(forecast_origin).normalize()
        avail = history_df.loc[history_df["timestamp"] < origin].sort_values("timestamp")
        if avail.empty:
            raise ValueError(f"No historical observations before {origin}.")

        if holiday_dates is None and "dteday" in avail.columns and "holiday" in avail.columns:
            holiday_dates = extract_observed_holidays(avail)

        target_timestamps = pd.date_range(origin, periods=FORECAST_HORIZON_HOURS, freq="h")
        target_df = build_calendar_frame(target_timestamps, holiday_dates=holiday_dates)

        obs_avail = avail.loc[_observed_history_mask(avail)]
        if obs_avail.empty:
            raise ValueError(f"No genuinely observed historical records before {origin}.")

        obs_map = dict(zip(obs_avail["timestamp"], obs_avail["cnt"].astype(float)))
        hr_mean_map = obs_avail.groupby("hr")["cnt"].mean().to_dict()
        global_mean = float(obs_avail["cnt"].mean())

        preds: list[float] = []
        source_ts_list: list[str] = []
        source_reason_list: list[str] = []

        for row in target_df.itertuples(index=False):
            ts = row.timestamp
            hr = int(row.hr)
            wday = int(row.workingday)

            lag_1w = ts - pd.Timedelta(hours=self.seasonal_lag_hours)
            lag_2w = ts - pd.Timedelta(hours=2 * self.seasonal_lag_hours)

            if lag_1w in obs_map:
                val = obs_map[lag_1w]
                src_ts = lag_1w.strftime("%Y-%m-%d %H:%M")
                reason = "Exact same hour 7 days prior"
            elif lag_2w in obs_map:
                val = obs_map[lag_2w]
                src_ts = lag_2w.strftime("%Y-%m-%d %H:%M")
                reason = "Fallback: same hour 14 days prior (7d prior missing)"
            else:
                same_slot = obs_avail.loc[
                    (obs_avail["hr"] == hr) & (obs_avail["workingday"] == wday)
                ]
                if not same_slot.empty:
                    last_row = same_slot.iloc[-1]
                    val = float(last_row["cnt"])
                    src_ts = pd.Timestamp(last_row["timestamp"]).strftime("%Y-%m-%d %H:%M")
                    reason = "Fallback: most recent observed same hour & day-type"
                else:
                    val = float(hr_mean_map.get(hr, global_mean))
                    src_ts = "Observed hour average"
                    reason = "Fallback: observed historical hour average"

            preds.append(max(0.0, float(val)))
            source_ts_list.append(src_ts)
            source_reason_list.append(reason)

        target_df["predicted_cnt"] = preds
        target_df["naive_source_ts"] = source_ts_list
        target_df["naive_source_reason"] = source_reason_list
        return target_df


class MLDemandForecaster:
    """Tree-based ML forecaster (HistGradientBoosting or RandomForest)."""

    def __init__(
        self,
        estimator_type: str = "HistGradientBoostingRegressor",
        params: dict[str, Any] | None = None,
        random_state: int = RANDOM_SEED,
        model_key: str | None = None,
    ) -> None:
        self.estimator_type = estimator_type
        self.params = dict(params or {})
        self.random_state = random_state
        self.model_key = model_key or (
            "ml_rf" if estimator_type == "RandomForestRegressor" else "ml_hgb"
        )
        self.feature_columns = list(FEATURE_COLUMNS)
        self.estimator = self._build_estimator()

    def _build_estimator(self) -> Any:
        if self.estimator_type == "HistGradientBoostingRegressor":
            cfg = {
                "learning_rate": 0.05,
                "max_iter": 300,
                "max_depth": 6,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 0.1,
                "random_state": self.random_state,
            }
            cfg.update(self.params)
            return HistGradientBoostingRegressor(**cfg)
        if self.estimator_type == "RandomForestRegressor":
            cfg = {
                "n_estimators": 100,
                "max_depth": 12,
                "min_samples_leaf": 5,
                "n_jobs": 1,
                "random_state": self.random_state,
            }
            cfg.update(self.params)
            return RandomForestRegressor(**cfg)
        raise ValueError(f"Unsupported estimator_type: {self.estimator_type}")

    def fit_matrix(self, feature_df: pd.DataFrame, target_col: str = "cnt") -> "MLDemandForecaster":
        X = feature_df[self.feature_columns]
        y = feature_df[target_col].astype(float).to_numpy()
        self.estimator.fit(X, y)
        return self

    def predict_matrix(self, feature_df: pd.DataFrame) -> np.ndarray:
        X = feature_df[self.feature_columns]
        preds = self.estimator.predict(X)
        return np.clip(preds, 0.0, None)

    def predict_24h(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        holiday_dates: set[str] | None = None,
    ) -> pd.DataFrame:
        feat_df = build_forecast_features(
            history_df=history_df,
            forecast_origin=forecast_origin,
            holiday_dates=holiday_dates,
        )
        feat_df["predicted_cnt"] = self.predict_matrix(feat_df)
        return feat_df


class ClassicalSeasonalARForecaster:
    """Model C: Classical Seasonal Decomposition + Autoregressive AR(p) model.

    Decomposes hourly demand into:
      1) Local hour-by-daytype seasonal profile S(hr, workingday) estimated solely
         from genuinely observed counts prior to forecast_origin.
         Rolling window semantics:
           - During `fit()`, grouping by `(hr, workingday)` and applying
             `shift(1).rolling(seasonal_window_days)` averages the last
             `seasonal_window_days` *observed occurrences* of that `(hr, workingday)`
             group (~40 calendar days for weekdays; ~98 calendar days for non-working
             days when `seasonal_window_days=28`), skipping unobserved NaN slots.
           - During `predict_24h()`, `seasonal_window_days` selects observed records
             within the trailing `seasonal_window_days` calendar days `< origin`
             (falling back to all prior observed history if a slot is sparse).
      2) Ridge-regularized autoregressive AR(p) + 24h-lag model on observed
         deseasonalized residuals, rolled forward recursively across 24 hours.
         Unobserved historical slots contribute neutral zero anomaly (`0.0`)
         rather than artificial `-seasonal` shocks.
    """

    model_key = "classical_sar"

    def __init__(
        self,
        seasonal_window_days: int = 28,
        ar_order: int = 12,
        ar_alpha: float = 10.0,
        include_lag24: bool = True,
    ) -> None:
        self.seasonal_window_days = int(seasonal_window_days)
        self.ar_order = int(ar_order)
        self.ar_alpha = float(ar_alpha)
        self.include_lag24 = bool(include_lag24)
        self.ar_model = Ridge(alpha=self.ar_alpha)
        self.max_lag = max(self.ar_order, 24 if self.include_lag24 else 1)
        self._is_fitted = False

    def _lag_indices(self) -> list[int]:
        lags = list(range(1, self.ar_order + 1))
        if self.include_lag24 and 24 not in lags:
            lags.append(24)
        return lags

    def _compute_seasonal_map(
        self, window_df: pd.DataFrame
    ) -> tuple[dict[tuple[int, int], float], dict[int, float], float]:
        hr_daytype = window_df.groupby(["hr", "workingday"])["cnt"].mean().to_dict()
        hr_only = window_df.groupby("hr")["cnt"].mean().to_dict()
        global_mean = float(window_df["cnt"].mean())
        return hr_daytype, hr_only, global_mean

    @staticmethod
    def _lookup_seasonal(
        hr: int,
        workingday: int,
        hr_daytype: dict[tuple[int, int], float],
        hr_only: dict[int, float],
        global_mean: float,
    ) -> float:
        if (hr, workingday) in hr_daytype:
            return float(hr_daytype[(hr, workingday)])
        return float(hr_only.get(hr, global_mean))

    def fit(self, train_hourly_df: pd.DataFrame) -> "ClassicalSeasonalARForecaster":
        df = train_hourly_df.sort_values("timestamp").reset_index(drop=True).copy()
        window_hours = self.seasonal_window_days * 24

        obs_mask = _observed_history_mask(df)
        df["cnt_clean"] = np.where(obs_mask, df["cnt"].astype(float), np.nan)

        # Causal seasonal baseline computed over observed occurrences only (NaNs skipped)
        grp = df.groupby(["hr", "workingday"])["cnt_clean"]
        causal_s = grp.transform(
            lambda s: s.shift(1).rolling(window=self.seasonal_window_days, min_periods=1).mean()
        )
        hr_causal_s = df.groupby("hr")["cnt_clean"].transform(
            lambda s: s.shift(1).rolling(window=self.seasonal_window_days, min_periods=1).mean()
        )
        expanding_obs_mean = df["cnt_clean"].expanding().mean().shift(1)
        df["seasonal_est"] = causal_s.fillna(hr_causal_s).fillna(expanding_obs_mean)
        df = df.iloc[max(window_hours // 2, self.max_lag + 24) :].reset_index(drop=True)

        obs_mean_fallback = float(df["cnt_clean"].mean())
        df["seasonal_est"] = df["seasonal_est"].fillna(obs_mean_fallback)

        is_obs_arr = _observed_history_mask(df).to_numpy(dtype=bool)
        raw_res = (df["cnt_clean"] - df["seasonal_est"]).to_numpy(dtype=float)
        # Unobserved lag slots take neutral 0.0 anomaly (never 0 - seasonal = -seasonal)
        safe_res = np.where(np.isfinite(raw_res), raw_res, 0.0)
        lags = self._lag_indices()

        X_rows = []
        y_rows = []
        for idx in range(self.max_lag, len(safe_res)):
            if not is_obs_arr[idx]:
                continue  # Never train AR target on an unobserved timestamp
            X_rows.append([safe_res[idx - lag] for lag in lags])
            y_rows.append(safe_res[idx])

        self.ar_model.fit(np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=float))
        self._is_fitted = True
        return self

    def predict_24h(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        holiday_dates: set[str] | None = None,
    ) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("ClassicalSeasonalARForecaster must be fitted before prediction.")

        origin = pd.Timestamp(forecast_origin).normalize()
        avail = history_df.loc[history_df["timestamp"] < origin].sort_values("timestamp")
        if avail.empty:
            raise ValueError(f"No historical observations before {origin}.")

        obs_avail = avail.loc[_observed_history_mask(avail)]
        if obs_avail.empty:
            raise ValueError(f"No genuinely observed historical records before {origin}.")

        if holiday_dates is None and "dteday" in avail.columns and "holiday" in avail.columns:
            holiday_dates = extract_observed_holidays(avail)

        # Estimate local seasonal profile strictly from observed records in trailing calendar window
        win_start = origin - pd.Timedelta(days=self.seasonal_window_days)
        window_df = obs_avail.loc[obs_avail["timestamp"] >= win_start]
        if window_df.empty:
            window_df = obs_avail

        hr_daytype, hr_only, global_mean = self._compute_seasonal_map(window_df)
        full_hr_daytype, full_hr_only, full_global = self._compute_seasonal_map(obs_avail)
        for k, v in full_hr_daytype.items():
            hr_daytype.setdefault(k, v)
        for k, v in full_hr_only.items():
            hr_only.setdefault(k, v)
        if np.isnan(global_mean):
            global_mean = full_global

        recent_hist = avail.tail(max(self.max_lag + 48, 72)).copy()
        recent_obs = _observed_history_mask(recent_hist).to_numpy(dtype=bool)
        recent_seasonal = np.asarray(
            [
                self._lookup_seasonal(int(r.hr), int(r.workingday), hr_daytype, hr_only, global_mean)
                for r in recent_hist.itertuples(index=False)
            ],
            dtype=float,
        )
        recent_cnt = recent_hist["cnt"].to_numpy(dtype=float)
        res_history = [
            float(recent_cnt[i] - recent_seasonal[i]) if recent_obs[i] and np.isfinite(recent_cnt[i]) else 0.0
            for i in range(len(recent_hist))
        ]
        if len(res_history) < self.max_lag:
            res_history = [0.0] * (self.max_lag - len(res_history)) + res_history

        target_timestamps = pd.date_range(origin, periods=FORECAST_HORIZON_HOURS, freq="h")
        target_df = build_calendar_frame(target_timestamps, holiday_dates=holiday_dates)

        lags = self._lag_indices()
        seasonal_preds: list[float] = []
        ar_preds: list[float] = []
        total_preds: list[float] = []

        for row in target_df.itertuples(index=False):
            s_val = self._lookup_seasonal(
                int(row.hr), int(row.workingday), hr_daytype, hr_only, global_mean
            )
            x_step = np.asarray([[res_history[-lag] for lag in lags]], dtype=float)
            r_hat = float(self.ar_model.predict(x_step)[0])
            res_history.append(r_hat)
            y_hat = max(0.0, s_val + r_hat)

            seasonal_preds.append(s_val)
            ar_preds.append(r_hat)
            total_preds.append(y_hat)

        target_df["seasonal_component"] = seasonal_preds
        target_df["ar_component"] = ar_preds
        target_df["predicted_cnt"] = total_preds
        return target_df


def generate_24h_forecast(
    history_df: pd.DataFrame,
    forecast_origin: pd.Timestamp | str,
    model_key: str,
    model_obj: Any | None = None,
    holiday_dates: set[str] | None = None,
) -> ForecastResult:
    """Single reusable forecasting interface for all models.

    Guarantees:
    - Strictly filters `history_df` to `timestamp < forecast_origin`.
    - Returns exactly 24 hourly predictions in chronological order (0..23).
    - Guarantees non-negative predictions and never accesses target-day actuals.
    """
    origin = pd.Timestamp(forecast_origin).normalize()
    avail = history_df.loc[history_df["timestamp"] < origin].copy()
    if avail.empty:
        raise ValueError(f"Cannot forecast for {origin}: no historical data before origin.")

    if model_key == "seasonal_naive":
        forecaster = model_obj if model_obj is not None else SeasonalNaiveForecaster()
        df_out = forecaster.predict_24h(avail, origin, holiday_dates=holiday_dates)
    elif model_key in ("ml_hgb", "ml_rf"):
        if model_obj is None:
            raise ValueError(f"Trained MLDemandForecaster instance is required for '{model_key}'.")
        df_out = model_obj.predict_24h(avail, origin, holiday_dates=holiday_dates)
    elif model_key == "classical_sar":
        if model_obj is None:
            raise ValueError(
                "Trained ClassicalSeasonalARForecaster instance is required for 'classical_sar'."
            )
        df_out = model_obj.predict_24h(avail, origin, holiday_dates=holiday_dates)
    else:
        raise ValueError(f"Unknown model_key '{model_key}'.")

    df_out = df_out.sort_values("timestamp").reset_index(drop=True)
    df_out["predicted_cnt"] = np.clip(df_out["predicted_cnt"].astype(float), 0.0, None)
    if len(df_out) != FORECAST_HORIZON_HOURS:
        raise RuntimeError(
            f"Expected {FORECAST_HORIZON_HOURS} predictions, got {len(df_out)}."
        )

    return ForecastResult(
        forecast_origin=origin,
        target_date=origin,
        model_key=model_key,
        model_name=MODEL_DISPLAY_NAMES.get(model_key, model_key),
        forecast_df=df_out,
    )


def simulate_what_if_forecast(
    history_df: pd.DataFrame,
    forecast_origin: pd.Timestamp | str,
    model_key: str,
    model_obj: Any,
    holiday_dates: set[str] | None = None,
    holiday_override: bool | None = None,
    day_type_override: str = "Calendar default",
    recent_demand_scale_pct: float = 0.0,
) -> ForecastResult:
    """Run a non-destructive what-if scenario forecast using forecast-time-known inputs.

    Never mutates the caller's `history_df`. Supported scenario knobs:
      - `holiday_override`: override whether target date is treated as a public holiday.
      - `day_type_override`: 'Calendar default', 'Force Weekday', or 'Force Weekend'.
      - `recent_demand_scale_pct`: scale pre-origin historical demand by (1 + pct/100)
        to test sensitivity to a higher or lower recent ridership regime.
    """
    origin = pd.Timestamp(forecast_origin).normalize()
    scenario_hist = history_df.loc[history_df["timestamp"] < origin].copy()
    if scenario_hist.empty:
        raise ValueError(f"No historical observations before {origin}.")

    if recent_demand_scale_pct != 0.0:
        scale = max(0.2, 1.0 + float(recent_demand_scale_pct) / 100.0)
        obs_mask = _observed_history_mask(scenario_hist)
        scenario_hist.loc[obs_mask, "cnt"] = scenario_hist.loc[obs_mask, "cnt"].astype(float) * scale

    target_date_str = origin.strftime("%Y-%m-%d")
    if holiday_dates is not None:
        scen_holidays = set(holiday_dates)
    elif "dteday" in scenario_hist.columns and "holiday" in scenario_hist.columns:
        scen_holidays = extract_observed_holidays(scenario_hist)
    else:
        scen_holidays = set()

    if holiday_override is True:
        scen_holidays.add(target_date_str)
    elif holiday_override is False:
        scen_holidays.discard(target_date_str)

    if model_key == "seasonal_naive" and day_type_override != "Calendar default":
        raise ValueError(
            "day_type_override is unavailable for seasonal_naive because it copies exact 7-day-prior same-hour observations."
        )

    if model_key in ("ml_hgb", "ml_rf"):
        feat_df = build_forecast_features(
            scenario_hist, origin, holiday_dates=scen_holidays
        )
        if day_type_override == "Force Weekday":
            feat_df["is_weekend"] = 0
            feat_df["dow"] = 2
            feat_df["dow_sin"] = np.sin(2.0 * np.pi * 2 / 7.0)
            feat_df["dow_cos"] = np.cos(2.0 * np.pi * 2 / 7.0)
            feat_df["workingday"] = (feat_df["holiday"] == 0).astype(int)
        elif day_type_override == "Force Weekend":
            feat_df["is_weekend"] = 1
            feat_df["dow"] = 5
            feat_df["dow_sin"] = np.sin(2.0 * np.pi * 5 / 7.0)
            feat_df["dow_cos"] = np.cos(2.0 * np.pi * 5 / 7.0)
            feat_df["workingday"] = 0
        feat_df["predicted_cnt"] = model_obj.predict_matrix(feat_df)
        return ForecastResult(
            forecast_origin=origin,
            target_date=origin,
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES.get(model_key, model_key),
            forecast_df=feat_df.sort_values("timestamp").reset_index(drop=True),
        )

    # For Seasonal Naive and Classical SAR, run through predict_24h on modified in-memory calendar/history
    res = generate_24h_forecast(
        history_df=scenario_hist,
        forecast_origin=origin,
        model_key=model_key,
        model_obj=model_obj,
        holiday_dates=scen_holidays,
    )
    if day_type_override != "Calendar default" and model_key == "classical_sar":
        df_out = res.forecast_df.copy()
        wday_val = 0 if day_type_override == "Force Weekend" else (0 if int(df_out["holiday"].iloc[0]) == 1 else 1)
        win_start = origin - pd.Timedelta(days=model_obj.seasonal_window_days)
        obs_scen = scenario_hist.loc[_observed_history_mask(scenario_hist)]
        window_df = obs_scen.loc[obs_scen["timestamp"] >= win_start]
        if window_df.empty:
            window_df = obs_scen
        hr_dt, hr_only, g_mean = model_obj._compute_seasonal_map(window_df)
        new_seasonal = [
            model_obj._lookup_seasonal(int(r.hr), wday_val, hr_dt, hr_only, g_mean)
            for r in df_out.itertuples(index=False)
        ]
        df_out["seasonal_component"] = new_seasonal
        df_out["predicted_cnt"] = np.clip(
            np.asarray(new_seasonal) + df_out["ar_component"].to_numpy(dtype=float), 0.0, None
        )
        df_out["workingday"] = wday_val
        df_out["is_weekend"] = 1 if day_type_override == "Force Weekend" else 0
        res.forecast_df = df_out

    return res
