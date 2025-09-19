# Load, inspect, and model India's EV adoption dataset; build univariate, bivariate,
# and multivariate time-series models with validation and interpretations.

# =========================
# 0) Imports & Config
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob

from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox   # <- correct import
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

plt.rcParams["figure.figsize"] = (9, 4)

# =========================
# 1) Load latest dataset
# =========================
csv_path = "../data1/ev_india_regression_dataset.csv"
df = pd.read_csv(csv_path)

# Expect columns:
# Year, Quarter, EV_Adoption_Rate, Purchase_Price_Differential, Government_Incentives,
# Total_Cost_of_Ownership, Budget_Constraints_Index, Charging_Infrastructure_Count, Charging_Speed_kW

# =========================
# 2) Basic cleaning & index
# =========================
def quarter_to_month(q):
    return {"Q1":1, "Q2":4, "Q3":7, "Q4":10}[q]

df["month"] = df["Quarter"].map(quarter_to_month)
df["date"]  = pd.to_datetime(dict(year=df["Year"], month=df["month"], day=1))
df = df.sort_values("date").set_index("date").drop(columns=["month"])

# Ensure numeric (coerce errors to NaN)
for c in df.columns:
    if c in ["Year", "Quarter"]:
        continue
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("\nHead of cleaned data:")
print(df.head())

# =========================
# 3) Univariate analysis
# =========================
y = df["EV_Adoption_Rate"].astype(float)

# Stationarity: ADF on levels
adf_stat, adf_p, _, _, adf_crit, _ = adfuller(y.dropna(), autolag="AIC")
print("\nADF Test (levels) on EV_Adoption_Rate")
print(f"  ADF statistic: {adf_stat:.4f}")
print(f"  p-value      : {adf_p:.4f}")
print(f"  critical vals: {adf_crit}")

# STL decomposition (quarterly seasonality -> period=4)
stl = STL(y, period=4, robust=True).fit()

# Plots: series + STL components
plt.figure()
plt.plot(y.index, y.values)
plt.title("EV Adoption Rate (%) — India (Quarterly)")
plt.xlabel("Quarter"); plt.ylabel("EV Adoption Rate (%)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(9,3))
plt.plot(stl.trend.index, stl.trend.values)
plt.title("STL Trend (EV Adoption Rate)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(9,3))
plt.plot(stl.seasonal.index, stl.seasonal.values)
plt.title("STL Seasonal (EV Adoption Rate)")
plt.tight_layout(); plt.show()

plt.figure(figsize=(9,3))
plt.plot(stl.resid.index, stl.resid.values)
plt.title("STL Remainder (EV Adoption Rate)")
plt.tight_layout(); plt.show()

# ACF/PACF of differenced series (if needed)
diff_y = y.diff().dropna()
# Limit nlags to avoid errors on short series
nl = max(2, min(12, len(diff_y)-1))
acf_vals = acf(diff_y, nlags=nl, fft=False)
pacf_vals = pacf(diff_y, nlags=nl)

plt.figure(figsize=(9,3))
markerline, stemlines, baseline = plt.stem(range(len(acf_vals)), acf_vals)
plt.title("ACF of differenced EV Adoption Rate")
plt.tight_layout(); plt.show()

plt.figure(figsize=(9,3))
markerline, stemlines, baseline = plt.stem(range(len(pacf_vals)), pacf_vals)
plt.title("PACF of differenced EV Adoption Rate")
plt.tight_layout(); plt.show()

# =========================
# 4) Bivariate analysis
# =========================
X_cols = [
    "Purchase_Price_Differential",
    "Government_Incentives",
    "Total_Cost_of_Ownership",
    "Budget_Constraints_Index",
    "Charging_Infrastructure_Count",
    "Charging_Speed_kW",
]

corrs_table = pd.DataFrame({
    "feature": X_cols,
    "pearson_corr_with_y": [y.corr(df[c]) for c in X_cols]
}).sort_values("pearson_corr_with_y", ascending=False)

print("\nBivariate Pearson correlations with EV_Adoption_Rate")
print(corrs_table.to_string(index=False))

# Scatter plots (one per factor)
for c in X_cols:
    plt.figure(figsize=(6,4))
    plt.scatter(df[c], y)
    plt.xlabel(c); plt.ylabel("EV_Adoption_Rate")
    plt.title(f"EV_Adoption_Rate vs {c}")
    plt.tight_layout(); plt.show()

# =========================
# 5) Time-series regression (ARIMAX) - Retained from previous analysis
# =========================
# Hold out last 6 quarters (or 25%, whichever smaller)
test_h = min(6, int(len(df) * 0.25) if len(df) >= 8 else 2)
train = df.iloc[:-test_h].copy()
test  = df.iloc[-test_h:].copy()

y_tr, y_te = train["EV_Adoption_Rate"], test["EV_Adoption_Rate"]

# Standardize exogenous features for stability (fit on train only)
scaler = StandardScaler()
X_tr = scaler.fit_transform(train[X_cols])
X_te = scaler.transform(test[X_cols])

# Small grid search for (p,d,q), d=1 (adoption has strong trend)
orders = [(p,1,q) for p in range(0,3) for q in range(0,3)]
best_aic = None
best_order = None
best_model = None

for (p,d,q) in orders:
    try:
        m = SARIMAX(
            y_tr, order=(p,d,q),
            seasonal_order=(0,0,0,0),
            exog=X_tr, trend="c",
            enforce_stationarity=False, enforce_invertibility=False
        )
        r = m.fit(disp=False)
        if (best_aic is None) or (r.aic < best_aic):
            best_aic = r.aic
            best_order = (p,d,q)
            best_model = r # Assign the model object
    except Exception as e:
        # print(f"Skip {(p,d,q)} due to {e}")
        pass

if best_model is None:
    # Consider falling back to ARIMA if ARIMAX fails
    try:
        base_best_aic = None
        base_best_order = None
        base_best_model = None
        for (p,d,q) in orders:
            try:
                m = SARIMAX(
                    y_tr, order=(p,d,q),
                    seasonal_order=(0,0,0,0),
                    trend="c",
                    enforce_stationarity=False, enforce_invertibility=False
                )
                r = m.fit(disp=False)
                if (base_best_aic is None) or (r.aic < base_best_aic):
                    base_best_aic = r.aic
                    base_best_order = (p,d,q)
                    base_best_model = r
            except:
                pass
        if base_best_model:
            best_aic, best_order, best_model = base_best_aic, base_best_order, base_best_model
            X_te = None # No exog for forecast
            print("ARIMAX failed, falling back to ARIMA.")
        else:
             raise RuntimeError("ARIMAX/ARIMA fit failed for all candidate orders. Check data length and NaNs.")
    except:
        raise RuntimeError("ARIMAX/ARIMA fit failed for all candidate orders. Check data length and NaNs.")


# Forecast on test
if best_model is not None:
    if X_te is not None:
        pred  = best_model.get_forecast(steps=len(test), exog=X_te)
    else:
         pred  = best_model.get_forecast(steps=len(test))

    yhat  = pred.predicted_mean

    # Metrics
    mae  = mean_absolute_error(y_te, yhat)
    rmse = mean_squared_error(y_te, yhat) # Removed squared=False
    # Robust MAPE (avoid division by 0):
    mape = (np.abs((y_te - yhat) / y_te.replace(0, np.nan))).dropna().mean() * 100

    # Residual diagnostics (Ljung–Box)
    resid = best_model.resid.dropna()
    lb = acorr_ljungbox(resid, lags=[4,8], return_df=True)

    # Plot actual vs forecast
    plt.figure()
    plt.plot(train.index, y_tr, label="Train")
    plt.plot(test.index,  y_te, label="Test")
    plt.plot(test.index,  yhat, label="Forecast")
    plt.legend()
    plt.title(f"Best {'ARIMAX' if X_te is not None else 'ARIMA'}{best_order} — Forecast vs Actual")
    plt.tight_layout(); plt.show()

    # Summaries
    print("\n=== Time Series Model selection & validation report ===")
    print({
        "model_type": 'ARIMAX' if X_te is not None else 'ARIMA',
        "csv_used": Path(csv_path).name,
        "n_obs": len(df),
        "train_obs": len(train),
        "test_obs": len(test),
        "best_order": best_order,
        "AIC": round(best_aic, 2),
        "Test_MAE": round(mae, 3),
        "Test_RMSE": round(rmse, 3),
        "Test_MAPE_%": round(float(mape) if np.isfinite(mape) else float('nan'), 2),
        "LjungBox_p_lag4": float(lb.loc[4, "lb_pvalue"]) if 4 in lb.index else np.nan,
        "LjungBox_p_lag8": float(lb.loc[8, "lb_pvalue"]) if 8 in lb.index else np.nan,
    })

    # Coefficients (intercept, AR/MA terms, and standardized exog betas)
    print(f"\n=== Best {'ARIMAX' if X_te is not None else 'ARIMA'} parameters (coefficients) ===")
    params = pd.Series(best_model.params, index=best_model.param_names)
    print(params)

else:
    print("No time series model could be fitted with the given orders.")


# =========================
# 6) Linear Regression (OLS) with significant factors
# =========================
# First OLS to identify significant factors
olsX_all = sm.add_constant(df[X_cols])
ols_all  = sm.OLS(y, olsX_all).fit()
ols_summary_all = pd.DataFrame({
    "term": ols_all.params.index,
    "coef": ols_all.params.values,
    "pvalue": ols_all.pvalues.values
})

print("\n=== Initial OLS coefficients (all factors) ===")
print(ols_summary_all.to_string(index=False))

# Select factors with p-value < 0.05 (excluding the constant)
significant_factors = ols_summary_all[
    (ols_summary_all["pvalue"] < 0.05) & (ols_summary_all["term"] != "const")
]["term"].tolist()

if not significant_factors:
    print("\nNo statistically significant factors found at p < 0.05.")
else:
    print(f"\nSignificant factors (p < 0.05): {significant_factors}")
    # Build and fit the final OLS model with significant factors
    olsX_sig = sm.add_constant(df[significant_factors])
    ols_sig  = sm.OLS(y, olsX_sig).fit()

    print("\n=== Final OLS Regression Model (significant factors only) ===")
    print(ols_sig.summary())


# =========================
# 7) Text Interpretation
# =========================
print("\n=== Interpretation (concise) ===")
print(f"- ADF p-value on EV_Adoption_Rate levels = {adf_p:.4f} "
      f"({'stationary' if adf_p<0.05 else 'non-stationary → using d=1 is appropriate'}).")

if best_model is not None:
    print(f"- Time Series Model: Selected {'ARIMAX' if X_te is not None else 'ARIMA'} order (p,d,q) = {best_order} with lowest AIC on train.")
    print(f"- Time Series Model: Out-of-sample (last {len(test)} quarters): "
          f"MAE={mae:.3f}, RMSE={rmse:.3f}, MAPE={float(mape):.2f}% "
          "(note: MAPE inflates when early-period y is very small).")
    print(f"- Time Series Model: Ljung–Box p-values (lag 4, 8): "
          f"{float(lb.loc[4, 'lb_pvalue']) if 4 in lb.index else np.nan:.3f}, "
          f"{float(lb.loc[8, 'lb_pvalue']) if 8 in lb.index else np.nan:.3f} "
          "→ if > 0.05, residual autocorrelation is not detected.")
else:
    print("- Time Series Model: No model could be fitted.")


if significant_factors:
    print(f"- OLS Model: Built using statistically significant factors at p < 0.05: {significant_factors}")
    # You can add interpretation of OLS coefficients here if desired
else:
    print("- OLS Model: No statistically significant factors found at p < 0.05 in the initial OLS run.")

print("- General Suggestions: try seasonal_order=(1,0,0,4) for quarterly seasonality in time series models; "
      "model log or growth rates to stabilize MAPE; consider lagged effects (distributed lags) "
      "and policy step dummies (e.g., FAME-II changes in 2021Q2 and 2023Q2) in both model types.")
