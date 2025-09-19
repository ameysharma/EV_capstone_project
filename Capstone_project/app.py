import streamlit as st
import pandas as pd
import plotly.express as px
import os

# =====================
# Custom CSS for Professional Look
# =====================
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fa;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stDataFrame {
        background-color: #fff;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(44,62,80,0.07);
    }
    .stPlotlyChart {
        background-color: #fff;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(44,62,80,0.07);
        padding: 1rem;
    }
    /* Sidebar custom styles */
    section[data-testid="stSidebar"] {
        background: #111 !important;
        color: #fff !important;
    }
    .sidebar-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #fff !important;
        margin-bottom: 1.5rem;
    }
    /* Make all sidebar text white */
    section[data-testid="stSidebar"] * {
        color: #fff !important;
    }
    /* Make radio/checkbox backgrounds dark for contrast */
    section[data-testid="stSidebar"] .stRadio, section[data-testid="stSidebar"] .stCheckbox {
        background: #222 !important;
        border-radius: 6px;
    }
    </style>
""", unsafe_allow_html=True)

# =====================
# File Paths
# =====================
DATA_DIR = "data"
FILE_MAP = {
    "2W": os.path.join(DATA_DIR, "EV_Penetration_by_State-Year-Month_2WH.xlsx"),
    "3W": os.path.join(DATA_DIR, "3W_EV_Penetration_by_State-Year-Month.xlsx"),
    "4W": os.path.join(DATA_DIR, "4W_Cars_EV_Penetration_by_State-Year-Month.csv"),
}

# =====================
# Column Mapping
# =====================
COLUMN_MAP = {
    "2W": {
        "EV_Registrations": "EV_Reg",
        "Total_Registrations": "Total 2WH_Reg"
    },
    "3W": {
        "EV_Registrations": "EV Reg 3WH",
        "Total_Registrations": "Total Reg 3WH"
    },
    "4W": {
        "EV_Registrations": "EV Reg Car",
        "Total_Registrations": "Total Reg Car"
    }
}

# =====================
# Data Loader
# =====================
@st.cache_data
def load_data(vehicle_type: str):
    path = FILE_MAP[vehicle_type]

    # Load file
    if vehicle_type == "4W":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    # Rename columns to standard format
    col_map = COLUMN_MAP[vehicle_type]
    df = df.rename(columns={
        col_map["EV_Registrations"]: "EV_Registrations",
        col_map["Total_Registrations"]: "Total_Registrations"
    })

    # Ensure Year and Month are numeric
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Month"] = pd.to_numeric(df["Month"], errors="coerce")

    # Compute penetration if missing
    if "EV_Penetration_%" not in df.columns:
        df["EV_Penetration_%"] = (df["EV_Registrations"] / df["Total_Registrations"] * 100).round(2)

    # Compute yearly penetration by state
    p_state_year = (
        df.groupby(["State", "Year"], as_index=False)
        .agg({"EV_Registrations": "sum", "Total_Registrations": "sum"})
        .assign(Penetration_pct=lambda x: (x["EV_Registrations"] / x["Total_Registrations"] * 100).round(2))
    )

    # Compute national totals by year
    totals_by_year = (
        df.groupby("Year", as_index=False)
        .agg({"EV_Registrations": "sum", "Total_Registrations": "sum"})
        .assign(Penetration_pct=lambda x: (x["EV_Registrations"] / x["Total_Registrations"] * 100).round(2))
    )

    return df, p_state_year, totals_by_year

# =====================
# Streamlit App
# =====================
st.set_page_config(
    page_title="EV Penetration Dashboard",
    layout="wide",
    page_icon="🚗"
)

# Sidebar navigation
st.sidebar.markdown('<div class="sidebar-title">EV Dashboard Navigation</div>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Go to",
    ["EV Adoption Analysis", "Policy Adoption Analysis", "EV Infrastructure Analysis", "Modeling Analysis", "Sentiment Analysis"],
    index=0,
    label_visibility="collapsed"
)
if page == "Sentiment Analysis":
    st.header("EV Sentiment Analysis")
    import importlib.util
    import sys
    sentiment_path = os.path.join(os.path.dirname(__file__), "sentiment_dashboard.py")
    spec_sent = importlib.util.spec_from_file_location("sentiment_dashboard", sentiment_path)
    sentiment_dashboard = importlib.util.module_from_spec(spec_sent)
    sys.modules["sentiment_dashboard"] = sentiment_dashboard
    spec_sent.loader.exec_module(sentiment_dashboard)
if page == "Modeling Analysis":

    st.header("Modeling Analysis")
    st.markdown("<hr>", unsafe_allow_html=True)
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    from statsmodels.tsa.stattools import adfuller, acf, pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler
    import statsmodels.api as sm
    import plotly.express as px
    import plotly.graph_objects as go

    # Load dataset
    csv_path = "data1/ev_india_regression_dataset.csv"
    df = pd.read_csv(csv_path)
    def quarter_to_month(q):
        return {"Q1":1, "Q2":4, "Q3":7, "Q4":10}[q]
    df["month"] = df["Quarter"].map(quarter_to_month)
    df["date"]  = pd.to_datetime(dict(year=df["Year"], month=df["month"], day=1))
    df = df.sort_values("date").set_index("date").drop(columns=["month"])
    for c in df.columns:
        if c in ["Year", "Quarter"]:
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Dynamic variable selection
    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and col not in ["Year", "Quarter"]]
    default_y = "EV_Adoption_Rate" if "EV_Adoption_Rate" in numeric_cols else numeric_cols[0]
    y_col = st.selectbox("Select Dependent Variable (Y)", options=numeric_cols, index=numeric_cols.index(default_y), key="modeling_y")
    X_options = [col for col in numeric_cols if col != y_col]
    default_X = [v for v in ["Budget Constraints Index", "Charging Infrastructure Count", "Charging Speed (kW)"] if v in X_options]
    X_cols = st.multiselect(
        "Select Independent Variables (X)",
        options=X_options,
        default=default_X if default_X else X_options,
        key="modeling_x"
    )
    y = df[y_col].astype(float)


    # --- Section 1: Linear Regression ---
    st.subheader("1. Linear Regression (OLS) with Significant Factors")
    if len(X_cols) == 0:
        st.warning("Please select at least one independent variable.")
    else:
        corrs_table = pd.DataFrame({
            "feature": X_cols,
            "pearson_corr_with_y": [y.corr(df[c]) for c in X_cols]
        }).sort_values("pearson_corr_with_y", ascending=False)
        st.markdown(f"**Bivariate Pearson correlations with {y_col}:**")
        st.table(corrs_table)
        for c in X_cols:
            with st.expander(f"Scatter: {y_col} vs {c}"):
                fig = px.scatter(df, x=c, y=y_col, title=f"{y_col} vs {c}")
                st.plotly_chart(fig, use_container_width=True)
        olsX_all = sm.add_constant(df[X_cols])
        ols_all  = sm.OLS(y, olsX_all).fit()
        ols_summary_all = pd.DataFrame({
            "term": ols_all.params.index,
            "coef": ols_all.params.values,
            "pvalue": ols_all.pvalues.values
        })
        st.markdown("**Initial OLS coefficients (all factors):**")
        st.table(ols_summary_all)
        significant_factors = ols_summary_all[
            (ols_summary_all["pvalue"] < 0.05) & (ols_summary_all["term"] != "const")
        ]["term"].tolist()
        if not significant_factors:
            st.warning("No statistically significant factors found at p < 0.05.")
        else:
            st.success(f"Significant factors (p < 0.05): {significant_factors}")
            olsX_sig = sm.add_constant(df[significant_factors])
            ols_sig  = sm.OLS(y, olsX_sig).fit()
            with st.expander("Final OLS Regression Model (significant factors only)"):
                import io
                import re
                summary_html = ols_sig.summary().as_html()
                # Remove font tags for Streamlit compatibility
                summary_html = re.sub(r'<font[^>]*>', '', summary_html)
                summary_html = summary_html.replace('</font>', '')
                st.markdown(summary_html, unsafe_allow_html=True)

    # --- Section 2: Time Series ---
    st.subheader("2. Time Series Modeling (ARIMAX)")
    adf_stat, adf_p, _, _, adf_crit, _ = adfuller(y.dropna(), autolag="AIC")
    st.markdown(f"**ADF statistic:** `{adf_stat:.4f}`  ", unsafe_allow_html=True)
    st.markdown(f"**ADF p-value:** `{adf_p:.4f}`  ", unsafe_allow_html=True)
    st.markdown(f"**ADF critical values:** `{adf_crit}`  ", unsafe_allow_html=True)
    st.line_chart(y, use_container_width=True)
    st.markdown("**STL Decomposition (Trend, Seasonality, Remainder):**")
    st.line_chart(STL(y, period=4, robust=True).fit().trend, use_container_width=True)
    st.line_chart(STL(y, period=4, robust=True).fit().seasonal, use_container_width=True)
    st.line_chart(STL(y, period=4, robust=True).fit().resid, use_container_width=True)
    diff_y = y.diff().dropna()
    nl = max(2, min(12, len(diff_y)-1))
    acf_vals = acf(diff_y, nlags=nl, fft=False)
    pacf_vals = pacf(diff_y, nlags=nl)
    st.markdown("**ACF of differenced series:**")
    st.bar_chart(acf_vals)
    st.markdown("**PACF of differenced series:**")
    st.bar_chart(pacf_vals)
    test_h = min(6, int(len(df) * 0.25) if len(df) >= 8 else 2)
    train = df.iloc[:-test_h].copy()
    test  = df.iloc[-test_h:].copy()
    y_tr, y_te = train["EV_Adoption_Rate"], test["EV_Adoption_Rate"]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[X_cols])
    X_te = scaler.transform(test[X_cols])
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
                best_model = r
        except Exception as e:
            pass
    if best_model is None:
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
                X_te = None
                st.warning("ARIMAX failed, falling back to ARIMA.")
            else:
                st.error("ARIMAX/ARIMA fit failed for all candidate orders. Check data length and NaNs.")
        except:
            st.error("ARIMAX/ARIMA fit failed for all candidate orders. Check data length and NaNs.")
    if best_model is not None:
        if X_te is not None:
            pred  = best_model.get_forecast(steps=len(test), exog=X_te)
        else:
            pred  = best_model.get_forecast(steps=len(test))
        yhat  = pred.predicted_mean
        mae  = mean_absolute_error(y_te, yhat)
        rmse = mean_squared_error(y_te, yhat)
        mape = (np.abs((y_te - yhat) / y_te.replace(0, np.nan))).dropna().mean() * 100
        resid = best_model.resid.dropna()
        lb = acorr_ljungbox(resid, lags=[4,8], return_df=True)
        with st.expander("Forecast vs Actual Plot & Model Details"):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=train.index, y=y_tr, mode='lines', name='Train'))
            fig.add_trace(go.Scatter(x=test.index, y=y_te, mode='lines', name='Test'))
            fig.add_trace(go.Scatter(x=test.index, y=yhat, mode='lines', name='Forecast'))
            fig.update_layout(title=f"Best {'ARIMAX' if X_te is not None else 'ARIMA'}{best_order} — Forecast vs Actual")
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("**Model summary:**")
            st.json({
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
            st.markdown("**Model coefficients:**")
            st.table(pd.Series(best_model.params, index=best_model.param_names))
    else:
        st.warning("No time series model could be fitted with the given orders.")

    st.subheader("Interpretation (Concise)")
    st.write(f"ADF p-value on EV_Adoption_Rate levels = {adf_p:.4f} "
             f"({'stationary' if adf_p<0.05 else 'non-stationary → using d=1 is appropriate'}).")
    if best_model is not None:
        st.write(f"Time Series Model: Selected {'ARIMAX' if X_te is not None else 'ARIMA'} order (p,d,q) = {best_order} with lowest AIC on train.")
        st.write(f"Time Series Model: Out-of-sample (last {len(test)} quarters): "
                 f"MAE={mae:.3f}, RMSE={rmse:.3f}, MAPE={float(mape):.2f}% "
                 "(note: MAPE inflates when early-period y is very small).")
        st.write(f"Time Series Model: Ljung–Box p-values (lag 4, 8): "
                 f"{float(lb.loc[4, 'lb_pvalue']) if 4 in lb.index else np.nan:.3f}, "
                 f"{float(lb.loc[8, 'lb_pvalue']) if 8 in lb.index else np.nan:.3f} "
                 "→ if > 0.05, residual autocorrelation is not detected.")
    else:
        st.write("Time Series Model: No model could be fitted.")
    if significant_factors:
        st.write(f"OLS Model: Built using statistically significant factors at p < 0.05: {significant_factors}")
    else:
        st.write("OLS Model: No statistically significant factors found at p < 0.05 in the initial OLS run.")
    st.write("General Suggestions: try seasonal_order=(1,0,0,4) for quarterly seasonality in time series models; "
             "model log or growth rates to stabilize MAPE; consider lagged effects (distributed lags) "
             "and policy step dummies (e.g., FAME-II changes in 2021Q2 and 2023Q2) in both model types.")

# Central header and filter controls
st.markdown(
    """
    <div style="display: flex; align-items: center; gap: 1rem;">
        <div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)



if page == "EV Adoption Analysis":
    st.header("EV Adoption Analysis")
    import statsmodels.api as sm
    vehicle_type = st.selectbox(
        "Select Vehicle Type",
        ["ALL", "2W", "3W", "4W"],
        key="adoption_vehicle_type"
    )
    if vehicle_type == "ALL":
        dfs, p_state_years, totals_by_years = [], [], []
        for vt in ["2W", "3W", "4W"]:
            dfi, psi, tyi = load_data(vt)
            dfi["Vehicle_Type"] = vt
            psi["Vehicle_Type"] = vt
            tyi["Vehicle_Type"] = vt
            dfs.append(dfi)
            p_state_years.append(psi)
            totals_by_years.append(tyi)
        df = pd.concat(dfs, ignore_index=True)
        p_state_year = pd.concat(p_state_years, ignore_index=True)
        totals_by_year = pd.concat(totals_by_years, ignore_index=True)
        # Group for all types
        p_state_year = (
            p_state_year.groupby(["State", "Year"], as_index=False)
            .agg({"EV_Registrations": "sum", "Total_Registrations": "sum"})
            .assign(Penetration_pct=lambda x: (x["EV_Registrations"] / x["Total_Registrations"] * 100).round(2))
        )
        totals_by_year = (
            totals_by_year.groupby(["Year"], as_index=False)
            .agg({"EV_Registrations": "sum", "Total_Registrations": "sum"})
            .assign(Penetration_pct=lambda x: (x["EV_Registrations"] / x["Total_Registrations"] * 100).round(2))
        )
    else:
        df, p_state_year, totals_by_year = load_data(vehicle_type)

    # Year filter
    year_options = sorted(totals_by_year["Year"].unique())
    selected_year = st.selectbox("Select Year", year_options, index=len(year_options)-1, key="adoption_year")

    # Filtered data for selected year
    filtered_totals = totals_by_year[totals_by_year["Year"] == selected_year]
    filtered_p_state_year = p_state_year[p_state_year["Year"] == selected_year]

    # KPIs
    st.markdown("#### 🚦 Key Metrics")
    col1, col2, col3 = st.columns(3)
    prev_year = selected_year - 1
    latest_row = filtered_totals
    prev_row = totals_by_year[totals_by_year["Year"] == prev_year]
    latest_pen = float(latest_row["Penetration_pct"].values[0]) if not latest_row.empty else 0
    prev_pen = float(prev_row["Penetration_pct"].values[0]) if not prev_row.empty else 0
    pen_delta = latest_pen - prev_pen
    latest_ev = int(latest_row["EV_Registrations"].values[0]) if not latest_row.empty else 0
    prev_ev = int(prev_row["EV_Registrations"].values[0]) if not prev_row.empty else 0
    ev_delta = latest_ev - prev_ev
    latest_total = int(latest_row["Total_Registrations"].values[0]) if not latest_row.empty else 0
    prev_total = int(prev_row["Total_Registrations"].values[0]) if not prev_row.empty else 0
    total_delta = latest_total - prev_total
    col1.metric("EV Penetration (%)", f"{latest_pen:.2f}", f"{pen_delta:+.2f} vs {prev_year}")
    col2.metric("EV Registrations", f"{latest_ev:,}", f"{ev_delta:+,} vs {prev_year}")
    # Average Volume Per Month for EV Registrations
    months = 12 if selected_year < 2025 else 7 if selected_year == 2025 else 0
    avpm_ev = latest_ev / months if months else 0
    prev_months = 12 if prev_year < 2025 else 7 if prev_year == 2025 else 0
    prev_avpm_ev = prev_ev / prev_months if prev_months else 0
    avpm_ev_delta = avpm_ev - prev_avpm_ev
    col2.markdown(f"<span style='font-size:1.1em;color:#1976d2;'>AVPM: <b>{avpm_ev:,.0f}</b></span>", unsafe_allow_html=True)
    avpm_ev_pct = (avpm_ev_delta / prev_avpm_ev * 100) if prev_avpm_ev else 0
    avpm_ev_color = '#388e3c' if avpm_ev_pct >= 0 else '#d32f2f'
    col2.markdown(f"<span style='font-size:0.85em;color:{avpm_ev_color};'>Growth: <b>{avpm_ev_pct:+.1f}% vs {prev_year}</b></span>", unsafe_allow_html=True)
    col3.metric("Total Registrations", f"{latest_total:,}", f"{total_delta:+,} vs {prev_year}")
    # Average Volume Per Month for Total Registrations
    avpm_total = latest_total / months if months else 0
    prev_avpm_total = prev_total / prev_months if prev_months else 0
    avpm_total_delta = avpm_total - prev_avpm_total
    col3.markdown(f"<span style='font-size:1.1em;color:#1976d2;'>AVPM: <b>{avpm_total:,.0f}</b></span>", unsafe_allow_html=True)
    avpm_total_pct = (avpm_total_delta / prev_avpm_total * 100) if prev_avpm_total else 0
    avpm_total_color = '#388e3c' if avpm_total_pct >= 0 else '#d32f2f'
    col3.markdown(f"<span style='font-size:0.85em;color:{avpm_total_color};'>Growth: <b>{avpm_total_pct:+.1f}% vs {prev_year}</b></span>", unsafe_allow_html=True)

    # ---- Two charts in one row ----
    st.markdown("#### 📊 EV Penetration Trends")
    chart_col1, chart_col2 = st.columns(2)

    # National EV Penetration by Year (show all years)
    with chart_col1:
        st.markdown("**National EV Penetration by Year**")
        # AVPM for Penetration: show as is (percentage)
        fig_nat = px.line(
            totals_by_year,
            x="Year",
            y="Penetration_pct",
            markers=True,
            title=None,
            labels={"Penetration_pct": "Penetration (%)"},
            color_discrete_sequence=["#1976d2"]
        )
        fig_nat.update_traces(line=dict(width=3))
        fig_nat.update_layout(
            plot_bgcolor="#fff",
            paper_bgcolor="#fff",
            font=dict(family="Segoe UI, sans-serif", size=14),
            margin=dict(l=20, r=20, t=20, b=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig_nat, use_container_width=True)

    # Top 5 States by EV Penetration (Selected Year)
    with chart_col2:
        st.markdown(f"**Top 5 States by EV Penetration ({selected_year})**")
        top5 = (
            filtered_p_state_year
            .sort_values("Penetration_pct", ascending=False)
            .head(5)
        )
        fig_top5 = px.bar(
            top5,
            x="State",
            y="Penetration_pct",
            color="State",
            text="Penetration_pct",
            labels={"Penetration_pct": "Penetration (%)"},
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig_top5.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        fig_top5.update_layout(
            showlegend=False,
            yaxis=dict(title="Penetration (%)"),
            plot_bgcolor="#fff",
            paper_bgcolor="#fff",
            font=dict(family="Segoe UI, sans-serif", size=14),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_top5, use_container_width=True)

    # Top 5 States by EV Registration Volume (Selected Year)

    # ---- New row: Side-by-side comparison of EV vs Total Registrations ----
    # Prepare Top 5 by Total Vehicle Registrations before columns
    months = 12 if selected_year < 2025 else 7 if selected_year == 2025 else 0
    top5_total = (
        filtered_p_state_year
        .sort_values("Total_Registrations", ascending=False)
        .head(5)
    ).copy()
    top5_total["Total_AVPM"] = top5_total["Total_Registrations"] / months if months else 0
    fig_top5_total = px.bar(
        top5_total,
        x="State",
        y="Total_AVPM",
        color="State",
        text="Total_AVPM",
        labels={"Total_AVPM": "Total Vehicle AVPM"},
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_top5_total.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
    # Add penetration percentage annotation above each bar
    for i, row in top5_total.iterrows():
        fig_top5_total.add_annotation(
            x=row["State"],
            y=row["Total_AVPM"] + max(top5_total["Total_AVPM"]) * 0.10,
            text=f" {row['Penetration_pct']:.2f}%",
            showarrow=False,
            font=dict(color="#1976d2", size=13, family="Segoe UI, sans-serif"),
            xanchor="center",
            yanchor="bottom"
        )
    fig_top5_total.update_layout(
        showlegend=False,
        yaxis=dict(title="Total Vehicle AVPM"),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        font=dict(family="Segoe UI, sans-serif", size=14),
        margin=dict(l=20, r=20, t=20, b=20)
    )

    comp_col1, comp_col2 = st.columns([1, 1], gap="large")
    # Compute Top 5 by EV Registrations for comparison row only
    top5_volume = (
        filtered_p_state_year
        .sort_values("EV_Registrations", ascending=False)
        .head(5)
    ).copy()
    top5_volume["EV_AVPM"] = top5_volume["EV_Registrations"] / months if months else 0
    fig_top5_volume = px.bar(
        top5_volume,
        x="State",
        y="EV_AVPM",
        color="State",
        text="EV_AVPM",
        labels={"EV_AVPM": "EV AVPM"},
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_top5_volume.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
    fig_top5_volume.update_layout(
        showlegend=False,
        yaxis=dict(title="EV AVPM"),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        font=dict(family="Segoe UI, sans-serif", size=14),
        margin=dict(l=20, r=20, t=20, b=20)
    )
    with comp_col1:
        st.markdown(f"#### Top 5 States by EV Registrations ({selected_year})")
        # Calculate coverage percentage for EV Registrations
        total_ev_selected_year = filtered_p_state_year["EV_Registrations"].sum()
        top5_ev_sum = top5_volume["EV_Registrations"].sum()
        coverage_ev_pct = (top5_ev_sum / total_ev_selected_year * 100) if total_ev_selected_year else 0
        st.markdown(f"<span style='font-size:0.95em;color:#555;'>These 5 states cover <b>{coverage_ev_pct:.1f}%</b> of total EV volumes of all states</span>", unsafe_allow_html=True)
        st.plotly_chart(fig_top5_volume, use_container_width=True, key="top5_ev_volume_comp")

    with comp_col2:
        st.markdown(f"#### Top 5 States by Total Vehicle Registrations ({selected_year})")
        # Calculate coverage percentage for Total Vehicle Registrations
        total_reg_selected_year = filtered_p_state_year["Total_Registrations"].sum()
        top5_total_sum = top5_total["Total_Registrations"].sum()
        coverage_total_pct = (top5_total_sum / total_reg_selected_year * 100) if total_reg_selected_year else 0
        st.markdown(f"<span style='font-size:0.95em;color:#555;'>These 5 states cover <b>{coverage_total_pct:.1f}%</b> of total vehicle volumes of all states</span>", unsafe_allow_html=True)
        st.plotly_chart(fig_top5_total, use_container_width=True, key="top5_total_volume_comp")

    # ---- Two more charts in one row ----
    st.markdown("#### 🚀 EV Penetration Trends Top 5 States")
    chart_col3, chart_col4 = st.columns(2)

    # Top 5 States with Highest Increase in Penetration
    with chart_col3:
        st.markdown("**YoY EV Penetration Trend (Top 5 States)**")
        penetration_change = (
            p_state_year.groupby("State")
            .agg(first_year=("Year", "min"), last_year=("Year", "max"))
            .reset_index()
        )
        penetration_change = penetration_change.merge(
            p_state_year[["State", "Year", "Penetration_pct"]],
            left_on=["State", "first_year"],
            right_on=["State", "Year"],
            how="left"
        ).rename(columns={"Penetration_pct": "Penetration_First_Year"}).drop(columns=["Year"])
        penetration_change = penetration_change.merge(
            p_state_year[["State", "Year", "Penetration_pct"]],
            left_on=["State", "last_year"],
            right_on=["State", "Year"],
            how="left"
        ).rename(columns={"Penetration_pct": "Penetration_Last_Year"}).drop(columns=["Year"])
        penetration_change["Penetration_Change"] = penetration_change["Penetration_Last_Year"] - penetration_change["Penetration_First_Year"]
        top5_increase_states = penetration_change.sort_values("Penetration_Change", ascending=False).head(5)["State"].tolist()

        top5_increase_data = p_state_year[p_state_year["State"].isin(top5_increase_states)]

        fig_increase = px.line(
            top5_increase_data,
            x="Year",
            y="Penetration_pct",
            color="State",
            markers=True,
            labels={"Penetration_pct": "Penetration (%)"},
            title=None,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_increase.update_traces(line=dict(width=3))
        fig_increase.update_layout(
            plot_bgcolor="#fff",
            paper_bgcolor="#fff",
            font=dict(family="Segoe UI, sans-serif", size=14),
            margin=dict(l=20, r=20, t=20, b=20),
            legend_title_text="State",
            hovermode="x unified"
        )
        st.plotly_chart(fig_increase, use_container_width=True)

    # State-Wise EV Penetration by Year
    with chart_col4:
        st.markdown("**State-Wise EV Penetration by Year**")
        state_choice = st.selectbox("Select a State", sorted(p_state_year["State"].unique()), key="adoption_state")
        fig_state = px.line(
            p_state_year[p_state_year["State"] == state_choice],
            x="Year",
            y="Penetration_pct",
            markers=True,
            title=None,
            labels={"Penetration_pct": "Penetration (%)"},
            color_discrete_sequence=["#43a047"]
        )
        fig_state.update_traces(line=dict(width=3))
        fig_state.update_layout(
            plot_bgcolor="#fff",
            paper_bgcolor="#fff",
            font=dict(family="Segoe UI, sans-serif", size=14),
            margin=dict(l=20, r=20, t=20, b=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig_state, use_container_width=True)


    # ---- Raw Data Preview ----
    with st.expander("🔍 Show Raw Data Preview"):
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)

elif page == "Policy Adoption Analysis":
    # ...existing code...
    st.header("Policy Adoption Analysis")
    st.markdown(
        """
        <div style="background: #eaf1fb; border-radius: 8px; padding: 1.5rem; margin-bottom: 1rem;">
            <b>EV Policy Impact Analysis:</b> Explore how EV penetration has improved across years in top 5 states and compare global policy approaches.
        </div>
        """,
        unsafe_allow_html=True
    )

    india_tab, intl_tab, policy_tab = st.tabs(["🇮🇳 India Analysis", "🌍 International Observations", "📋 EV Policy Comparison Summary"])

    with india_tab:
        try:
            vehicle_type = st.selectbox(
                "Select Vehicle Type",
                ["ALL", "2W", "3W", "4W"],
                key="india_policy_vehicle_type"
            )
            if vehicle_type == "ALL":
                # Aggregate all vehicle types
                dfs, p_state_years, totals_by_years = [], [], []
                for vt in ["2W", "3W", "4W"]:
                    dfi, psi, tyi = load_data(vt)
                    dfi["Vehicle_Type"] = vt
                    psi["Vehicle_Type"] = vt
                    tyi["Vehicle_Type"] = vt
                    dfs.append(dfi)
                    p_state_years.append(psi)
                    totals_by_years.append(tyi)
                df = pd.concat(dfs, ignore_index=True)
                p_state_year = pd.concat(p_state_years, ignore_index=True)
                totals_by_year = pd.concat(totals_by_years, ignore_index=True)
                # Group by State, Year for all types
                p_state_year = (
                    p_state_year.groupby(["State", "Year"], as_index=False)
                    .agg({"EV_Registrations": "sum", "Total_Registrations": "sum"})
                    .assign(Penetration_pct=lambda x: (x["EV_Registrations"] / x["Total_Registrations"] * 100).round(2))
                )
            else:
                df, p_state_year, totals_by_year = load_data(vehicle_type)
            st.markdown("#### 📋 Year-wise EV Penetration (%) for Top 10 States (Heatmap)")
            # Find top 10 states by latest year penetration
            # Sort by 2025 highest to lowest
            sort_year = 2025
            top10_states = (
                p_state_year[p_state_year["Year"] == sort_year]
                .sort_values("Penetration_pct", ascending=False)
                .head(10)["State"]
                .tolist()
            )
            top10_data = p_state_year[p_state_year["State"].isin(top10_states)]
            # Sort states by 2025 penetration (highest to lowest, top to bottom)
            state_order = (
                top10_data[top10_data["Year"] == sort_year]
                .sort_values("Penetration_pct", ascending=False)["State"]
                .tolist()[::-1]  # reverse to make highest at top
            )
            pivot_df = top10_data.pivot(index="State", columns="Year", values="Penetration_pct")
            pivot_df = pivot_df.loc[state_order]
            import plotly.graph_objects as go
            min_pen = float(pivot_df.min().min()) if not pivot_df.empty else 0
            max_pen = float(pivot_df.max().max()) if not pivot_df.empty else 100
            fig_heatmap = go.Figure()
            fig_heatmap.add_trace(go.Heatmap(
                z=pivot_df.values,
                x=pivot_df.columns,
                y=pivot_df.index,
                colorscale='Viridis',
                colorbar=dict(title='Penetration (%)'),
                zmin=min_pen,
                zmax=max_pen,
                showscale=True
            ))
            # Add text annotations for each cell
            for i, state in enumerate(pivot_df.index):
                for j, year in enumerate(pivot_df.columns):
                    val = pivot_df.iloc[i, j]
                    if pd.notnull(val):
                        fig_heatmap.add_annotation(
                            x=year,
                            y=state,
                            text=f"{val:.2f}",
                            showarrow=False,
                            font=dict(color="white", size=12, family="Segoe UI, sans-serif"),
                            xanchor="center",
                            yanchor="middle"
                        )
            fig_heatmap.update_layout(
                xaxis_title='Year',
                yaxis_title='State',
                font=dict(family="Segoe UI, sans-serif", size=14),
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        except Exception as e:
            st.error(f"⚠️ Error loading India policy analysis data: {e}")

    with policy_tab:
        st.markdown("#### EV Policy Comparison Summary")
        import pandas as pd
        policy_path = "data1/EV_Policy_Comparison.xlsx"
        try:
            policy_df = pd.read_excel(policy_path)
            st.markdown("**Columns:** " + ", ".join(policy_df.columns))
            st.dataframe(policy_df, use_container_width=True)
            st.markdown(f"**Total Policies:** {len(policy_df)}")
            num_cols = policy_df.select_dtypes(include='number').columns
            if len(num_cols) > 0:
                st.markdown("**Numeric Summary:**")
                st.table(policy_df[num_cols].describe().T)
            else:
                st.info("No numeric columns to summarize.")
        except Exception as e:
            st.error(f"Could not load policy comparison file: {e}")
       
    with intl_tab:
        try:
            st.markdown("#### 🌐 Global Policy & Penetration Timeline")
            timeseries_path = os.path.join(DATA_DIR, "Global_EV_Policy_Timeseries.csv")
            timeseries_df = pd.read_csv(timeseries_path)

            countries = timeseries_df["Country"].unique().tolist()
            selected_countries = st.multiselect(
                "Select countries to compare", countries, default=["India", "China", "US", "Europe", "UK"], key="intl_countries"
            )
            filtered_ts = timeseries_df[timeseries_df["Country"].isin(selected_countries)]

            fig_timeline = px.line(
                filtered_ts,
                x="Year",
                y="EV_Penetration(%)",
                color="Country",
                markers=True,
                labels={"EV_Penetration(%)": "EV Penetration (%)"},
                hover_data=["Policy_Incentives"],
                title="EV Penetration and Policy Incentives Timeline"
            )
            fig_timeline.update_traces(line=dict(width=3))
            fig_timeline.update_layout(
                plot_bgcolor="#fff",
                paper_bgcolor="#fff",
                font=dict(family="Segoe UI, sans-serif", size=14),
                margin=dict(l=20, r=20, t=40, b=20),
                legend_title_text="Country",
                hovermode="x unified"
            )
            st.plotly_chart(fig_timeline, use_container_width=True)

            st.markdown("#### 🗂️ Deep Dive: Policy Incentives & Penetration")
            for country in selected_countries:
                country_df = filtered_ts[filtered_ts["Country"] == country]
                with st.expander(f"{country} Policy Timeline & Impact", expanded=(country==selected_countries[0])):
                    for _, row in country_df.iterrows():
                        st.markdown(f"**Year:** {int(row['Year'])}")
                        st.markdown(f"- **Incentives/Policy:** {row['Policy_Incentives']}")
                        st.markdown(f"- **EV Penetration (%):** {row['EV_Penetration(%)']}")
                        st.markdown("---")

            st.markdown("#### 🌍 Global EV Policy Comparison Table")
            global_policy_path = os.path.join(DATA_DIR, "Global_EV_Policy_Comparison.csv")
            global_policy_df = pd.read_csv(global_policy_path)
            st.dataframe(global_policy_df, use_container_width=True, hide_index=True)

            # ...existing code...

            st.info(
                "This section shows how policy incentives and EV penetration have evolved over time for major countries. "
                "Hover over the timeline chart to see policy details for each year and country. "
                "The tables below provide a detailed view of policy actions and a summary comparison."
            )
        except Exception as e:
            st.error(f"⚠️ Error loading international policy analysis data: {e}")
elif page == "EV Infrastructure Analysis":
    # Integrate infra_dashboard.py logic
    import importlib.util
    import sys
    infra_path = os.path.join(os.path.dirname(__file__), "infra_dashboard.py")
    spec = importlib.util.spec_from_file_location("infra_dashboard", infra_path)
    infra_dashboard = importlib.util.module_from_spec(spec)
    sys.modules["infra_dashboard"] = infra_dashboard
    spec.loader.exec_module(infra_dashboard)