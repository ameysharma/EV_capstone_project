# EV Infrastructure Analysis Dashboard (India, 2022–2025)
# ------------------------------------------------------
# Usage:
#   1) pip install streamlit pandas numpy matplotlib plotly
#   2) streamlit run infra_dashboard.py
#
# Notes:
# - If Plotly isn't installed, the app will fallback to Matplotlib for charts.
# - Data is embedded below (states/UTs with yearly charging-station counts).

import os
import sys
import json
import math
import numpy as np
import pandas as pd
import streamlit as st

# Optional plotting libs (Plotly preferred; Matplotlib fallback)
_PLOTLY_OK = True
try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    _PLOTLY_OK = False
import matplotlib.pyplot as plt

# -----------------------------
# Data: EV charging stations by State/UT (2022–2025)
# -----------------------------
INFRASTRUCTURE_DATA = {
    'States': [
        'Karnataka', 'Maharashtra', 'Uttar Pradesh', 'Delhi', 'Tamil Nadu',
        'Kerala', 'Rajasthan', 'Madhya Pradesh', 'Gujarat', 'Telangana',
        'Haryana', 'West Bengal', 'Andhra Pradesh', 'Punjab', 'Odisha',
        'Bihar', 'Assam', 'Chhattisgarh', 'Jharkhand', 'Uttarakhand',
        'Jammu & Kashmir', 'Goa', 'Himachal Pradesh', 'Tripura', 'Manipur',
        'Meghalaya', 'Arunachal Pradesh', 'Puducherry', 'Nagaland', 'Chandigarh',
        'Mizoram', 'Sikkim', 'Dadra & Nagar Haveli and Daman & Diu',
        'Andaman and Nicobar Islands', 'Lakshadweep'
    ],
    '2025': [
        5880, 3746, 2137, 1951, 1524, 1288, 1250, 1054, 1008, 976,
        808, 791, 616, 607, 533, 394, 301, 300, 277, 202,
        158, 155, 95, 54, 50, 43, 42, 42, 36, 14,
        13, 11, 6, 4, 1
    ],
    '2024': [
        1041, 3079, 582, 1886, 643, 852, 500, 341, 476, 481,
        377, 318, 327, 158, 198, 124, 86, 149, 135, 76,
        47, 113, 44, 18, 17, 21, 9, 23, 6, 12,
        0, 2, 1, 3, 1
    ],
    '2023': [
        704, 660, 406, 1845, 441, 192, 254, 174, 195, 365,
        232, 189, 222, 126, 117, 83, 48, 46, 60, 48,
        24, 44, 27, 18, 16, 19, 9, 4, 6, 6,
        0, 1, 1, 3, 1
    ],
    '2022': [
        698, 660, 406, 539, 439, 192, 254, 174, 170, 271,
        230, 189, 222, 126, 117, 83, 48, 46, 60, 48,
        24, 44, 27, 18, 16, 19, 9, 4, 6, 6,
        0, 1, 1, 3, 1
    ]
}

YEARS = ['2022', '2023', '2024', '2025']

# -----------------------------
# Helpers
# -----------------------------
@st.cache_data
def load_infra_df():
    df = pd.DataFrame(INFRASTRUCTURE_DATA)
    for y in YEARS:
        df[y] = pd.to_numeric(df[y], errors='coerce')
    return df

def compute_growth(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['Growth_2022_2023_%'] = ((d['2023'] - d['2022']) / d['2022'] * 100).replace([np.inf, -np.inf], np.nan).round(2)
    d['Growth_2023_2024_%'] = ((d['2024'] - d['2023']) / d['2023'] * 100).replace([np.inf, -np.inf], np.nan).round(2)
    d['Growth_2024_2025_%'] = ((d['2025'] - d['2024']) / d['2024'] * 100).replace([np.inf, -np.inf], np.nan).round(2)
    d['Total_Growth_2022_2025_%'] = ((d['2025'] - d['2022']) / d['2022'] * 100).replace([np.inf, -np.inf], np.nan).round(2)
    return d

def kpi_block(label: str, value, help_text: str = ""):
    st.metric(label, value, help=help_text)

def plot_bar_top(df: pd.DataFrame, year: str, top_n: int = 10):
    dd = df.nlargest(top_n, year)[['States', year]].sort_values(year, ascending=True)
    if _PLOTLY_OK:
        fig = px.bar(dd, x=year, y='States', orientation='h', title=f"Top {top_n} States/UTs by Stations ({year})")
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(dd['States'], dd[year])
        ax.set_title(f"Top {top_n} States/UTs by Stations ({year})")
        ax.set_xlabel("Stations")
        st.pyplot(fig)

def plot_national_trend(df: pd.DataFrame):
    totals = {y: int(df[y].sum()) for y in YEARS}
    if _PLOTLY_OK:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(totals.keys()), y=list(totals.values()), mode='lines+markers', name='Total Stations'))
        fig.update_layout(title='National EV Charging Infrastructure Growth (2022–2025)',
                          xaxis_title='Year', yaxis_title='Total Stations')
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(list(totals.keys()), list(totals.values()), marker='o')
        ax.set_title('National EV Charging Infrastructure Growth (2022–2025)')
        ax.set_xlabel('Year')
        ax.set_ylabel('Total Stations')
        st.pyplot(fig)

def plot_growth_top(df: pd.DataFrame, col: str, top_n: int = 10):
    d = df.dropna(subset=[col]).nlargest(top_n, col)[['States', col]].sort_values(col, ascending=True)
    if _PLOTLY_OK:
        fig = px.bar(d, x=col, y='States', orientation='h', title=f"Top {top_n} by {col}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(d['States'], d[col])
        ax.set_title(f"Top {top_n} by {col}")
        ax.set_xlabel(col)
        st.pyplot(fig)

def regionize(df: pd.DataFrame) -> pd.DataFrame:
    region_map = {
        'South': ['Karnataka', 'Tamil Nadu', 'Kerala', 'Telangana', 'Andhra Pradesh', 'Puducherry', 'Lakshadweep', 'Andaman and Nicobar Islands'],
        'West': ['Maharashtra', 'Gujarat', 'Goa', 'Rajasthan', 'Dadra & Nagar Haveli and Daman & Diu'],
        'North': ['Delhi', 'Uttar Pradesh', 'Punjab', 'Haryana', 'Himachal Pradesh', 'Uttarakhand', 'Jammu & Kashmir', 'Chandigarh'],
        'East': ['West Bengal', 'Odisha', 'Jharkhand', 'Bihar', 'Assam'],
        'Central': ['Madhya Pradesh', 'Chhattisgarh'],
        'Northeast': ['Tripura', 'Manipur', 'Meghalaya', 'Arunachal Pradesh', 'Nagaland', 'Mizoram', 'Sikkim']
    }
    rows = []
    for region, states in region_map.items():
        row = {'Region': region}
        for y in YEARS:
            row[y] = int(df[df['States'].isin(states)][y].sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values('2025', ascending=False)

def download_button(df: pd.DataFrame, label: str, file_name: str):
    st.download_button(label, df.to_csv(index=False).encode('utf-8'), file_name, mime='text/csv')

# -----------------------------
# App UI
# -----------------------------
st.set_page_config(page_title="EV Infrastructure Dashboard", page_icon="⚡", layout="wide")

st.title("⚡ EV Charging Infrastructure — India (2022–2025)")
st.caption("Interactive dashboard for state-wise stations, growth, and regional distribution")

infra_df = load_infra_df()
growth_df = compute_growth(infra_df)

# Sidebar
st.sidebar.header("Filters & Options")
selected_year = st.sidebar.selectbox("Select Year", YEARS, index=len(YEARS)-1)
top_n = st.sidebar.slider("Top N states", min_value=5, max_value=20, value=10, step=1)
state_filter = st.sidebar.multiselect("Filter by States/UTs (optional)", options=infra_df['States'].tolist())
show_tables = st.sidebar.checkbox("Show tables", value=True)

# Main Filters
work_df = growth_df.copy()
if state_filter:
    work_df = work_df[work_df['States'].isin(state_filter)]

# KPIs
total_current = int(work_df[selected_year].sum())
total_2022 = int(work_df['2022'].sum())
overall_growth = ((total_current - total_2022) / total_2022 * 100) if total_2022 else 0.0
top_state_row = work_df.loc[work_df[selected_year].idxmax()] if len(work_df) else None

col1, col2, col3, col4 = st.columns(4)
with col1:
    kpi_block(f"Total Stations ({selected_year})", f"{total_current:,}")
with col2:
    kpi_block("Overall Growth vs 2022", f"{overall_growth:.1f}%")
with col3:
    kpi_block("States/UTs Covered", f"{len(work_df)}")
with col4:
    if top_state_row is not None:
        kpi_block("Top State", f"{top_state_row['States']} — {int(top_state_row[selected_year]):,}")
    else:
        kpi_block("Top State", "—")

st.markdown("---")

# Row 1: National Trend + Top N
c1, c2 = st.columns([1.1, 1.2])
with c1:
    st.subheader("National Growth Trend")
    plot_national_trend(work_df)
with c2:
    st.subheader(f"Leaders — {selected_year}")
    plot_bar_top(work_df, selected_year, top_n=top_n)

st.markdown("---")

# Row 2: Growth Leaders
st.subheader("Growth Leaders")
c3, c4, c5 = st.columns(3)
with c3:
    plot_growth_top(work_df, 'Growth_2022_2023_%', top_n=top_n)
with c4:
    plot_growth_top(work_df, 'Growth_2023_2024_%', top_n=top_n)
with c5:
    plot_growth_top(work_df, 'Growth_2024_2025_%', top_n=top_n)

st.markdown("---")

# Row 3: Regional Summary
st.subheader("Regional Distribution ")
region_df = regionize(work_df)
if _PLOTLY_OK:
    # Sort for better bar chart visualization
    region_df_sorted = region_df.sort_values(selected_year, ascending=False)
    fig = px.bar(
        region_df_sorted,
        x='Region',
        y=selected_year,
        title=f"Infrastructure Count by Region — {selected_year}",
        labels={selected_year: 'Number of Stations', 'Region': 'Region'},
        text=selected_year
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(xaxis_title="Region", yaxis_title="Number of Stations")
    st.plotly_chart(fig, use_container_width=True)
else:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(region_df[selected_year].values, labels=region_df['Region'].values, autopct='%1.1f%%', startangle=90)
    ax.set_title(f"Regional Share — {selected_year}")
    st.pyplot(fig)
if show_tables:
    st.markdown("### Data Tables")
    st.dataframe(work_df.sort_values(selected_year, ascending=False), use_container_width=True)
    st.dataframe(region_df.sort_values(selected_year, ascending=False), use_container_width=True)

st.markdown("---")

# Downloads
st.subheader("Download Data")
c6, c7 = st.columns(2)
with c6:
    download_button(work_df, "⬇️ Download State-level Table (CSV)", f"ev_infrastructure_states_{selected_year}.csv")
with c7:
    download_button(region_df, "⬇️ Download Regional Table (CSV)", f"ev_infrastructure_regions_{selected_year}.csv")

st.caption("Tip: Edit the region mapping in code (regionize()) to match your reporting needs.")
