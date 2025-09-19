import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import json

st.set_page_config(page_title="EV Sentiment Dashboard", page_icon="📰", layout="wide")
st.title("📰 EV Sentiment Analysis — Dynamic Dashboard")
st.caption("Major sentiment analysis for EV articles/posts (2019–2025)")

# Data path
DATA_PATH = "data1/ev_articles_posts_2019_2025_50rows.csv"

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    # Normalize columns
    df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce")
    df = df.dropna(subset=["post_date", "description", "source"])
    df["description"] = df["description"].astype(str)
    df["source"] = df["source"].astype(str)
    if "title" in df.columns:
        df["title"] = df["title"].astype(str)
    return df

def score_text(text):
    tb = TextBlob(text).sentiment.polarity
    analyzer = SentimentIntensityAnalyzer()
    vd = analyzer.polarity_scores(text)["compound"]
    return float((tb + vd) / 2)

def label_sentiment(score, pos_t=0.10, neg_t=-0.10):
    if score >= pos_t:
        return "Positive"
    elif score <= neg_t:
        return "Negative"
    return "Neutral"

def extract_domain(url):
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1) if m else url

# Load and process data
df = load_data()
df["year"] = df["post_date"].dt.year
df["month"] = df["post_date"].dt.month
df["quarter"] = df["post_date"].dt.quarter
df["source_domain"] = df["source"].apply(extract_domain)
df["sentiment_score"] = df["description"].apply(score_text)
df["sentiment_category"] = df["sentiment_score"].apply(label_sentiment)

# Filters
years = sorted(df["year"].dropna().unique())
months = list(range(1, 13))
sources = sorted(df["source_domain"].dropna().unique())
colf1, colf2, colf3, colf4 = st.columns(4)
with colf1:
    year_sel = st.multiselect("Year", options=years, default=years)
with colf2:
    month_sel = st.multiselect("Month", options=months, default=months)
with colf3:
    source_sel = st.multiselect("Source Domain", options=sources, default=sources[:10] if len(sources)>10 else sources)
with colf4:
    kw = st.text_input("Keyword search (in text)", value="")
mask = df["year"].isin(year_sel) & df["month"].isin(month_sel)
if source_sel:
    mask &= df["source_domain"].isin(source_sel)
if kw:
    kw_l = kw.lower().strip()
    mask &= df["description"].str.lower().str.contains(re.escape(kw_l), na=False)
fdf = df.loc[mask].copy()
if fdf.empty:
    st.warning("No rows after filters.")
    st.stop()

# KPIs
st.markdown("---")
st.subheader("KPIs")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Articles", len(fdf))
with c2:
    st.metric("Avg Sentiment", f"{fdf['sentiment_score'].mean():.3f}")
with c3:
    pct_pos = (fdf["sentiment_category"].eq("Positive").mean() * 100.0)
    st.metric("% Positive", f"{pct_pos:.1f}%")
with c4:
    top_src = fdf["source_domain"].value_counts().idxmax()
    st.metric("Top Source", top_src)

# Charts
st.markdown("---")
st.subheader("Distributions & Trends")
cat_counts = fdf["sentiment_category"].value_counts().rename_axis("category").reset_index(name="count")
fig1 = px.pie(cat_counts, values="count", names="category", title="Sentiment Categories")
st.plotly_chart(fig1, use_container_width=True)
monthly = (fdf.set_index("post_date").resample("MS")["sentiment_score"].mean().dropna().reset_index())
monthly["YearMonth"] = monthly["post_date"].dt.strftime("%Y-%m")
fig2 = px.line(monthly, x="YearMonth", y="sentiment_score", title="Monthly Average Sentiment")
st.plotly_chart(fig2, use_container_width=True)
src_stats = (fdf.groupby("source_domain")
              .agg(Articles=("source_domain", "count"),
                   Avg_Sentiment=("sentiment_score", "mean"))
              .reset_index()
              .sort_values("Articles", ascending=False)
             )
c5, c6 = st.columns(2)
with c5:
    fig3 = px.bar(src_stats.head(10), x="source_domain", y="Articles", title="Top 10 Sources by Articles")
    st.plotly_chart(fig3, use_container_width=True)
with c6:
    fig4 = px.bar(src_stats.head(10), x="source_domain", y="Avg_Sentiment", title="Top 10 Sources by Avg Sentiment")
    st.plotly_chart(fig4, use_container_width=True)

# Detail Table & Download
st.markdown("---")
st.subheader("Detailed Rows")
show_cols = ["post_date", "title", "description", "source", "source_domain", "sentiment_score", "sentiment_category", "year", "month", "quarter"]
show_cols = [c for c in show_cols if c in fdf.columns]
st.dataframe(fdf[show_cols].sort_values("post_date", ascending=False), use_container_width=True, height=400)
st.markdown("### Download Processed Data")
st.download_button("⬇️ Download CSV", data=fdf.to_csv(index=False).encode("utf-8"), file_name="ev_sentiment_processed.csv", mime="text/csv")
st.caption("Tip: Use filters above to explore sentiment by year, month, source, or keyword.")
