import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from forecast import train_and_forecast

st.set_page_config(
    page_title="Retail Sales Forecasting", page_icon="📈", layout="wide"
)

st.title("📈 Retail Sales Time Series Forecasting")
st.markdown(
    "Interactive demand forecasting system built with **Python**, **Scikit-Learn"
    " (Gradient Boosting + Fourier Seasonality)**, and **Streamlit**."
)

with st.sidebar:
  st.header("Forecast Parameters")
  category = st.selectbox(
      "Product Category", ["Electronics", "Home & Living", "Apparel"]
  )
  horizon = st.slider(
      "Forecast Horizon (Days)", min_value=15, max_value=90, value=30, step=5
  )
  promo_rate = st.slider(
      "Planned Promotion Frequency (%)", min_value=0, max_value=60, value=20
  )

hist_df, forecast_df, metrics = train_and_forecast(
    category=category,
    horizon_days=horizon,
    future_promo_rate=promo_rate / 100.0,
)

# Métricas ejecutivas
col1, col2, col3, col4 = st.columns(4)
total_projected = forecast_df["predicted_sales"].sum()
avg_daily_forecast = forecast_df["predicted_sales"].mean()
recent_daily_avg = hist_df.tail(30)["sales"].mean()
growth_vs_recent = (
    (avg_daily_forecast - recent_daily_avg) / recent_daily_avg
) * 100

col1.metric("Projected Revenue", f"${total_projected:,.0f}")
col2.metric(
    "Avg. Daily Forecast",
    f"${avg_daily_forecast:,.0f}",
    f"{growth_vs_recent:+.1f}% vs last 30d",
)
col3.metric("Holdout MAE", f"${metrics['mae']:,.2f}")
col4.metric("Holdout MAPE", f"{metrics['mape']:.2f}%")

# Gráfico de serie histórica + pronóstico con banda de confianza del 95%
st.subheader(
    f"Historical Sales (Last 120 Days) & {horizon}-Day Forecast — {category}"
)
fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)

recent_hist = hist_df.tail(120)
ax.plot(
    recent_hist["date"],
    recent_hist["sales"],
    label="Historical Daily Sales",
    color="#1e293b",
    linewidth=1.8,
)
ax.plot(
    forecast_df["date"],
    forecast_df["predicted_sales"],
    label="Forecasted Sales",
    color="#2563eb",
    linewidth=2.2,
)
ax.fill_between(
    forecast_df["date"],
    forecast_df["lower_bound"],
    forecast_df["upper_bound"],
    color="#93c5fd",
    alpha=0.35,
    label="95% Confidence Interval",
)

ax.set_ylabel("Daily Revenue ($ USD)")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left")
plt.tight_layout()
st.pyplot(fig)

# Tabla descargable
with st.expander("View & Download Forecast Table"):
  st.dataframe(forecast_df, use_container_width=True)
  csv = forecast_df.to_csv(index=False).encode("utf-8")
  st.download_button(
      "Download Forecast CSV",
      csv,
      file_name=f"forecast_{category.lower()}.csv",
      mime="text/csv",
  )
