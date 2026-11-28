# Retail Sales Time Series Forecasting

An end-to-end demand forecasting pipeline and interactive web application built with **Python**, **Scikit-Learn (Gradient Boosting + Fourier Seasonality)**, and **Streamlit** to project daily retail revenue with 95% confidence intervals.

🚀 **Live Demo:** [Try the Interactive Forecasting App Here](TU_ENLACE_DE_STREAMLIT)

## Architecture
```mermaid
flowchart LR
    A[Historical Daily Sales<br/>Trend + Seasonality + Promos] --> B[Feature Engineering<br/>Calendar + Fourier Harmonics]
    B --> C[Gradient Boosting Regressor<br/>Temporal Holdout Validation]
    C --> D[Streamlit Dashboard<br/>95% Confidence Intervals]

Project Structure
src/forecast.py — Generates multi-year retail time series data, builds Fourier seasonal features, validates on a 60-day temporal holdout (MAE/MAPE), and produces multi-horizon forecasts.

app.py — Interactive Streamlit dashboard with category filters, horizon sliders, promotional simulation, and downloadable CSV projections.

requirements.txt — Project dependencies.

Key Technical Highlights
Fourier Harmonic Features: Captures smooth annual seasonality (sin/cos harmonics) alongside weekly weekend spikes and promotional lift.

Temporal Holdout Evaluation: Evaluates out-of-sample error using MAE and MAPE on the most recent 60 days before retraining on the full series for future inference.

Uncertainty Quantification: Computes empirical 95% prediction intervals from holdout residual standard deviation.
