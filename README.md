# Retail Sales Time Series Forecasting

An end-to-end demand forecasting pipeline and interactive web application built with **Python**, **Scikit-Learn (Gradient Boosting + Fourier Seasonality)**, and **Streamlit** to project daily retail revenue with 95% confidence intervals.

🚀 **Live Demo:** [Try the Interactive Forecasting App Here](TU_ENLACE_DE_STREAMLIT)

## Architecture
```mermaid
flowchart LR
    A[Historical Daily Sales<br/>Trend + Seasonality + Promos] --> B[Feature Engineering<br/>Calendar + Fourier Harmonics]
    B --> C[Gradient Boosting Regressor<br/>Temporal Holdout Validation]
    C --> D[Streamlit Dashboard<br/>95% Confidence Intervals]
