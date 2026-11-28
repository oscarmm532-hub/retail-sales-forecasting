import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error


def generate_retail_data(category="Electronics"):
  """Genera 2 años de ventas diarias con tendencia, estacionalidad semanal y anual."""
  np.random.seed(42)
  dates = pd.date_range(start="2024-11-01", end="2026-10-31", freq="D")
  n = len(dates)

  base_map = {"Electronics": 4200, "Home & Living": 3100, "Apparel": 2600}
  base_sales = base_map.get(category, 3500)

  # Tendencia creciente + estacionalidad semanal (picos fin de semana) + anual (fin de año)
  trend = np.linspace(0, base_sales * 0.28, n)
  day_of_week = dates.dayofweek
  weekly_seasonality = np.where(
      day_of_week >= 4, base_sales * 0.22, -base_sales * 0.06
  )

  day_of_year = dates.dayofyear
  annual_seasonality = base_sales * 0.18 * np.sin(
      2 * np.pi * (day_of_year - 260) / 365.25
  ) + np.where((dates.month == 11) | (dates.month == 12), base_sales * 0.25, 0)

  promo_flag = np.random.binomial(1, 0.15, n)
  promo_effect = promo_flag * (base_sales * 0.30)
  noise = np.random.normal(0, base_sales * 0.07, n)

  sales = np.maximum(
      500,
      base_sales
      + trend
      + weekly_seasonality
      + annual_seasonality
      + promo_effect
      + noise,
  )

  return pd.DataFrame({
      "date": dates,
      "category": category,
      "promo_active": promo_flag,
      "sales": np.round(sales, 2),
  })


def build_time_features(df, start_date):
  """Extrae características temporales y términos de Fourier para capturar ciclos."""
  X = pd.DataFrame(index=df.index)
  X["days_since_start"] = (df["date"] - start_date).dt.days
  X["day_of_week"] = df["date"].dt.dayofweek
  X["is_weekend"] = (df["date"].dt.dayofweek >= 4).astype(int)
  X["month"] = df["date"].dt.month
  X["promo_active"] = df["promo_active"]

  # Armónicos de Fourier para estacionalidad anual suave
  day_of_year = df["date"].dt.dayofyear
  for k in [1, 2]:
    X[f"sin_year_{k}"] = np.sin(2 * np.pi * k * day_of_year / 365.25)
    X[f"cos_year_{k}"] = np.cos(2 * np.pi * k * day_of_year / 365.25)

  return X


def train_and_forecast(
    category="Electronics", horizon_days=30, future_promo_rate=0.20
):
  df = generate_retail_data(category)
  start_date = df["date"].min()
  X = build_time_features(df, start_date)
  y = df["sales"]

  # Validación temporal (últimos 60 días como conjunto de prueba)
  split_idx = len(df) - 60
  X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
  y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

  model = GradientBoostingRegressor(
      n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
  )
  model.fit(X_train, y_train)

  test_preds = model.predict(X_test)
  mae = mean_absolute_error(y_test, test_preds)
  mape = mean_absolute_percentage_error(y_test, test_preds) * 100
  residual_std = np.std(y_test - test_preds)

  # Reentrenar con el 100% de los datos históricos para pronóstico futuro
  model.fit(X, y)

  last_date = df["date"].max()
  future_dates = pd.date_range(
      start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D"
  )

  np.random.seed(99)
  future_df = pd.DataFrame({
      "date": future_dates,
      "category": category,
      "promo_active": np.random.binomial(1, future_promo_rate, horizon_days),
  })

  X_future = build_time_features(future_df, start_date)
  future_preds = model.predict(X_future)

  future_df["predicted_sales"] = np.round(future_preds, 2)
  future_df["lower_bound"] = np.round(
      np.maximum(0, future_preds - 1.96 * residual_std), 2
  )
  future_df["upper_bound"] = np.round(future_preds + 1.96 * residual_std, 2)

  metrics = {"mae": round(mae, 2), "mape": round(mape, 2)}
  return df, future_df, metrics


if __name__ == "__main__":
  hist_df, forecast_df, eval_metrics = train_and_forecast()
  print("Evaluation Metrics (60-day temporal holdout):", eval_metrics)
  print(forecast_df.head())
