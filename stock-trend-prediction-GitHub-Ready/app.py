import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

MODEL_FILE = "keras_model.h5"
LOOKBACK = 100
START = "2010-01-01"
END = "2019-12-31"

st.set_page_config(page_title="Stock Trend Prediction", layout="wide")
st.title("📈 Stock Trend Prediction")

ticker = st.text_input("Enter Stock Ticker", "AAPL").strip().upper()

@st.cache_data
def load_stock_data(symbol: str):
    return yf.download(symbol, start=START, end=END, auto_adjust=False, progress=False)

if not ticker:
    st.info("Enter a stock ticker to begin.")
    st.stop()

df = load_stock_data(ticker)
if df.empty:
    st.error("No market data was returned for this ticker.")
    st.stop()

close = df["Close"]
if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]
close = close.dropna().astype(float)

if len(close) <= LOOKBACK + 10:
    st.error("Not enough historical data for the selected ticker.")
    st.stop()

st.subheader(f"Historical data: {ticker}")
st.write(df.describe())

st.subheader("Closing Price vs Time")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(close.index, close.values)
ax.set_xlabel("Date")
ax.set_ylabel("Price")
st.pyplot(fig)
plt.close(fig)

ma100 = close.rolling(100).mean()
ma200 = close.rolling(200).mean()
st.subheader("Moving Averages")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(close.index, close.values, label="Close")
ax.plot(close.index, ma100, label="100-day MA")
ax.plot(close.index, ma200, label="200-day MA")
ax.legend()
st.pyplot(fig)
plt.close(fig)

split = int(len(close) * 0.70)
train = close.iloc[:split]
test = close.iloc[split:]
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train.to_numpy().reshape(-1, 1))

try:
    model = load_model(MODEL_FILE, compile=False)
except Exception as exc:
    st.error(f"Could not load {MODEL_FILE}: {exc}")
    st.stop()

past = train.tail(LOOKBACK)
combined = pd.concat([past, test])
scaled = scaler.transform(combined.to_numpy().reshape(-1, 1))

x_test, y_test = [], []
for i in range(LOOKBACK, len(scaled)):
    x_test.append(scaled[i-LOOKBACK:i])
    y_test.append(scaled[i, 0])
x_test = np.asarray(x_test)
y_test = np.asarray(y_test)

pred_scaled = model.predict(x_test, verbose=0).reshape(-1, 1)
y_pred = scaler.inverse_transform(pred_scaled).ravel()
y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

st.subheader("Predicted vs Actual Price")
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(y_true, label="Actual")
ax.plot(y_pred, label="Predicted")
ax.set_xlabel("Test Time Step")
ax.set_ylabel("Price")
ax.legend()
st.pyplot(fig)
plt.close(fig)
st.success("Prediction completed.")
