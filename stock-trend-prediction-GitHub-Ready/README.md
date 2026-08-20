# Stock Trend Prediction

A Streamlit application that uses a pre-trained LSTM model and historical market data to visualize price trends and compare predicted vs. actual closing prices.

## Features
- Enter a stock ticker (for example, `AAPL`)
- Download historical data with `yfinance`
- Visualize closing price and 100/200-day moving averages
- Prepare a 70/30 train-test split
- Load the provided `keras_model.h5`
- Generate and visualize test-set predictions

## Tech Stack
Python • Streamlit • yFinance • Pandas • NumPy • scikit-learn • TensorFlow/Keras • Matplotlib

## Setup
```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```text
stock-trend-prediction/
├── app.py
├── keras_model.h5
├── StockTrendPredictionWebApp.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Important Note
This is an educational forecasting project, **not financial advice**. Historical-data predictions can be inaccurate and should not be used as the sole basis for investment decisions.
