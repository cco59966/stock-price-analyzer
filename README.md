# Stock Price Analyzer

A Python tool for analyzing stock market data using numerical methods implemented from scratch — no black-box financial libraries. Built with Pandas, NumPy, SciPy, and Matplotlib.

## Features

### Numerical Methods (Implemented From Scratch)
- **Simple Moving Average (SMA)** — sliding window price smoothing
- **Exponential Moving Average (EMA)** — weighted average prioritizing recent prices
- **Linear Regression Trend** — least squares fit to identify overall price direction
- **Polynomial Curve Fitting** — higher-order trend modeling using NumPy polyfit
- **RSI (Relative Strength Index)** — momentum oscillator detecting overbought/oversold conditions
- **MACD** — Moving Average Convergence Divergence for trend-following signals
- **Bollinger Bands** — price envelope based on rolling standard deviation
- **Rolling Volatility** — annualized standard deviation of log returns
- **Cumulative Returns** — compound return calculation over time

### Analysis Output
- Comprehensive statistical report (Sharpe ratio, annualized volatility, max drawdown)
- 4-panel price chart with all indicators overlaid
- Trend analysis with linear vs polynomial regression comparison
- Returns distribution with normal distribution overlay
- Multi-stock comparison with normalized prices

## Tech Stack

- **Python 3**
- **NumPy** — numerical computations and array operations
- **Pandas** — data manipulation and time series handling
- **Matplotlib** — data visualization and charting
- **SciPy** — curve fitting and statistical analysis
- **yfinance** — real-time stock data fetching

## Getting Started

**Requirements:** Python 3.8+

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Analyze a single stock:**
```bash
python src/analyzer.py AAPL 1y
python src/analyzer.py TSLA 6mo
python src/analyzer.py MSFT 2y
```

**Run in Python:**
```python
from src.analyzer import analyze, compare_stocks

# Analyze one stock
analyze("AAPL", period="1y")

# Compare multiple stocks
compare_stocks(["AAPL", "MSFT", "GOOGL"], period="1y")
```

**Without yfinance (demo mode):**
```python
from src.analyzer import generate_sample_data, analyze

# Uses geometric Brownian motion simulation
df = generate_sample_data("DEMO")
```

## Sample Output

```
=======================================================
  STOCK ANALYSIS REPORT — AAPL
=======================================================

  Price Summary:
  ----------------------------------------
  Start Price               $150.00
  End Price                 $173.67
  Total Return              15.78%
  Min Price                 $130.03
  Max Price                 $182.02
  Mean Price                $149.01
  Std Dev                   $14.02

  Return Analysis:
  ----------------------------------------
  Mean Daily Return         0.0688%
  Return Std Dev            1.4482%
  Max Daily Gain            5.86%
  Max Daily Loss            -3.85%

  Trend Analysis:
  ----------------------------------------
  Trend (slope)             0.1292 per day
  R-squared                 0.4493

  Risk Metrics:
  ----------------------------------------
  Annualized Volatility     22.99%
  Sharpe Ratio              0.7547
=======================================================
```

## Numerical Methods Detail

### Linear Regression Trend
Implements least squares from scratch:
```
slope = (n·Σxy - Σx·Σy) / (n·Σx² - (Σx)²)
```

### RSI (Relative Strength Index)
```
RSI = 100 - (100 / (1 + RS))
RS  = Average Gain / Average Loss over n periods
```

### Exponential Moving Average
```
EMA_t = α · price_t + (1 - α) · EMA_{t-1}
α     = 2 / (span + 1)
```

### Volatility (Annualized)
```
σ_daily   = std(log(P_t / P_{t-1}))
σ_annual  = σ_daily · √252
```

### Sharpe Ratio
```
Sharpe = (mean_daily_return / std_daily_return) · √252
```

## Project Structure

```
stock-analyzer/
├── src/
│   └── analyzer.py        # Core analysis engine
├── output/                # Generated charts saved here
├── requirements.txt
└── README.md
```

## Connection to Numerical Analysis

The numerical methods in this project directly apply concepts from Numerical Analysis for Engineers:

| This Project | Numerical Analysis |
|---|---|
| Linear regression | Least squares approximation |
| Polynomial curve fitting | Polynomial interpolation |
| EMA recursive formula | Iterative numerical methods |
| Volatility calculation | Statistical numerical analysis |
| Returns distribution | Probability and statistics |
