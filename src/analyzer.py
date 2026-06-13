"""
Stock Price Analyzer
Author: Chibuike Onuoha
GitHub: github.com/cco59966

Analyzes stock price data using numerical methods including:
- Moving averages (Simple and Exponential)
- Linear regression trend modeling
- Polynomial curve fitting
- Volatility analysis
- Momentum indicators (RSI, MACD)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from scipy.optimize import curve_fit
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
#  DATA FETCHING
# ─────────────────────────────────────────────

def fetch_stock_data(ticker, period="1y"):
    """
    Fetches historical stock data using yfinance.
    Falls back to sample data if yfinance is unavailable.

    Args:
        ticker (str): Stock ticker symbol (e.g. 'AAPL')
        period (str): Time period ('1mo', '3mo', '6mo', '1y', '2y')

    Returns:
        pd.DataFrame: DataFrame with Date, Open, High, Low, Close, Volume
    """
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        df.reset_index(inplace=True)
        df['Date'] = pd.to_datetime(df['Date'])
        print(f"Successfully fetched {len(df)} days of data for {ticker}")
        return df
    except ImportError:
        print("yfinance not installed. Run: pip install yfinance")
        print("Using sample data for demonstration...")
        return generate_sample_data(ticker)


def generate_sample_data(ticker="AAPL"):
    """
    Generates realistic sample stock data for demonstration.
    Uses geometric Brownian motion — the standard financial model for stock prices.

    Args:
        ticker (str): Ticker name for labeling

    Returns:
        pd.DataFrame: Simulated stock data
    """
    np.random.seed(42)
    n_days = 252  # One trading year

    # Geometric Brownian Motion parameters
    mu = 0.0008       # Daily drift (approx 20% annual return)
    sigma = 0.015     # Daily volatility (approx 24% annual)
    S0 = 150.0        # Starting price

    # Simulate price path
    dt = 1
    prices = [S0]
    for _ in range(n_days - 1):
        dS = prices[-1] * (mu * dt + sigma * np.random.normal() * np.sqrt(dt))
        prices.append(prices[-1] + dS)

    prices = np.array(prices)

    # Generate OHLV data from close prices
    dates = pd.bdate_range(start='2024-01-01', periods=n_days)
    highs = prices * (1 + np.abs(np.random.normal(0, 0.008, n_days)))
    lows = prices * (1 - np.abs(np.random.normal(0, 0.008, n_days)))
    opens = np.roll(prices, 1)
    opens[0] = prices[0]
    volumes = np.random.randint(50_000_000, 150_000_000, n_days)

    df = pd.DataFrame({
        'Date': dates,
        'Open': opens,
        'High': highs,
        'Low': lows,
        'Close': prices,
        'Volume': volumes
    })

    print(f"Generated {n_days} days of simulated data for {ticker}")
    return df


# ─────────────────────────────────────────────
#  NUMERICAL METHODS
# ─────────────────────────────────────────────

def simple_moving_average(prices, window):
    """
    Computes Simple Moving Average (SMA) using a sliding window.
    Implemented from scratch without pandas rolling.

    Args:
        prices (np.array): Array of closing prices
        window (int): Number of days for the moving average

    Returns:
        np.array: SMA values (NaN for first window-1 values)
    """
    n = len(prices)
    sma = np.full(n, np.nan)

    for i in range(window - 1, n):
        sma[i] = np.mean(prices[i - window + 1:i + 1])

    return sma


def exponential_moving_average(prices, span):
    """
    Computes Exponential Moving Average (EMA) using recursive formula.
    EMA gives more weight to recent prices.

    Formula: EMA_t = alpha * price_t + (1 - alpha) * EMA_{t-1}
    where alpha = 2 / (span + 1)

    Args:
        prices (np.array): Array of closing prices
        span (int): Span for the EMA

    Returns:
        np.array: EMA values
    """
    alpha = 2.0 / (span + 1)
    ema = np.full(len(prices), np.nan)
    ema[0] = prices[0]

    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]

    return ema


def linear_regression_trend(prices):
    """
    Fits a linear regression model to price data to identify the overall trend.
    Uses least squares method: minimizes sum of squared residuals.

    Args:
        prices (np.array): Array of closing prices

    Returns:
        tuple: (slope, intercept, r_squared, trend_line)
    """
    n = len(prices)
    x = np.arange(n)

    # Least squares formula: slope = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - sum(x)^2)
    sum_x = np.sum(x)
    sum_y = np.sum(prices)
    sum_xy = np.sum(x * prices)
    sum_x2 = np.sum(x ** 2)

    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
    intercept = (sum_y - slope * sum_x) / n

    trend_line = slope * x + intercept

    # R-squared value
    ss_res = np.sum((prices - trend_line) ** 2)
    ss_tot = np.sum((prices - np.mean(prices)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    return slope, intercept, r_squared, trend_line


def polynomial_trend(prices, degree=3):
    """
    Fits a polynomial curve to price data using least squares.
    Higher degree captures more complex patterns.

    Args:
        prices (np.array): Array of closing prices
        degree (int): Degree of polynomial (default 3 = cubic)

    Returns:
        tuple: (coefficients, fitted_curve)
    """
    x = np.arange(len(prices))
    coeffs = np.polyfit(x, prices, degree)
    fitted = np.polyval(coeffs, x)
    return coeffs, fitted


def compute_rsi(prices, period=14):
    """
    Computes Relative Strength Index (RSI).
    RSI measures momentum — overbought (>70) or oversold (<30).

    Formula: RSI = 100 - (100 / (1 + RS))
    where RS = Average Gain / Average Loss over period

    Args:
        prices (np.array): Array of closing prices
        period (int): RSI period (default 14 days)

    Returns:
        np.array: RSI values
    """
    deltas = np.diff(prices)
    rsi = np.full(len(prices), np.nan)

    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(prices) - 1):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            rsi[i + 1] = 100
        else:
            rs = avg_gain / avg_loss
            rsi[i + 1] = 100 - (100 / (1 + rs))

    return rsi


def compute_macd(prices, fast=12, slow=26, signal=9):
    """
    Computes MACD (Moving Average Convergence Divergence).
    MACD is a trend-following momentum indicator.

    MACD Line = 12-day EMA - 26-day EMA
    Signal Line = 9-day EMA of MACD Line
    Histogram = MACD Line - Signal Line

    Args:
        prices (np.array): Array of closing prices
        fast (int): Fast EMA period (default 12)
        slow (int): Slow EMA period (default 26)
        signal (int): Signal line period (default 9)

    Returns:
        tuple: (macd_line, signal_line, histogram)
    """
    ema_fast = exponential_moving_average(prices, fast)
    ema_slow = exponential_moving_average(prices, slow)

    macd_line = ema_fast - ema_slow
    signal_line = exponential_moving_average(macd_line, signal)
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def compute_volatility(prices, window=21):
    """
    Computes rolling volatility (standard deviation of daily returns).
    Annualizes by multiplying by sqrt(252) trading days.

    Args:
        prices (np.array): Array of closing prices
        window (int): Rolling window in days (default 21 = ~1 month)

    Returns:
        np.array: Annualized volatility values
    """
    returns = np.diff(np.log(prices))  # Log returns
    volatility = np.full(len(prices), np.nan)

    for i in range(window, len(returns) + 1):
        volatility[i] = np.std(returns[i - window:i]) * np.sqrt(252) * 100

    return volatility


def compute_bollinger_bands(prices, window=20, num_std=2):
    """
    Computes Bollinger Bands — price envelope based on moving average and std deviation.
    Prices near upper band may be overbought; near lower band may be oversold.

    Args:
        prices (np.array): Array of closing prices
        window (int): SMA window (default 20)
        num_std (int): Number of standard deviations (default 2)

    Returns:
        tuple: (upper_band, middle_band, lower_band)
    """
    middle = simple_moving_average(prices, window)
    rolling_std = np.full(len(prices), np.nan)

    for i in range(window - 1, len(prices)):
        rolling_std[i] = np.std(prices[i - window + 1:i + 1])

    upper = middle + num_std * rolling_std
    lower = middle - num_std * rolling_std

    return upper, middle, lower


# ─────────────────────────────────────────────
#  ANALYSIS & STATISTICS
# ─────────────────────────────────────────────

def compute_statistics(prices, ticker):
    """
    Computes comprehensive statistical summary of stock performance.

    Args:
        prices (np.array): Array of closing prices
        ticker (str): Stock ticker symbol

    Returns:
        dict: Dictionary of statistical metrics
    """
    returns = np.diff(prices) / prices[:-1] * 100  # Daily % returns

    slope, _, r_squared, _ = linear_regression_trend(prices)
    daily_trend = slope / prices[0] * 100  # As % of starting price

    stats_dict = {
        'Ticker': ticker,
        'Start Price': f"${prices[0]:.2f}",
        'End Price': f"${prices[-1]:.2f}",
        'Total Return': f"{((prices[-1] - prices[0]) / prices[0] * 100):.2f}%",
        'Min Price': f"${np.min(prices):.2f}",
        'Max Price': f"${np.max(prices):.2f}",
        'Mean Price': f"${np.mean(prices):.2f}",
        'Std Dev': f"${np.std(prices):.2f}",
        'Mean Daily Return': f"{np.mean(returns):.4f}%",
        'Return Std Dev': f"{np.std(returns):.4f}%",
        'Max Daily Gain': f"{np.max(returns):.2f}%",
        'Max Daily Loss': f"{np.min(returns):.2f}%",
        'Trend (slope)': f"{slope:.4f} per day",
        'R-squared': f"{r_squared:.4f}",
        'Annualized Volatility': f"{np.std(returns) * np.sqrt(252):.2f}%",
        'Sharpe Ratio': f"{(np.mean(returns) / np.std(returns)) * np.sqrt(252):.4f}"
    }

    return stats_dict


def print_statistics(stats_dict):
    """Prints formatted statistical summary."""
    print("\n" + "=" * 55)
    print(f"  STOCK ANALYSIS REPORT — {stats_dict['Ticker']}")
    print("=" * 55)

    sections = {
        'Price Summary': ['Start Price', 'End Price', 'Total Return', 'Min Price', 'Max Price', 'Mean Price', 'Std Dev'],
        'Return Analysis': ['Mean Daily Return', 'Return Std Dev', 'Max Daily Gain', 'Max Daily Loss'],
        'Trend Analysis': ['Trend (slope)', 'R-squared'],
        'Risk Metrics': ['Annualized Volatility', 'Sharpe Ratio']
    }

    for section, keys in sections.items():
        print(f"\n  {section}:")
        print("  " + "-" * 40)
        for key in keys:
            print(f"  {key:<25} {stats_dict[key]}")

    print("\n" + "=" * 55)


# ─────────────────────────────────────────────
#  VISUALIZATION
# ─────────────────────────────────────────────

def plot_price_analysis(df, ticker, save_path=None):
    """
    Creates a comprehensive 4-panel price analysis chart.

    Panel 1: Price with SMA, EMA, Bollinger Bands, and trend line
    Panel 2: Trading volume
    Panel 3: RSI momentum indicator
    Panel 4: MACD indicator

    Args:
        df (pd.DataFrame): Stock data
        ticker (str): Stock ticker symbol
        save_path (str): Path to save the chart (optional)
    """
    prices = df['Close'].values
    dates = df['Date'].values

    # Compute all indicators
    sma_20 = simple_moving_average(prices, 20)
    sma_50 = simple_moving_average(prices, 50)
    ema_12 = exponential_moving_average(prices, 12)
    upper_bb, mid_bb, lower_bb = compute_bollinger_bands(prices)
    _, _, _, trend_line = linear_regression_trend(prices)
    rsi = compute_rsi(prices)
    macd_line, signal_line, histogram = compute_macd(prices)

    fig, axes = plt.subplots(4, 1, figsize=(14, 16))
    fig.suptitle(f'{ticker} — Comprehensive Stock Analysis', fontsize=16, fontweight='bold', y=0.98)

    # ── Panel 1: Price Chart ──
    ax1 = axes[0]
    ax1.plot(dates, prices, label='Close Price', color='#2196F3', linewidth=1.5, zorder=5)
    ax1.plot(dates, sma_20, label='SMA 20', color='#FF9800', linewidth=1.2, linestyle='--')
    ax1.plot(dates, sma_50, label='SMA 50', color='#9C27B0', linewidth=1.2, linestyle='--')
    ax1.plot(dates, ema_12, label='EMA 12', color='#4CAF50', linewidth=1.2, linestyle=':')
    ax1.plot(dates, trend_line, label='Linear Trend', color='#F44336', linewidth=1.5, linestyle='-.')
    ax1.fill_between(dates, upper_bb, lower_bb, alpha=0.1, color='gray', label='Bollinger Bands')
    ax1.plot(dates, upper_bb, color='gray', linewidth=0.8, linestyle=':')
    ax1.plot(dates, lower_bb, color='gray', linewidth=0.8, linestyle=':')
    ax1.set_ylabel('Price ($)', fontsize=11)
    ax1.set_title('Price with Moving Averages, Bollinger Bands & Trend Line', fontsize=11)
    ax1.legend(loc='upper left', fontsize=8, ncol=3)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    # ── Panel 2: Volume ──
    ax2 = axes[1]
    colors = ['#4CAF50' if prices[i] >= prices[i-1] else '#F44336' for i in range(len(prices))]
    ax2.bar(dates, df['Volume'].values, color=colors, alpha=0.7, width=1)
    ax2.set_ylabel('Volume', fontsize=11)
    ax2.set_title('Trading Volume (Green = Up Day, Red = Down Day)', fontsize=11)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.0f}M'))
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    # ── Panel 3: RSI ──
    ax3 = axes[2]
    ax3.plot(dates, rsi, color='#FF9800', linewidth=1.5, label='RSI (14)')
    ax3.axhline(y=70, color='#F44336', linestyle='--', linewidth=1, label='Overbought (70)')
    ax3.axhline(y=30, color='#4CAF50', linestyle='--', linewidth=1, label='Oversold (30)')
    ax3.axhline(y=50, color='gray', linestyle=':', linewidth=0.8)
    ax3.fill_between(dates, 70, rsi, where=(rsi >= 70), alpha=0.3, color='#F44336')
    ax3.fill_between(dates, 30, rsi, where=(rsi <= 30), alpha=0.3, color='#4CAF50')
    ax3.set_ylabel('RSI', fontsize=11)
    ax3.set_title('RSI — Relative Strength Index (Momentum)', fontsize=11)
    ax3.set_ylim(0, 100)
    ax3.legend(loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    # ── Panel 4: MACD ──
    ax4 = axes[3]
    ax4.plot(dates, macd_line, label='MACD Line', color='#2196F3', linewidth=1.5)
    ax4.plot(dates, signal_line, label='Signal Line', color='#FF9800', linewidth=1.5)
    hist_colors = ['#4CAF50' if h >= 0 else '#F44336' for h in histogram]
    ax4.bar(dates, histogram, color=hist_colors, alpha=0.6, width=1, label='Histogram')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax4.set_ylabel('MACD', fontsize=11)
    ax4.set_title('MACD — Moving Average Convergence Divergence', fontsize=11)
    ax4.legend(loc='upper left', fontsize=8)
    ax4.grid(True, alpha=0.3)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Chart saved to {save_path}")

    plt.show()


def plot_trend_analysis(df, ticker, save_path=None):
    """
    Creates a trend analysis chart showing linear and polynomial regression fits.

    Args:
        df (pd.DataFrame): Stock data
        ticker (str): Stock ticker symbol
        save_path (str): Path to save the chart (optional)
    """
    prices = df['Close'].values
    dates = df['Date'].values

    slope, intercept, r_squared, linear_trend = linear_regression_trend(prices)
    _, poly_trend = polynomial_trend(prices, degree=4)
    volatility = compute_volatility(prices)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(f'{ticker} — Trend & Volatility Analysis', fontsize=16, fontweight='bold')

    # ── Panel 1: Trend Lines ──
    ax1 = axes[0]
    ax1.plot(dates, prices, label='Close Price', color='#2196F3', linewidth=1.5, alpha=0.8)
    ax1.plot(dates, linear_trend, label=f'Linear Trend (R²={r_squared:.3f})', color='#F44336', linewidth=2, linestyle='--')
    ax1.plot(dates, poly_trend, label='Polynomial Trend (degree 4)', color='#4CAF50', linewidth=2, linestyle='-.')

    direction = "UPWARD" if slope > 0 else "DOWNWARD"
    ax1.set_title(f'Linear vs Polynomial Trend — Overall trend: {direction} (slope={slope:.3f})', fontsize=11)
    ax1.set_ylabel('Price ($)', fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    # ── Panel 2: Volatility ──
    ax2 = axes[1]
    ax2.plot(dates, volatility, color='#FF9800', linewidth=1.5, label='21-day Rolling Volatility')
    ax2.fill_between(dates, volatility, alpha=0.2, color='#FF9800')
    mean_vol = np.nanmean(volatility)
    ax2.axhline(y=mean_vol, color='#F44336', linestyle='--', linewidth=1.5, label=f'Mean Volatility ({mean_vol:.1f}%)')
    ax2.set_ylabel('Annualized Volatility (%)', fontsize=11)
    ax2.set_title('Rolling 21-Day Volatility (Annualized)', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Chart saved to {save_path}")

    plt.show()


def plot_returns_distribution(df, ticker, save_path=None):
    """
    Plots the distribution of daily returns with normal distribution overlay.
    Tests whether returns follow a normal distribution.

    Args:
        df (pd.DataFrame): Stock data
        ticker (str): Stock ticker symbol
        save_path (str): Path to save chart (optional)
    """
    prices = df['Close'].values
    returns = np.diff(prices) / prices[:-1] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{ticker} — Returns Distribution Analysis', fontsize=14, fontweight='bold')

    # ── Histogram with Normal Overlay ──
    ax1 = axes[0]
    n, bins, patches = ax1.hist(returns, bins=50, density=True, alpha=0.7,
                                 color='#2196F3', edgecolor='white', linewidth=0.5)

    mu_r, std_r = np.mean(returns), np.std(returns)
    x_norm = np.linspace(returns.min(), returns.max(), 200)
    normal_curve = (1 / (std_r * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_norm - mu_r) / std_r) ** 2)
    ax1.plot(x_norm, normal_curve, color='#F44336', linewidth=2, label='Normal Distribution')
    ax1.axvline(x=mu_r, color='#FF9800', linewidth=2, linestyle='--', label=f'Mean: {mu_r:.3f}%')
    ax1.set_xlabel('Daily Return (%)', fontsize=11)
    ax1.set_ylabel('Density', fontsize=11)
    ax1.set_title('Daily Returns Distribution', fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Cumulative Returns ──
    ax2 = axes[1]
    cumulative = (1 + returns / 100).cumprod() - 1
    cumulative_pct = cumulative * 100
    dates_r = df['Date'].values[1:]
    color = '#4CAF50' if cumulative_pct[-1] >= 0 else '#F44336'
    ax2.plot(dates_r, cumulative_pct, color=color, linewidth=1.5)
    ax2.fill_between(dates_r, cumulative_pct, alpha=0.2, color=color)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_ylabel('Cumulative Return (%)', fontsize=11)
    ax2.set_title(f'Cumulative Return: {cumulative_pct[-1]:.2f}%', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Chart saved to {save_path}")

    plt.show()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def analyze(ticker="AAPL", period="1y", save_charts=True):
    """
    Main entry point. Runs full analysis for a given stock ticker.

    Args:
        ticker (str): Stock ticker symbol
        period (str): Time period for historical data
        save_charts (bool): Whether to save charts as PNG files
    """
    print(f"\nFetching data for {ticker}...")
    df = fetch_stock_data(ticker, period)

    if df is None or len(df) == 0:
        print(f"No data available for {ticker}")
        return

    prices = df['Close'].values

    # Print statistics
    stats = compute_statistics(prices, ticker)
    print_statistics(stats)

    # Ensure output directory exists before saving charts
    if save_charts:
        import os
        os.makedirs("output", exist_ok=True)

    # Generate charts
    save_path1 = f"output/{ticker}_price_analysis.png" if save_charts else None
    save_path2 = f"output/{ticker}_trend_analysis.png" if save_charts else None
    save_path3 = f"output/{ticker}_returns_distribution.png" if save_charts else None

    print(f"\nGenerating price analysis chart...")
    plot_price_analysis(df, ticker, save_path=save_path1)

    print(f"Generating trend analysis chart...")
    plot_trend_analysis(df, ticker, save_path=save_path2)

    print(f"Generating returns distribution chart...")
    plot_returns_distribution(df, ticker, save_path=save_path3)

    print(f"\nAnalysis complete for {ticker}")
    return stats


def compare_stocks(tickers, period="1y"):
    """
    Compares multiple stocks on the same chart.

    Args:
        tickers (list): List of ticker symbols
        period (str): Time period
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Stock Comparison', fontsize=16, fontweight='bold')

    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0']

    for i, ticker in enumerate(tickers):
        df = fetch_stock_data(ticker, period)
        prices = df['Close'].values
        dates = df['Date'].values

        # Normalize to 100 for fair comparison
        normalized = (prices / prices[0]) * 100

        returns = np.diff(prices) / prices[:-1] * 100
        cumulative = (1 + returns / 100).cumprod() * 100

        color = colors[i % len(colors)]
        axes[0].plot(dates, normalized, label=ticker, color=color, linewidth=1.5)
        axes[1].plot(dates[1:], cumulative, label=ticker, color=color, linewidth=1.5)

    axes[0].set_ylabel('Normalized Price (Base = 100)', fontsize=11)
    axes[0].set_title('Normalized Price Comparison (Starting at 100)', fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    axes[1].set_ylabel('Cumulative Return (Base = 100)', fontsize=11)
    axes[1].set_title('Cumulative Return Comparison', fontsize=11)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    plt.tight_layout()
    import os
    os.makedirs("output", exist_ok=True)
    plt.savefig('output/stock_comparison.png', dpi=150, bbox_inches='tight')
    print("Comparison chart saved to output/stock_comparison.png")
    plt.show()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        ticker = sys.argv[1].upper()
        period = sys.argv[2] if len(sys.argv) > 2 else "1y"
    else:
        ticker = "AAPL"
        period = "1y"

    analyze(ticker, period)
