import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
from scipy import stats, signal
from datetime import timedelta

# Read and prepare the data
def clean_order_demand(value):
    if isinstance(value, str):
        cleaned = ''.join(c for c in value if c.isdigit() or c == '-')
        return float(cleaned) if cleaned else 0
    return float(value)

# Read the data
df = pd.read_csv('data/kaggle_forecasts_for_product_demand.csv')
df['Date'] = pd.to_datetime(df['Date'])
df['Order_Demand'] = df['Order_Demand'].apply(clean_order_demand)

# Filter for Product_001
product_df = df[df['Product_Code'] == 'Product_0001'].copy()
product_df = product_df.sort_values('Date')

# Create time series
ts = product_df.groupby('Date')['Order_Demand'].sum()
print("\nTime Series Basic Statistics:")
print(ts.describe())

# Plot the original time series
plt.figure(figsize=(15, 5))
plt.plot(ts.index, ts.values)
plt.title('Product_001 Demand Over Time')
plt.xlabel('Date')
plt.ylabel('Demand')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('product_001_demand.png')
plt.close()

# Augmented Dickey-Fuller test for stationarity
def check_stationarity(timeseries, title):
    print(f"\n=== {title} ===")
    dftest = adfuller(timeseries.dropna())
    print('ADF Statistic:', dftest[0])
    print('p-value:', dftest[1])
    print('Critical values:')
    for key, value in dftest[4].items():
        print(f'\t{key}: {value}')
    return dftest[1] < 0.05

# Check original series stationarity
is_stationary = check_stationarity(ts, "Original Series Stationarity Test")
print(f"\nOriginal series is {'stationary' if is_stationary else 'non-stationary'}")

# Generate and analyze differenced series
d = 0
ts_diff = ts.copy()
ts_diffs = [ts_diff.copy()]  # Store original series

# Generate first and second differences
for i in range(2):
    d += 1
    ts_diff = ts_diff.diff().dropna()
    ts_diffs.append(ts_diff.copy())
    is_stationary = check_stationarity(ts_diff, f"Differenced Series (d={d}) Stationarity Test")
    
    # Plot differenced series
    plt.figure(figsize=(15, 5))
    plt.plot(ts_diff.index, ts_diff.values)
    plt.title(f'Product_001 Demand - {d} Order Differencing')
    plt.xlabel('Date')
    plt.ylabel(f'Demand (d={d})')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'product_001_demand_diff_{d}.png')
    plt.close()

# Determine optimal d based on stationarity tests
d = 0
for i, diff_series in enumerate(ts_diffs):
    if check_stationarity(diff_series, f"Stationarity Test for d={i}"):
        d = i
        ts_diff = diff_series
        break
    if i == len(ts_diffs) - 1:  # If we reach here without breaking, use last difference
        d = i
        ts_diff = diff_series

print(f"\nRecommended differencing order (d): {d}")

# Calculate ACF and PACF
def plot_acf_pacf(series, title, max_lags=40):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    plot_acf(series, ax=ax1, lags=max_lags)
    ax1.set_title(f'ACF - {title}')
    
    plot_pacf(series, ax=ax2, lags=max_lags)
    ax2.set_title(f'PACF - {title}')
    
    plt.tight_layout()
    plt.savefig(f'acf_pacf_{title.lower().replace(" ", "_")}.png')
    plt.close()

# Plot ACF/PACF for all differencing orders
for i, diff_series in enumerate(ts_diffs):
    plot_acf_pacf(diff_series, f"Product_001 (d={i})")

# Periodogram Analysis
def plot_periodogram(ts, detrend='linear', title=''):
    # Calculate the time delta in days between observations
    time_delta = pd.Series(ts.index[1:] - ts.index[:-1]).mode()[0].days
    
    # Prepare the signal
    signal_data = ts.values
    if detrend == 'linear':
        signal_data = signal.detrend(signal_data)
    
    # Calculate Periodogram
    frequencies, spectrum = signal.periodogram(signal_data, fs=1/time_delta)
    
    # Convert frequencies to periods (in days)
    periods = 1/frequencies[1:]  # Skip the first value (infinity)
    spectrum = spectrum[1:]
    
    # Create period bands for annotation
    period_bands = {
        'Weekly': 7,
        'Bi-weekly': 14,
        'Monthly': 30,
        'Quarterly': 90,
        'Semi-annual': 180,
        'Annual': 365
    }
    
    # Plot
    plt.figure(figsize=(15, 8))
    plt.plot(periods, spectrum)
    plt.xscale('log')  # Use log scale for better visualization
    plt.yscale('log')
    
    # Add vertical lines and annotations for common periods
    max_power = np.max(spectrum)
    for label, period in period_bands.items():
        if period < max(periods):
            plt.axvline(x=period, color='r', alpha=0.3, linestyle='--')
            plt.annotate(label, xy=(period, max_power), 
                        xytext=(period, max_power*1.1),
                        rotation=45, ha='right')
    
    plt.grid(True)
    plt.title(f'Periodogram {title}')
    plt.xlabel('Period (days)')
    plt.ylabel('Power Spectral Density')
    plt.tight_layout()
    plt.savefig(f'periodogram_{title.lower().replace(" ", "_")}.png')
    plt.close()

    # Find dominant periods
    peak_indices = signal.find_peaks(spectrum)[0]
    dominant_periods = periods[peak_indices]
    dominant_powers = spectrum[peak_indices]
    
    # Sort by power and get top 5
    top_periods = sorted(zip(dominant_powers, dominant_periods), reverse=True)[:5]
    
    print(f"\nDominant Cycles ({title}):")
    for power, period in top_periods:
        # Convert period to nearest common time unit
        if period < 7:
            print(f"- {period:.1f} days")
        elif period < 30:
            print(f"- {period:.1f} days (approximately {period/7:.1f} weeks)")
        elif period < 365:
            print(f"- {period:.1f} days (approximately {period/30:.1f} months)")
        else:
            print(f"- {period:.1f} days (approximately {period/365:.1f} years)")

# Perform periodogram analysis on original and differenced series
print("\n=== Periodogram Analysis ===")
plot_periodogram(ts, title='Original Series')
for i, diff_series in enumerate(ts_diffs[1:], 1):
    plot_periodogram(diff_series, title=f'Differenced Series (d={i})')

# Calculate optimal p and q values based on ACF and PACF
def suggest_p_q(series, max_lags=40, threshold=0.05):
    acf_values = acf(series, nlags=max_lags)
    pacf_values = pacf(series, nlags=max_lags)
    
    # Get confidence intervals
    confidence_interval = stats.norm.ppf(1 - threshold/2) / np.sqrt(len(series))
    
    # Find where ACF and PACF cross the confidence interval
    significant_acf = np.where(np.abs(acf_values[1:]) > confidence_interval)[0]
    significant_pacf = np.where(np.abs(pacf_values[1:]) > confidence_interval)[0]
    
    # Suggest p and q
    p = significant_pacf[-1] + 1 if len(significant_pacf) > 0 else 0
    q = significant_acf[-1] + 1 if len(significant_acf) > 0 else 0
    
    return p, q

p, q = suggest_p_q(ts_diff)

print("\nRecommended ARIMA parameters:")
print(f"p (AR order): {p}")
print(f"d (differencing): {d}")
print(f"q (MA order): {q}")

print("\nNote: These are statistical suggestions. You might want to try variations")
print("of these parameters when fitting the actual ARIMA model.")
