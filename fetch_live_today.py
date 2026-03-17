"""
Fetch today's live intraday data and compute developing Market Profile.
Designed to run while the market is still open.
"""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

# === CONFIG ===
TICKER = "^NSEI"
FREQ = 30  # minutes for TPO resampling
TPO_SPACING = 2

# === Download today's 1-min data ===
today = date.today()
tomorrow = today + timedelta(days=1)

print(f"Fetching live data for {TICKER} on {today}...")
data = yf.download(
    tickers=TICKER,
    start=today,
    end=tomorrow,
    interval="1m",
    ignore_tz=True,
    progress=False,
)

if data.empty:
    print("ERROR: No data returned. Market may not be open yet.")
    exit()

# Flatten multi-level columns if needed
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data.columns = ["Open", "High", "Low", "Close", "Volume"]
print(f"Got {len(data)} bars (1-min) from {data.index[0]} to {data.index[-1]}")

# === Resample to 30-min ===
df_rs = (
    data.resample(f"{FREQ}min")
    .agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    .dropna()
)

print(f"Resampled to {len(df_rs)} bars ({FREQ}-min)")

# === Compute tick size ===
from tpo_helper_v2 import get_ticksize

tick_size = get_ticksize(data, freq=FREQ) + TPO_SPACING
print(f"Tick size: {tick_size}")

# === Generate TPO Profile ===
# Create price levels
day_high = df_rs["High"].max()
day_low = df_rs["Low"].min()
day_open = df_rs.iloc[0]["Open"]
day_close = df_rs.iloc[-1]["Close"]

price_levels = np.arange(day_low, day_high + tick_size, tick_size)

# Assign TPO letters (A=first 30min, B=second, etc.)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
tpo_count = {}  # price_level -> count
tpo_letters = {}  # price_level -> list of letters

for i, (idx, row) in enumerate(df_rs.iterrows()):
    letter = letters[i] if i < len(letters) else letters[-1]
    bar_high = row["High"]
    bar_low = row["Low"]

    for price in price_levels:
        if bar_low <= price <= bar_high:
            if price not in tpo_count:
                tpo_count[price] = 0
                tpo_letters[price] = []
            tpo_count[price] += 1
            tpo_letters[price].append(letter)

# === Calculate POC, VA ===
if not tpo_count:
    print("ERROR: No TPO data generated.")
    exit()

# Sort by price
sorted_prices = sorted(tpo_count.keys())
tpo_values = [tpo_count[p] for p in sorted_prices]
total_tpo = sum(tpo_values)

# POC = price with max TPO
poc_idx = np.argmax(tpo_values)
poc = sorted_prices[poc_idx]

# Value Area = 70% of total TPOs, expanding from POC
va_target = int(total_tpo * 0.70)
va_tpo = tpo_values[poc_idx]
va_upper = poc_idx
va_lower = poc_idx

while va_tpo < va_target:
    upper_add = tpo_values[va_upper + 1] if va_upper + 1 < len(sorted_prices) else 0
    lower_add = tpo_values[va_lower - 1] if va_lower - 1 >= 0 else 0

    if upper_add >= lower_add:
        va_upper += 1
        va_tpo += upper_add
    else:
        va_lower -= 1
        va_tpo += lower_add

    if va_upper >= len(sorted_prices) - 1 and va_lower <= 0:
        break

vah = sorted_prices[min(va_upper, len(sorted_prices) - 1)]
val = sorted_prices[max(va_lower, 0)]

# === Initial Balance (first 2 bars = first 60 min) ===
ib_bars = min(2, len(df_rs))
ib_data = df_rs.iloc[:ib_bars]
ib_high = ib_data["High"].max()
ib_low = ib_data["Low"].min()
ib_range = ib_high - ib_low

# IB extensions
ib_ext_up = max(0, day_high - ib_high)
ib_ext_down = max(0, ib_low - day_low)

# === Rotation Factor ===
rf = 0
for i in range(1, len(data)):
    if data.iloc[i]["Close"] > data.iloc[i - 1]["Close"]:
        rf += 1
    elif data.iloc[i]["Close"] < data.iloc[i - 1]["Close"]:
        rf -= 1
    if data.iloc[i]["High"] > data.iloc[i - 1]["High"]:
        rf += 1
    elif data.iloc[i]["High"] < data.iloc[i - 1]["High"]:
        rf -= 1
    if data.iloc[i]["Low"] > data.iloc[i - 1]["Low"]:
        rf += 1
    elif data.iloc[i]["Low"] < data.iloc[i - 1]["Low"]:
        rf -= 1

# === Find LVNs (local minima in TPO distribution) ===
lvns = []
for i in range(1, len(sorted_prices) - 1):
    if tpo_values[i] < tpo_values[i - 1] and tpo_values[i] < tpo_values[i + 1]:
        if tpo_values[i] <= 2:  # Only significant LVNs
            lvns.append(sorted_prices[i])

# === Previous day reference (from market_data.txt last entry) ===
print("\n" + "=" * 60)
print(f"DEVELOPING MARKET PROFILE — {today}")
print(f"Time: {datetime.now().strftime('%H:%M')} IST")
print(f"Periods completed: {len(df_rs)} ({FREQ}-min bars)")
print("=" * 60)

print(f"\n{'=' * 40}")
print("  TODAY'S SESSION (DEVELOPING)")
print(f"{'=' * 40}")
print(f"  Open:       {int(day_open)}")
print(f"  High:       {int(day_high)}")
print(f"  Low:        {int(day_low)}")
print(f"  Last:       {int(day_close)}")
print(f"  Range:      {int(day_high - day_low)} pts")
print(f"{'=' * 40}")
print(f"  POC:        {int(poc)}")
print(f"  VAH:        {int(vah)}")
print(f"  VAL:        {int(val)}")
print(f"{'=' * 40}")
print(f"  IB High:    {int(ib_high)}")
print(f"  IB Low:     {int(ib_low)}")
print(f"  IB Range:   {int(ib_range)} pts")
print(f"  IB Ext Up:  {int(ib_ext_up)} pts")
print(f"  IB Ext Down:{int(ib_ext_down)} pts")
print(f"{'=' * 40}")
print(f"  Rot Factor: {rf}")
print(f"  LVNs:       {[int(l) for l in lvns] if lvns else 'None'}")
print(f"{'=' * 40}")

# Previous day context
print("\n  PREVIOUS DAY (Feb 24):")
print("  yPOC: 25418 | yVAH: 25508 | yVAL: 25378")
print("  yHigh: 25641 | yLow: 25328 | yClose: 25460")

# Opening type
print("\n  OPENING ANALYSIS:")
ypoc, yvah, yval = 25418, 25508, 25378
if day_open > yvah:
    open_type = "Open ABOVE yesterday's Value Area (Gap Up)"
elif day_open >= yval:
    open_type = "Open WITHIN yesterday's Value Area"
else:
    open_type = "Open BELOW yesterday's Value Area (Gap Down)"
print(f"  {open_type}")
print(f"  Open vs yPOC: {'+' if day_open > ypoc else ''}{int(day_open - ypoc)} pts")

# TPO profile display
print(f"\n{'=' * 40}")
print("  TPO PROFILE (developing)")
print(f"{'=' * 40}")
for price in reversed(sorted_prices):
    letters_str = "".join(tpo_letters.get(price, []))
    marker = ""
    if price == poc:
        marker = " <-- POC"
    elif abs(price - vah) < tick_size:
        marker = " <-- VAH"
    elif abs(price - val) < tick_size:
        marker = " <-- VAL"
    elif abs(price - ib_high) < tick_size:
        marker = " [IBH]"
    elif abs(price - ib_low) < tick_size:
        marker = " [IBL]"
    if letters_str:
        print(f"  {int(price):>6}: {letters_str}{marker}")

print(f"\n{'=' * 60}")
print("Done.")
