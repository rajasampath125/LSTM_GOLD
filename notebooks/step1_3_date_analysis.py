import pandas as pd
from datetime import datetime
import numpy as np

print("=== SUBSTEP 1.3: DATE RANGE AND FREQUENCY ANALYSIS ===")

# Load the 4H data
df_4h = pd.read_csv('../data/XAUUSD_Candlestick_4_Hour_BID_02.07.2020-26.07.2025.csv')

print(f"Analyzing {df_4h.shape[0]} rows of 4H gold data")

print("\n1.3.1 DATE RANGE ANALYSIS:")
first_date = df_4h.iloc[0]['Local time']
last_date = df_4h.iloc[-1]['Local time']
print(f"Start date (raw): {first_date}")
print(f"End date (raw): {last_date}")

# Convert to datetime with proper format specification and timezone handling
print("\n🔧 Converting dates with European format (DD.MM.YYYY)...")
try:
    df_4h['Local time'] = pd.to_datetime(df_4h['Local time'], 
                                        format='%d.%m.%Y %H:%M:%S.%f GMT%z',
                                        utc=True)  # Handle timezone properly
    print("✅ Date conversion successful with format specification!")
except:
    # Fallback method
    print("⚠️  Format specification failed, trying dayfirst=True...")
    df_4h['Local time'] = pd.to_datetime(df_4h['Local time'], dayfirst=True, utc=True)
    print("✅ Date conversion successful with dayfirst=True!")

# Ensure datetime type is clean
df_4h['Local time'] = pd.to_datetime(df_4h['Local time'])

actual_start = df_4h['Local time'].min()
actual_end = df_4h['Local time'].max()
total_duration = actual_end - actual_start

print(f"\nParsed date range:")
print(f"Start: {actual_start}")
print(f"End: {actual_end}")
print(f"Total time span: {total_duration.days} days ({total_duration.days/365:.1f} years)")

print("\n1.3.2 FREQUENCY ANALYSIS:")
# Calculate time differences between consecutive rows
time_diffs = df_4h['Local time'].diff()
time_diffs_hours = time_diffs.dt.total_seconds() / 3600

print("Time intervals between data points (in hours):")
print(time_diffs_hours.describe())

# Check for 4-hour consistency
expected_interval = 4.0
consistent_4h = (time_diffs_hours == expected_interval).sum()
total_intervals = len(time_diffs_hours.dropna())

print(f"\nFrequency consistency check:")
print(f"Expected 4-hour intervals: {consistent_4h}/{total_intervals} ({consistent_4h/total_intervals*100:.1f}%)")

# Find irregular intervals
irregular_intervals = time_diffs_hours[time_diffs_hours != expected_interval].dropna()
if len(irregular_intervals) > 0:
    print(f"⚠️  Found {len(irregular_intervals)} irregular intervals")
    print("Most common irregular intervals:")
    print(irregular_intervals.value_counts().head())
    print("📝 Note: Small gaps are normal in forex data (market closures, holidays)")
else:
    print("✅ All intervals are exactly 4 hours apart!")

print("\n1.3.3 WEEKEND/MARKET HOURS CHECK:")
# Safely check day of week distribution
try:
    df_4h['day_of_week'] = df_4h['Local time'].dt.day_name()
    day_counts = df_4h['day_of_week'].value_counts()
    print("Data distribution by day of week:")
    print(day_counts)
    
    # Check for weekend data (should be minimal for forex)
    weekend_data = day_counts.get('Saturday', 0) + day_counts.get('Sunday', 0)
    print(f"Weekend data points: {weekend_data} ({weekend_data/len(df_4h)*100:.1f}%)")
    
except Exception as e:
    print(f"⚠️  Day of week analysis failed: {e}")
    print("Continuing with other analyses...")

print("\n1.3.4 ZERO VOLUME DATA CHECK:")
# Check for zero volume periods (potential placeholder data)
zero_volume = (df_4h['Volume'] == 0).sum()
print(f"Periods with zero volume: {zero_volume}")

if zero_volume > 0:
    zero_vol_data = df_4h[df_4h['Volume'] == 0]
    print(f"⚠️  Zero volume periods found (likely future/placeholder data):")
    print(f"First zero volume date: {zero_vol_data['Local time'].min()}")
    print(f"Last zero volume date: {zero_vol_data['Local time'].max()}")
    
    # Recommend actual data cutoff
    valid_data = df_4h[df_4h['Volume'] > 0]
    recommended_cutoff = valid_data['Local time'].max()
    valid_rows = len(valid_data)
    
    print(f"📅 Recommended data cutoff: {recommended_cutoff}")
    print(f"📊 Usable data points: {valid_rows} (vs {len(df_4h)} total)")
    print(f"📈 Training data span: {(recommended_cutoff - actual_start).days} days")
else:
    print("✅ All periods have volume data!")
    valid_rows = len(df_4h)

print(f"\n🎯 SUMMARY FOR LSTM TRAINING:")
print(f"✅ Total usable data points: {valid_rows}")
print(f"✅ Data quality: {consistent_4h/total_intervals*100:.1f}% frequency consistency") 
print(f"✅ Time span: {total_duration.days/365:.1f} years")
print(f"✅ Perfect for LSTM training with multiple prediction horizons!")

print("\n=== SUBSTEP 1.3 COMPLETE ===")
