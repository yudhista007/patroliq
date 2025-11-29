# data_step1_preprocess.py
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import pyarrow as pa, pyarrow.parquet as pq
from datetime import datetime
import math

# CONFIG
CSV_URL = "https://data.cityofchicago.org/api/views/ijzp-q8t2/rows.csv?accessType=DOWNLOAD"
OUT_DIR = "data"
OUT_PARQUET = os.path.join(OUT_DIR, "chicago_crimes_500k.parquet")
CHUNK_SIZE = 200_000   # tune depending on memory
TARGET_SAMPLE = 500_000
DATE_COL = "Date"      # dataset column name for timestamp

os.makedirs(OUT_DIR, exist_ok=True)

def parse_dates(df):
    # try to parse dataset Date field; original format often: '01/01/2010 12:00:00 AM'
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors='coerce')
    return df

def basic_feature_engineering(df):
    df = df.copy()
    df['Hour'] = df[DATE_COL].dt.hour
    df['DayOfWeek'] = df[DATE_COL].dt.day_name()
    df['Month'] = df[DATE_COL].dt.month
    df['Year'] = df[DATE_COL].dt.year
    df['Is_Weekend'] = df['DayOfWeek'].isin(['Saturday', 'Sunday']).astype(int)
    # season: winter(12,1,2), spring(3-5), summer(6-8), fall(9-11)
    df['Season'] = pd.cut(df['Month'], bins=[0,2,5,8,11,12],
                          labels=['Winter','Spring','Summer','Fall','Winter_alt'],
                          right=True).replace({'Winter_alt':'Winter'})
    return df

# We'll collect chunks that have successfully parsed Date, then keep top TARGET_SAMPLE by Date
buffer = []

# stream read
reader = pd.read_csv(CSV_URL, chunksize=CHUNK_SIZE, iterator=True, low_memory=False)

for chunk in tqdm(reader, desc="Reading CSV chunks"):
    chunk = parse_dates(chunk)
    # drop rows with no Date
    chunk = chunk[chunk[DATE_COL].notnull()]
    if chunk.empty:
        continue
    # for safety, coerce lat/lon
    for c in ['Latitude','Longitude']:
        if c in chunk.columns:
            chunk[c] = pd.to_numeric(chunk[c], errors='coerce')
    buffer.append(chunk)

    # keep memory reasonable: if buffer gets big, concatenate and keep only top by Date
    if sum(len(df) for df in buffer) > TARGET_SAMPLE * 3:
        big = pd.concat(buffer, ignore_index=True)
        big = big.sort_values(DATE_COL, ascending=False).head(TARGET_SAMPLE)
        buffer = [big]  # shrink

# final concat & take most recent TARGET_SAMPLE
if not buffer:
    raise SystemExit("No data read. Check CSV_URL or connection.")
big = pd.concat(buffer, ignore_index=True)
big = big.sort_values(DATE_COL, ascending=False).head(TARGET_SAMPLE)
big = big.reset_index(drop=True)

# Basic validation / cleaning:
# - Drop rows missing both lat & lon
if 'Latitude' in big.columns and 'Longitude' in big.columns:
    big = big.dropna(subset=['Latitude','Longitude'], how='all')  # keep rows with at least one coordinate
# - Flag obvious out-of-range coords
if 'Latitude' in big.columns:
    # Chicago roughly lat 41.6-42.1 lon -88.0 to -87.4
    lat_mask = big['Latitude'].between(41.4, 42.2)
    lon_mask = big['Longitude'].between(-88.1, -87.2)
    big['Coord_Valid'] = lat_mask & lon_mask

# Feature engineeing
big = basic_feature_engineering(big)

# Quick missingness report
missing_report = big.isnull().sum().sort_values(ascending=False)
print("Top missing counts:\n", missing_report.head(20))

# Save to parquet
print("Saving Parquet to:", OUT_PARQUET)
big.to_parquet(OUT_PARQUET, index=False)

# Save a small validation CSV head & metadata
big.head(200).to_csv(os.path.join(OUT_DIR, "sample_head.csv"), index=False)
meta = {
    "rows_saved": len(big),
    "columns": list(big.columns),
    "date_range_max": str(big[DATE_COL].max()),
    "date_range_min": str(big[DATE_COL].min())
}
import json
with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("Done. Rows:", len(big))
