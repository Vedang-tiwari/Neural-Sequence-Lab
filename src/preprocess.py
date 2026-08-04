import pandas as pd
import numpy as np

# Load data
df = pd.read_csv(
    r"D:\vedang\Neural-Sequence-Lab\data\household_power_consumption.txt",
    sep=";",
    na_values="?",
    low_memory=False
)

df.replace("?", np.nan, inplace=True)

df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

# Remove old columns
df.drop(columns=["Date", "Time"], inplace=True)

# Convert numeric columns
numeric_cols = df.columns.drop("Datetime")
df[numeric_cols] = df[numeric_cols].apply(
    pd.to_numeric,
    errors="coerce"
)

# Remove duplicate timestamps
df.drop_duplicates(subset="Datetime", inplace=True)

# Sort chronologically
df.sort_values("Datetime", inplace=True)


# Set index
df.set_index("Datetime", inplace=True)

# Ensure one-minute frequency
df = df.asfreq("min")

# Fill missing values
df.interpolate(method="linear", inplace=True)

# Save cleaned data
#df.to_csv(r"data\household_power_consumption.csv")

"""
Read TXT
↓
Replace "?"
↓
Merge Date + Time
↓
Convert to float
↓
Handle Missing Values
↓
Set Datetime Index
↓
Save CSV
"""