import pandas as pd
import numpy as np

df = pd.read_csv(
    r"D:\vedang\Neural-Sequence-Lab\data\household_power_consumption.txt",
    sep=";",
    low_memory=False
)

df.replace("?", np.nan, inplace=True)

df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

df.drop(columns=["Date", "Time"], inplace=True)

cols = df.columns.drop("Datetime")

df[cols] = df[cols].astype(float)

df = df.ffill()

df = df.interpolate()

df.set_index("Datetime", inplace=True)