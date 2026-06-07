import pandas as pd
import os

folder = "data"

for file in os.listdir(folder):
    if file.endswith(".csv"):
        path = os.path.join(folder, file)

        df = pd.read_csv(path, skiprows=2)

        df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

        df.to_csv(path, index=False)

        print("Fixed:", file)

print("All CSV files fixed!")