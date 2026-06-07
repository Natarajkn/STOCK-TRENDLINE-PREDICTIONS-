import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create models folder
os.makedirs("models", exist_ok=True)

DATA_FOLDER = "data"

for file in os.listdir(DATA_FOLDER):

    if not file.endswith(".csv"):
        continue

    stock_name = file.replace(".csv", "")
    file_path = os.path.join(DATA_FOLDER, file)

    print(f"\nProcessing {stock_name}...")

    try:
        # Read CSV
        df = pd.read_csv(file_path)

        # Handle Yahoo Finance multi-header format
        if "Date" not in df.columns:
            df = pd.read_csv(file_path, skiprows=2)

        # Rename first column if required
        if df.columns[0] != "Date":
            df.rename(columns={df.columns[0]: "Date"}, inplace=True)

        # Convert columns to numeric
        numeric_cols = ["Open", "High", "Low", "Close", "Volume"]

        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Remove missing values
        df = df.dropna()

        # Features
        X = df[["Open", "High", "Low", "Volume"]]

        # Target
        y = df["Close"]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # Train model
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)

        mse = mean_squared_error(y_test, y_pred)
        rmse = mse ** 0.5

        r2 = r2_score(y_test, y_pred)

        # Save model
        model_path = os.path.join(
            "models",
            f"{stock_name}.pkl"
        )

        joblib.dump(model, model_path)

        print(f"Model saved: {model_path}")
        print(f"MAE  : {mae:.2f}")
        print(f"RMSE : {rmse:.2f}")
        print(f"R²   : {r2:.4f}")

    except Exception as e:
        print(f"Error processing {stock_name}: {e}")

print("\nAll models trained successfully!")
