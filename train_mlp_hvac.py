"""
AI312 Assignment 5 - ANN / MLP Regression for HVAC Fan Power
Student: Ahmed Hesham Ramadan | ID: 24030005

Dataset: HVAC_NE_EC_19-21.csv
Target: Power (fan power, kW)
The CSV uses semicolon separators.
Run:
    pip install pandas numpy scikit-learn matplotlib joblib
    python train_mlp_hvac.py --data HVAC_NE_EC_19-21.csv
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
import joblib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="HVAC_NE_EC_19-21.csv")
    parser.add_argument("--output", default="assignment5_outputs")
    args = parser.parse_args()

    import os
    os.makedirs(args.output, exist_ok=True)

    data = pd.read_csv(args.data, sep=";")
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], utc=True)
    data = data.sort_values("Timestamp").reset_index(drop=True)

    # Cyclical time features
    hour = data["Timestamp"].dt.hour + data["Timestamp"].dt.minute / 60
    month = data["Timestamp"].dt.month
    data["hour_sin"] = np.sin(2*np.pi*hour/24)
    data["hour_cos"] = np.cos(2*np.pi*hour/24)
    data["month_sin"] = np.sin(2*np.pi*month/12)
    data["month_cos"] = np.cos(2*np.pi*month/12)

    features = [
        "T_Supply", "T_Return", "SP_Return", "T_Saturation", "T_Outdoor",
        "RH_Supply", "RH_Return", "RH_Outdoor",
        "hour_sin", "hour_cos", "month_sin", "month_cos"
    ]
    target = "Power"
    X, y = data[features], data[target]

    # Chronological 80/20 split: future observations are held out for testing.
    split = int(len(data) * 0.80)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)

    results = {
        "MLP Regressor": prediction,
        "Mean baseline": baseline_prediction
    }
    rows = []
    for name, values in results.items():
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, values),
            "RMSE": np.sqrt(mean_squared_error(y_test, values)),
            "R2": r2_score(y_test, values)
        })
    results_df = pd.DataFrame(rows)
    print("\\nEvaluation on chronological test set:")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(args.output, "metrics_comparison.csv"), index=False)

    # Save predictions
    pd.DataFrame({
        "Timestamp": data["Timestamp"].iloc[split:].astype(str).to_numpy(),
        "Actual_Power_kW": y_test.to_numpy(),
        "Predicted_Power_kW": prediction
    }).to_csv(os.path.join(args.output, "test_predictions.csv"), index=False)

    # Plot sample of the test period
    plt.figure(figsize=(10, 4))
    plt.plot(y_test.iloc[:500].to_numpy(), label="Actual")
    plt.plot(prediction[:500], label="Predicted")
    plt.xlabel("Test observation (15-minute interval)")
    plt.ylabel("Fan power (kW)")
    plt.title("Actual vs Predicted Fan Power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "actual_vs_predicted.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(model.named_steps["mlp"].loss_curve_)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("MLP Training Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "training_loss.png"), dpi=160)
    plt.close()

    joblib.dump(model, os.path.join(args.output, "mlp_hvac_model.joblib"))
    print("\\nTraining iterations:", model.named_steps["mlp"].n_iter_)
    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("Outputs saved in:", args.output)

if __name__ == "__main__":
    main()
