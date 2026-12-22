"""Train the freight rate model and write both prediction files."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

TRAIN_FILE = "train-test.csv"
VALIDATION_FILE = "validation.csv"
TEMPLATE_FILE = "validation-predictions-template.csv"
DECEMBER_FILE = "december-chart-inputs.csv"
PREDICTIONS_OUT = "validation_predictions.csv"
DECEMBER_OUT = "december_predictions.csv"

TEST_START = "2025-09-01"  # train on Jan-Aug, test on Sep-Oct
LINEAR_FEATURES = ["log_distance", "weight", "is_reefer", "is_flatbed", "market_index", "days_since_start"]
TREE_FEATURES = ["distance", "weight", "is_reefer", "is_flatbed",
                 "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def clean_inputs(data, weight_median):
    """Fix the input columns. Used for training and for the files we predict."""
    data = data.copy()
    data["weight"] = data["weight"].abs().fillna(weight_median)
    daily_median = data.groupby("date")["market_index"].transform("median")
    data["market_index"] = data["market_index"].fillna(daily_median)
    return data


def add_features(data):
    data = data.copy()
    data["log_distance"] = np.log(data["distance"])
    data["is_reefer"] = (data["equipment"] == "Reefer").astype(int)
    data["is_flatbed"] = (data["equipment"] == "Flatbed").astype(int)
    data["days_since_start"] = (data["date"] - pd.Timestamp("2025-01-01")).dt.days
    return data


def train(data):
    """Linear regression learns the broad rules; LightGBM learns what is left over."""
    log_price = np.log(data["posted_rate"])
    linear = LinearRegression().fit(data[LINEAR_FEATURES], log_price)
    leftover = log_price - linear.predict(data[LINEAR_FEATURES])
    booster = LGBMRegressor(n_estimators=400, learning_rate=0.05, min_child_samples=40,
                            random_state=0, verbose=-1)
    booster.fit(data[TREE_FEATURES], leftover)
    return linear, booster


def predict(models, data):
    linear, booster = models
    log_pred = linear.predict(data[LINEAR_FEATURES]) + booster.predict(data[TREE_FEATURES])
    return np.exp(log_pred)


def main():
    raw = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
    validation = pd.read_csv(VALIDATION_FILE, parse_dates=["date"])

    # 1. Clean the training data (see eda.ipynb for the reasons)
    weight_median = raw["weight"].abs().median()
    train_data = clean_inputs(raw, weight_median)
    rpm = train_data["posted_rate"] / train_data["distance"]
    train_data = add_features(train_data[(rpm >= 1.5) & (rpm <= 4)])  # drop wrong prices

    # 2. Check the model on months it has not seen
    before = train_data[train_data["date"] < TEST_START]
    after = train_data[train_data["date"] >= TEST_START]
    test_error = (predict(train(before), after) - after["posted_rate"]).abs().mean()
    print(f"Test error on Sep-Oct (trained on Jan-Aug): ${test_error:.2f}")

    # 3. Train the final model on all ten months
    models = train(train_data)

    # 4. Predict validation.csv and fill the template
    validation = add_features(clean_inputs(validation, weight_median))
    predicted = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": predict(models, validation)})
    template = pd.read_csv(TEMPLATE_FILE)
    output = template[["load_id"]].merge(predicted, on="load_id", how="left")
    assert len(output) == 12_000 and output["predicted_rate"].notna().all()
    output["predicted_rate"] = output["predicted_rate"].round(2)
    output.to_csv(PREDICTIONS_OUT, index=False)
    print(f"Wrote {PREDICTIONS_OUT}")

    # 5. Predict the December chart rows
    december = pd.read_csv(DECEMBER_FILE, parse_dates=["date"])
    cities = pd.concat([raw, validation])
    latitude = cities.groupby("pickup")["pickup_lat"].first()
    longitude = cities.groupby("pickup")["pickup_lon"].first()
    december_features = december.copy()
    december_features["pickup_lat"] = december["pickup"].map(latitude)
    december_features["pickup_lon"] = december["pickup"].map(longitude)
    december_features["delivery_lat"] = december["delivery"].map(latitude)
    december_features["delivery_lon"] = december["delivery"].map(longitude)
    # The December file has no market_index, so use that day's median from validation.csv
    daily_market = validation.groupby("date")["market_index"].median()
    december_features["market_index"] = december["date"].map(daily_market)
    december_features = add_features(december_features)
    assert december_features[LINEAR_FEATURES + TREE_FEATURES].notna().all().all()

    december["predicted_rate"] = predict(models, december_features).round(2)
    december["date"] = december["date"].dt.strftime("%Y-%m-%d")
    december.to_csv(DECEMBER_OUT, index=False)
    print(f"Wrote {DECEMBER_OUT}")


if __name__ == "__main__":
    main()