"""
Reusable inference wrapper for the trained Global Superstore profit model.
Run from the project root:
    python src/model.py
"""

from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(_/home/missney/AI & ML BootCamp/Projects/global-superstore-project/data/raw/superstore.csv).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_profit_model.pkl"


class ProfitPredictionModel:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Run the notebook training section first."
            )
        self.model = joblib.load(self.model_path)

    def predict(self, data):
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        elif isinstance(data, list):
            data = pd.DataFrame(data)

        prediction = self.model.predict(data)
        return prediction


if __name__ == "__main__":
    model = ProfitPredictionModel()

    # Use categories that exist in your dataset when testing manually.
    sample = {
        "sales": 500.0,
        "quantity": 2,
        "discount": 0.10,
        "shipping_cost": 20.0,
        "category": "Technology",
        "sub_category": "Phones",
        "segment": "Consumer",
        "region": "West",
        "ship_mode": "Standard Class",
        "order_priority": "High",
        "market": "US"
    }

    try:
        prediction = model.predict(sample)[0]
        print(f"Predicted Profit: ${prediction:,.2f}")
    except Exception as exc:
        print("Prediction example could not run with the sample categories.")
        print("Reason:", exc)
        print("Run the notebook and use category values from df[col].unique().")
