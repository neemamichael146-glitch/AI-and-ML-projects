# Global Superstore Data Science Project

## Overview
End-to-end Global Superstore project covering:
- Data cleaning
- Exploratory Data Analysis
- Business analytics
- Feature engineering
- Profit prediction
- Model comparison
- Model persistence
- Streamlit dashboard

## Dataset
The project uses the uploaded `superstore.csv` file.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows:
```powershell
venv\Scripts\activate
pip install -r requirements.txt
```

## Notebook

From the project root:

```bash
jupyter notebook
```

Open:

`notebooks/Global_Superstore_Analysis.ipynb`

Run the notebook from top to bottom. It will create:
- `data/processed/superstore_clean.csv`
- `models/best_profit_model.pkl`
- `models/model_metadata.pkl`

## Dashboard

After training:

```bash
streamlit run dashboard/app.py
```

## Model
The notebook compares:
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The best model is selected by test-set R² and saved for dashboard inference.

## Important note
Profit prediction includes `sales` as an input feature. This is useful for demonstrating predictive analytics, but for a stricter business forecasting study, a separate sales-forecasting model should be developed without using future sales information.
