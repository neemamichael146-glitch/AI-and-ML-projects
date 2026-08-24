import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(77)
n=5000

temperature = np.random.uniform(
    27.5,2,n

)
humidity = np.random.uniform(
    30,100,n
)
soil_moisture = np.random.uniform(
    5,95,n
)
rainfall = np.random.lognormal(
    3,1.8,n
)
environment_index = (
    0.03*temperature
    +0.02*humidity
    +0.04*soil_moisture
    +0.0001*rainfall
)
disease = (
    environment_index > np.median(environment_index)
).astype(int)

df = pd.DataFrame({
    "temperature":temperature,
    "humidity":humidity,
    "soil_moisture":soil_moisture,
    "rainfall":rainfall,
    "environment_index":environment_index,
    "disease":disease

})
output_directory=Path("/home/abel/GPTField/Abel/group3-ml-weekend-task/data")
output_directory.mkdir(
    parents=True,
    exist_ok=True
)
output_file=(
    output_directory/"group3_dataset.csv"
)
df.to_csv(output_file,index=False)

print("="*60)
print("GROUP 3 - AGRICULTURAL DISEASE DETECTION")
print("DATA GENERATION COMPLETED")
print("="*60)

print(f"\nNumber of observations:{len(df.columns)}")
print(f"\nNumber of variables:{len(df.columns)}")
print("\nDataset shape:")
print(df.shape)
print("\nVariables:")
print(df.columns.tolist())
print("\First 5 observatins:")
print(df.head())
print("\nDescriptive distribution:")
print(df["disease"].value_counts())
print("\nDisease percentage:")
print(df["disease"].value_counts(normalize=True).mul(100).round(2))
print(f"\nDataset saved to:{output_file}")
print("\n" + "="*60)