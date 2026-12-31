# %%
import pandas as pd

import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


# %%
df = pd.read_csv("carvana.csv")
df.head()

# %%
df.info()
df.describe()
df.tail()
df.isnull().sum()
df.duplicated().sum()

# %%
df[df["Year"] > 2026]

# %%
df["Year"] = df["Year"].astype(str).str[:4].astype(int)
df.head()

# %%
X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# %%
numeric_features = ["Miles", "Year"]
categorical_features = ["Name"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# %%
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

pipeline.fit(X_train, y_train)

# %%
y_pred = pipeline.predict(X_test)
y_pred

# %%
comparison = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

comparison.head(10)

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# %%
# Get User Input
name = input("Enter Car Name: ").strip()
year = int(input("Enter Model Year: "))
miles = int(input("Enter Miles Driven: "))

# Convert Input into DataFrame
car_data = pd.DataFrame({
    "Name": [name],
    "Year": [year],
    "Miles": [miles]
})

# Predict Car Price
prediction = pipeline.predict(car_data)

# Display Predicted Price
print(f"Estimated Car Price: ${prediction[0]:,.2f}")

# %%
joblib.dump(pipeline, "car_price_pipeline.pkl")

# %%

