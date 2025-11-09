import pandas as pd
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

# -------------------------------------------
# 1) Load dataset
# -------------------------------------------
df = pd.read_csv("model_dataset_2015_2024_filled.csv")   # <— change path if needed
target = "target_energy_ghg"

# -------------------------------------------
# 2) Select features
# -------------------------------------------
base_features = [
    "gdp","population",
    "coal_consumption","gas_consumption","oil_consumption","biofuel_consumption",
    "electricity_generation","primary_energy_consumption"
]
electricity_features = [c for c in df.columns if c.endswith("_electricity")]
features = [c for c in base_features + electricity_features if c in df.columns]
features = [c for c in features if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]

df = df.dropna(subset=[target]).copy()

# -------------------------------------------
# 3) Time-based split
# -------------------------------------------
train = df[df["year"] <= 2022]
test  = df[df["year"] >= 2023]

X_train, y_train = train[features], train[target]
X_test,  y_test  = test[features],  test[target]

# -------------------------------------------
# 4) Train model
# -------------------------------------------
preprocess = ColumnTransformer([
    ("scale", StandardScaler(), features)
], remainder="drop")

model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)

pipe = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

pipe.fit(X_train, y_train)

# -------------------------------------------
# 5) Evaluate
# -------------------------------------------
y_pred = pipe.predict(X_test)
print(f"\nModel performance:")
print(f"R²:  {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):,.2f}")

# -------------------------------------------
# 6) Show most influential features (top 5)
# -------------------------------------------
importances = pipe.named_steps["model"].feature_importances_
fi = pd.DataFrame({"feature": features, "importance": importances})\
        .sort_values("importance", ascending=False)

top_feats = fi.head(5)["feature"].tolist()
print("\nMost influential features that drive emissions in this model:")
print(" • " + "\n • ".join(top_feats))

# Save medians of training data so the prediction script can use realistic defaults
feature_medians = X_train.median().to_dict()

import json
with open("feature_medians.json", "w") as f:
    json.dump(feature_medians, f, indent=2)

print("Saved feature medians to feature_medians.json")


import joblib
joblib.dump(pipe, "trained_emission_model.joblib")
print("\nModel saved as: trained_emission_model.joblib")