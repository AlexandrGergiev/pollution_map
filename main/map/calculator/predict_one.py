import joblib
import pandas as pd
import json
import os
from django.conf import settings


def calculate_emissions(input_data=None):
    model_path = os.path.join(settings.BASE_DIR, "map", "calculator", "trained_emission_model.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    pipe = joblib.load(model_path)
    features = pipe.named_steps["prep"].transformers_[0][2]

    medians_path = os.path.join(settings.BASE_DIR, "map", "calculator", "feature_medians.json")

    try:
        with open(medians_path, "r") as f:
            defaults = json.load(f)
    except FileNotFoundError:
        defaults = {f: 0.0 for f in features}

    if input_data is None:
        input_data = defaults

    data = {f: float(input_data.get(f, defaults.get(f, 0.0))) for f in features}
    X_manual = pd.DataFrame([data], columns=features)
    pred_kt = pipe.predict(X_manual)[0]
    pred_mt = pred_kt / 1000
    print(features)

    return pred_kt, pred_mt


defaults = {
    "gdp": 124412.0,
    "population": 6953369.5,
    "coal_consumption": 28.614,
    "gas_consumption": 167.548,
    "oil_consumption": 169.5025,
    "biofuel_consumption": 0.064,
    "electricity_generation": 10.77,
    "primary_energy_consumption": 52.753,
    "coal_electricity": 0.0,
    "oil_electricity": 0.56,
    "hydro_electricity": 0.75,
    "low_carbon_electricity": 1.805,
    "other_renewable_electricity": 0.03,
    "renewables_electricity": 1.75,
    "nuclear_electricity": 0.0,
    "wind_electricity": 0.01,
    "gas_electricity": 0.455,
    "solar_electricity": 0.05
}