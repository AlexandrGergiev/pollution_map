from flask import Flask, render_template, request
from .calculator.predict_one import calculate_emissions, defaults

app = Flask(__name__)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    if request.method == "POST":
        input_data = {f: float(request.form.get(f, 0)) for f in defaults.keys()}
        kt, mt = calculate_emissions(input_data)
        result = {"kt": kt, "mt": mt}

    return render_template("features.html", defaults=defaults, result=result)


@app.route("/")
def home():
    return render_template("features.html", defaults=defaults)