from django.shortcuts import render
from .calculator.predict_one import calculate_emissions, defaults


def home(request):
    return render(request, 'home.html')


def about(request):
    return render(request, 'about.html')


def features(request):
    result = None
    if request.method == "POST":
        input_data = {
            k.lower().replace(" ", "_"): float(v)
            for k, v in request.POST.items() if k != 'csrfmiddlewaretoken'
        }
        kt, mt = calculate_emissions(input_data)
        result = {"kt": kt, "mt": mt}

    defaults_for_template = {k.replace("_", " "): v for k, v in defaults.items()}

    return render(request, "features.html", {
        "defaults": defaults_for_template,
        "result": result
    })
