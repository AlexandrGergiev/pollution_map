CO₂ Emission Prediction & Visualization Platform

This project provides an interactive web-based tool for estimating CO₂-equivalent greenhouse gas emissions using national-scale energy, population, and electricity-mix features. It includes:

- A machine learning Random Forest model trained on energy and economic data (2015–2024)
- A Django web application featuring:
  - A fullscreen map dashboard
  - A CO₂ emissions calculator with editable feature fields

Features
--------

| Feature | Description |
|--------|-------------|
| Machine Learning Model | Random Forest Regression with feature scaling & feature importance output |
| Emission Calculator | Enter real or hypothetical energy/economic values and receive predicted CO₂ emissions |
| World Map View | Leaflet-based embedded visualization |
| Model & Input Defaults | Uses median values from training set for convenience |


Installation
------------

git clone <your-repo-url>
cd <your-project-folder>
python -m venv venv
source venv/bin/activate    # Linux/macOS
venv\Scripts\activate       # Windows
pip install -r requirements.txt

(Optional) Retrain the Model
----------------------------

python model_training.py

This will:

- Train and evaluate the model
- Save:
  - trained_emission_model.joblib
  - feature_medians.json

Run the Web Application
-----------------------

python manage.py migrate
python manage.py runserver

Visit in browser:
http://127.0.0.1:8000/

License
-------

MIT License

Copyright (c) [2025] [Dmitriy Dogonkin]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the “Software”), to deal
in the Software without restriction, including without limitation the rights    
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell      
copies of the Software, and to permit persons to whom the Software is          
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in     
all copies or substantial portions of the Software.                            

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,      
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE   
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER        
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, 
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN     
THE SOFTWARE.
