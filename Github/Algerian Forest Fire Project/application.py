import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from flask import Flask, jsonify, request, render_template

application = Flask(__name__)
app = application

# Import model and scaler
Ridge_Model = pickle.load(open('Models/Ridge_Model.pkl', 'rb'))
Standard_Scaler = pickle.load(open('Models/scalar.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        New_Data = Standard_Scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
        result = Ridge_Model.predict(New_Data)

        return render_template('home.html', result=result[0])  # variable name matches HTML
    else:
        return render_template('home.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0")
