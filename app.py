from flask import Flask
from flask import render_template,jsonify,request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle


app = Flask(__name__)

## import ridge regressor model and label encoder pickle file
random_forest=pickle.load(open("models/forest.pkl","rb"))
label_encoder=pickle.load(open("models/label.pkl","rb"))
standard_scaler=pickle.load(open("models/scaler.pkl","rb"))

@app.route('/',methods=['POST','GET'])
def index():
    #  <!-- Age	SystolicBP	DiastolicBP -->
    #      <!-- BS	BodyTemp	HeartRate -->
    if request.method == 'POST':
        Age = float(request.form['Age'])
        SystolicBP = float(request.form['SystolicBP'])
        DiastolicBP = float(request.form['DiastolicBP'])
        BS = float(request.form['BS'])
        BodyTemp = float(request.form['BodyTemp'])
        HeartRate = float(request.form['HeartRate'])
        scaled = standard_scaler.transform([[Age,SystolicBP,DiastolicBP,BS,BodyTemp,HeartRate]])
        result = random_forest.predict(scaled)
        result = result.ravel()
        final_result = label_encoder.inverse_transform(result)
        return render_template("index.html", result=final_result[0])
    else:
        return render_template("index.html")

if __name__ == '__main__':
    app.run('0.0.0.0', debug=True)