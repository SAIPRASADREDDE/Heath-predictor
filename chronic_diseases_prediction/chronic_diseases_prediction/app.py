from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('disease_encoder.pkl', 'rb') as file:
    disease_encoder = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('predict.html')
    data = [float(request.form[field]) for field in ['Age', 'BMI', 'Glucose', 'BP', 'Cholesterol', 'Smoking', 'Exercise', 'Kidney Issue', 'Lung Issue', 'Family History', 'Obesity']]
    data_scaled = scaler.transform([data])
    prediction = disease_encoder.inverse_transform(model.predict(data_scaled))[0]
    return jsonify({'prediction': prediction})

if __name__ == '__main__':
    app.run(debug=True)
