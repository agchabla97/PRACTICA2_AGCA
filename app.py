from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Cargar modelo entrenado
model = joblib.load("models/modelo_wine_quality.pkl")

@app.route("/")
def home():
    return "API Wine Quality funcionando"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)

    return jsonify({
        "prediccion": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
