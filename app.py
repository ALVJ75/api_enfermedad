from flask import Flask, request, jsonify
import pandas as pd
import joblib

# Crear la app Flask
app = Flask(__name__)

# Cargar el modelo entrenado
modelo = joblib.load("modeloEntrenado.pkl")

# Endpoint raíz
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "API funcionando"})

# Endpoint para predecir
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Obtener los datos JSON enviados en la solicitud
        data = request.get_json()

        # Los campos que debemos mandar si o si
        expected_fields = ["age", "male", "sysBP", "totChol", "currentSmoker", "diabetes", "BMI"]
        for field in expected_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Convertir los datos en DataFrame
        df = pd.DataFrame([data])

        # Realizar la predicción
        prob = modelo.predict_proba(df)[:, 1][0]
        pred = modelo.predict(df)[0]

        # Devolver la respuesta en formato JSON
        return jsonify({
            "pred": int(pred),
            "prob": float(prob)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Flask usa el puerto 5000 por defecto
    app.run(debug=True)
