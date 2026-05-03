from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load artifacts
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Collect form input
        age = float(request.form["age"])
        sleep_hours = float(request.form["sleep_hours"])
        stress = float(request.form["stress"])
        activity = float(request.form["activity"])
        heart_rate = float(request.form["heart_rate"])
        steps = float(request.form["steps"])

        # Prepare & predict
        input_data = np.array([[age, sleep_hours, stress, activity, heart_rate, steps]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        prediction_label = le.inverse_transform(prediction)[0]

        return render_template("result.html", prediction=prediction_label)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
