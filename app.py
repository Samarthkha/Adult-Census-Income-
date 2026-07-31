from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/income_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "age": int(request.form["age"]),
        "workclass": request.form["workclass"],
        "fnlwgt": int(request.form["fnlwgt"]),
        "education": request.form["education"],
        "education.num": int(request.form["education_num"]),
        "marital.status": request.form["marital_status"],
        "occupation": request.form["occupation"],
        "relationship": request.form["relationship"],
        "race": request.form["race"],
        "sex": request.form["sex"],
        "capital.gain": int(request.form["capital_gain"]),
        "capital.loss": int(request.form["capital_loss"]),
        "hours.per.week": int(request.form["hours_per_week"]),
        "native.country": request.form["native_country"]
    }

    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    return render_template(
        "index.html",
        prediction=f"Predicted Income: {prediction}"
    )


if __name__ == "__main__":
    app.run(debug=True)