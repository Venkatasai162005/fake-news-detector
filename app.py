from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model files
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))
dataset_accuracy = pickle.load(open("accuracy.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Detect page
@app.route("/detect")
def detect():
    return render_template("detect.html")

# About page
@app.route("/about")
def about():
    return render_template("about.html")

# Prediction logic
@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["news"]

    # Convert text into vector
    vector = tfidf.transform([text])

    # Get probabilities
    probabilities = model.predict_proba(vector)[0]
    classes = model.classes_

    # Map class → probability
    prob_dict = dict(zip(classes, probabilities))

    fake_prob = prob_dict.get("FAKE", 0)
    real_prob = prob_dict.get("REAL", 0)

    # Decide result based on probability
    if fake_prob > real_prob:
        result = "Fake"
        confidence = round(fake_prob * 100, 2)
    else:
        result = "Real"
        confidence = round(real_prob * 100, 2)

    return render_template(
        "detect.html",
        prediction=result,
        confidence=confidence,
        model_accuracy=dataset_accuracy
    )

# Run app
if __name__ == "__main__":
    app.run(debug=True)
