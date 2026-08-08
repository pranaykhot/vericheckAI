from flask import Flask, request, render_template
import joblib
from preprocess import clean_text


history = []


def map_prediction(pred):
    return "Fake News" if pred == 0 else "Real News"


model = joblib.load("results/fake_news_model.pkl")
vectorizer = joblib.load("results/vectorizer.pkl")


def predict_news(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return map_prediction(pred)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        article_text = request.form["text"]
        prediction = predict_news(article_text)
        history.append((article_text, prediction))
    return render_template("index.html", prediction=prediction, history=history)

if __name__ == "__main__":
    app.run(debug=True)
