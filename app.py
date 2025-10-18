
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np

app = Flask(__name__)

# Example classes
classes=['anger', 'fear', 'joy', 'love', 'sadness', 'surprise']

# Load your trained model
model = tf.keras.models.load_model("Emotion_analysis.keras")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    sentence = request.form["sentence"]
    # Convert sentence to a batch of 1
    sen_batch = tf.constant([sentence])
    # Get model probabilities
    model_prob = model.predict(sen_batch)
    # Get predicted index
    model_pred = int(tf.argmax(model_prob, axis=1)[0])
    prediction = classes[model_pred]
    return render_template("index.html", prediction=prediction, sentence=sentence)

if __name__ == "__main__":
    app.run(debug=True)