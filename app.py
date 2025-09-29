from flask import Flask, request, render_template
import model

app = Flask(__name__)

predict = model.load_service()

@app.route("/", methods=["GET", "POST"])
def home():
    prediction, error = None, None
    if request.method == "POST":
        text = (request.form.get("text") or "").strip()
        if not text:
            error = "Please enter some text."
        else:
            try:
                prediction = predict(text)
            except Exception as e:
                error = f"Prediction failed: {e}"
    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(debug=True, threaded=True)
