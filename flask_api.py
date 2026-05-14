from flask import Flask, request, jsonify
import os
import joblib
import traceback

import Single  # uses existing training + prediction pipeline
import inputScript  # for direct feature computation if needed later


app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    """
    Simple landing page explaining available endpoints.
    """
    return jsonify(
        {
            "message": "Phishing detection API is running.",
            "endpoints": {
                "health": "/health",
                "predict": "/predict (POST, JSON: { 'url': ..., 'data_path': 'data.csv' })",
            },
        }
    ), 200


MODEL_PATH = os.path.join("results", "rf_final.pkl")


def ensure_model(path_to_csv: str) -> None:
    """
    Ensure that the RandomForest model pickle exists.
    If not present, train it using the existing Single.process pipeline.
    """
    if not os.path.exists(MODEL_PATH):
        # Train model once; Single.process will also produce a prediction,
        # which we ignore here. We just need the side-effect of saving rf_final.pkl.
        # A dummy URL is required by the existing function signature.
        dummy_url = "https://example.com"
        Single.process(path_to_csv, dummy_url)


@app.route("/health", methods=["GET"])
def health():
    """
    Simple health check.
    """
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict phishing / legitimate for a single URL.

    Expected JSON body:
    {
        "url": "<url to classify>",
        "data_path": "optional path to CSV dataset (defaults to 'data.csv')"
    }
    """
    try:
        data = request.get_json(silent=True) or {}
        url = data.get("url")
        data_path = data.get("data_path", "data.csv")

        if not url:
            return jsonify({"error": "Missing 'url' in request body"}), 400

        if not os.path.exists(data_path):
            return (
                jsonify(
                    {
                        "error": "Dataset not found",
                        "details": f"data_path '{data_path}' does not exist",
                    }
                ),
                400,
            )

        # Make sure a trained RF model exists; if not, train it once.
        ensure_model(data_path)

        # Load the trained model.
        model = joblib.load(MODEL_PATH)

        # Compute features for the incoming URL using existing feature pipeline.
        feature_vector = inputScript.process(url)

        # Run prediction.
        prediction = model.predict(feature_vector)

        # prediction is typically a 1D array; take the first element.
        result = prediction[0]

        return jsonify(
            {
                "url": url,
                "prediction": int(result) if hasattr(result, "__int__") else result,
                "model": "RandomForest",
            }
        )

    except Exception as exc:
        return (
            jsonify(
                {
                    "error": "Internal server error",
                    "details": str(exc),
                    "trace": traceback.format_exc(),
                }
            ),
            500,
        )


if __name__ == "__main__":
    # Default Flask dev server; you can override host/port when running.
    app.run(host="0.0.0.0", port=5000, debug=True)

