from flask import Flask, request, jsonify, render_template_string, send_from_directory
import os
import traceback
import csv
import warnings

# Use a non-GUI matplotlib backend so plots work safely under Flask
os.environ.setdefault("MPLBACKEND", "Agg")

from sklearn.exceptions import DataConversionWarning

# Silence noisy sklearn warnings about column-vector y
warnings.filterwarnings("ignore", category=DataConversionWarning)

import Single  # uses existing RandomForest training + prediction pipeline
import RandomForest as RF
import SVM as SV
import KNN as knn


app = Flask(__name__)


# Simple HTML template for the Flask UI:
PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Detecting Phishing Website</title>
    <style>
      body {
        font-family: Arial, sans-serif;
        background: radial-gradient(circle at top, #1d4ed8 0, #020617 55%);
        margin: 0;
        padding: 0;
        color: #020617;
      }
      .container {
        max-width: 900px;
        margin: 40px auto;
        background: #f9fafb;
        border-radius: 14px;
        padding: 28px 40px 40px;
        box-shadow: 0 18px 45px rgba(15,23,42,0.5);
      }
      h1 {
        text-align: center;
        margin-bottom: 24px;
        color: #0b1120;
        letter-spacing: 0.05em;
      }
      label {
        display: block;
        margin-top: 16px;
        font-weight: bold;
        color: #111827;
      }
      input[type="text"] {
        width: 100%;
        padding: 8px 10px;
        margin-top: 4px;
        border-radius: 4px;
        border: 1px solid #cbd5f5;
        box-sizing: border-box;
        background-color: #eef2ff;
      }
      button {
        padding: 10px 16px;
        border-radius: 4px;
        border: none;
        cursor: pointer;
        background-color: #0f766e;
        color: #ffffff;
        font-weight: bold;
      }
      button:hover {
        background-color: #115e59;
      }
      .message {
        margin-top: 24px;
        padding: 12px 16px;
        border-radius: 4px;
      }
      .message.error {
        background-color: #ffe6e6;
        color: #b30000;
        border: 1px solid #fecaca;
      }
      .message.success {
        background-color: #ecfdf5;
        color: #065f46;
        border: 1px solid #6ee7b7;
      }
      .meta {
        margin-top: 8px;
        font-size: 0.9em;
        color: #555;
      }
      .section {
        margin-top: 24px;
      }
      .actions-row {
        margin-top: 20px;
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
        align-items: center;
      }
      .models {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0;
      }
      .graphs {
        margin-top: 24px;
      }
      .graphs h2 {
        margin-bottom: 12px;
      }
      .metrics-table {
        border-collapse: collapse;
        margin-bottom: 16px;
        width: 100%;
        max-width: 400px;
      }
      .metrics-table th,
      .metrics-table td {
        border: 1px solid #ccc;
        padding: 6px 8px;
        text-align: left;
        font-size: 0.9em;
      }
      .metrics-table th {
        background-color: #f3f3f3;
      }
      .graphs img {
        max-width: 100%;
        margin-bottom: 16px;
        border: 1px solid #ddd;
        border-radius: 4px;
      }
    </style>
  </head>
  <body>
    <div class="container">
      <h1>Detecting Phishing Website</h1>

      <form method="post" enctype="multipart/form-data">
        <label for="dataset_file">Select Dataset (CSV file)</label>
        <input type="file" id="dataset_file" name="dataset_file" accept=".csv">

        <label for="url">Enter URL</label>
        <input type="text" id="url" name="url" value="{{ url or '' }}" placeholder="https://example.com or suspicious link">

        <div class="section">
          <div class="actions-row">
            <button type="submit" name="action" value="predict">Prediction</button>
            <div class="models">
              <button type="submit" name="action" value="rf">Random Forest</button>
              <button type="submit" name="action" value="svm">SVM</button>
              <button type="submit" name="action" value="knn">KNN</button>
            </div>
          </div>
        </div>
      </form>

      {% if error %}
      <div class="message error">
        {{ error }}
      </div>
      {% endif %}

      {% if prediction is not none %}
      <div class="message success">
        URL Prediction is <strong>{{ prediction }}</strong>
      </div>
      {% endif %}

      {% if info %}
      <div class="message success">
        {{ info }}
      </div>
      {% endif %}

      <div class="graphs">
        {% if current_model_name %}
        <h2>{{ current_model_name }} Graphs</h2>
        {% if metrics %}
        <table class="metrics-table">
          <thead>
            <tr><th>Metric</th><th>Value</th></tr>
          </thead>
          <tbody>
            {% for row in metrics %}
            <tr>
              <td>{{ row.Parameter }}</td>
              <td>{{ row.Value }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
        {% endif %}
        {% endif %}

        {% if rf_metrics_img %}
        {% if rf_feature_img %}<img src="{{ rf_feature_img }}" alt="Random Forest Feature Selection">{% endif %}
        <img src="{{ rf_metrics_img }}" alt="Random Forest Metrics">
        {% endif %}

        {% if svm_metrics_img %}
        {% if svm_feature_img %}<img src="{{ svm_feature_img }}" alt="SVM Feature Selection">{% endif %}
        <img src="{{ svm_metrics_img }}" alt="SVM Metrics">
        {% endif %}

        {% if lr_metrics_img %}
        {% if lr_feature_img %}<img src="{{ lr_feature_img }}" alt="LR Feature Selection">{% endif %}
        <img src="{{ lr_metrics_img }}" alt="LR Metrics">
        {% endif %}

        {% if knn_metrics_img %}
        {% if knn_feature_img %}<img src="{{ knn_feature_img }}" alt="KNN Feature Selection">{% endif %}
        <img src="{{ knn_metrics_img }}" alt="KNN Metrics">
        {% endif %}

        {% if dt_metrics_img %}
        {% if dt_feature_img %}<img src="{{ dt_feature_img }}" alt="DT Feature Selection">{% endif %}
        <img src="{{ dt_metrics_img }}" alt="DT Metrics">
        {% endif %}
      </div>
    </div>
  </body>
  </html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    """
    Web form:
    - Choose dataset via file picker (or default data.csv)
    - Enter URL in text box
    - Click 'Prediction' to check phishing/legitimate (Random Forest)
    - Click a model button to see that model's metrics/graphs
    """
    # Default dataset path
    data_path = "data.csv" if os.path.exists("data.csv") else ""
    url = ""
    prediction_value = None
    prediction_label = None
    error_message = None
    info_message = None
    current_model = None

    if request.method == "POST":
        # Handle file upload for dataset
        uploaded = request.files.get("dataset_file")
        if uploaded and uploaded.filename:
            save_path = os.path.join(os.getcwd(), "uploaded_data.csv")
            uploaded.save(save_path)
            data_path = save_path
        # Fallback to existing data.csv if no upload
        elif os.path.exists("data.csv"):
            data_path = "data.csv"

        url = (request.form.get("url") or "").strip()
        action = request.form.get("action") or ""

        if not data_path or not os.path.exists(data_path):
            error_message = "Select a valid dataset CSV file."
        else:
            try:
                if action == "predict":
                    current_model = None
                    if not url:
                        error_message = "Enter a URL to predict."
                    else:
                        prediction = Single.process(data_path, url)
                        raw = prediction[0]
                        # Map common label encoding (-1/1) to human text
                        try:
                            cls = int(raw)
                        except Exception:
                            cls = raw
                        # In this project we interpret 1 as phishing, -1 as legitimate
                        if cls == 1:
                            prediction_label = "Phishing"
                        elif cls == -1:
                            prediction_label = "Legitimate"
                        else:
                            prediction_label = f"Class {cls}"
                        prediction_value = cls
                        # Do not show an extra info banner for simple prediction
                        info_message = None
                elif action in {"rf", "svm", "knn"}:
                    current_model = action
                    try:
                        if action == "rf":
                            RF.process(data_path)
                        elif action == "svm":
                            SV.process(data_path)
                        elif action == "knn":
                            knn.process(data_path)
                        info_message = "Model metrics and graphs generated successfully."
                    except Exception as model_exc:
                        # Handle pandas/seaborn option issues gracefully
                        if "mode.use_inf_as_na" in str(model_exc):
                            info_message = (
                                "Model metrics generated. Some plots were skipped due to a "
                                "pandas / seaborn version mismatch."
                            )
                        else:
                            raise
                else:
                    error_message = "Click 'Prediction' or one of the model buttons."
            except Exception as exc:
                error_message = f"Error while processing: {exc}"

    def img_path(filename: str):
        path = os.path.join("results", filename)
        if os.path.exists(path):
            return f"/results/{filename}"
        return None

    # Only show graphs and metrics for the last-selected model
    rf_feature = rf_metrics_img = svm_feature = svm_metrics_img = None
    knn_feature = knn_metrics_img = None
    metrics_rows = []

    metrics_file_map = {
        "rf": "RFMetrics.csv",
        "svm": "SVMMetrics.csv",
        "knn": "KNNMetrics.csv",
    }

    if current_model == "rf":
        rf_feature = img_path("RFFeatureSelection.png")
        rf_metrics_img = img_path("RFMetricsValue.png")
    elif current_model == "svm":
        svm_feature = img_path("SVMFeatureSelection.png")
        svm_metrics_img = img_path("SVMMetricsValue.png")
    elif current_model == "knn":
        knn_feature = img_path("KNNFeatureSelection.png")
        knn_metrics_img = img_path("KNNMetricsValue.png")

    # Load numeric metrics from the model's CSV file if present
    metrics_file = metrics_file_map.get(current_model)
    if metrics_file:
        metrics_path = os.path.join("results", metrics_file)
        if os.path.exists(metrics_path):
            with open(metrics_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    metrics_rows.append(
                        {
                            "Parameter": row.get("Parameter", ""),
                            "Value": row.get("Value", ""),
                        }
                    )

    model_name_map = {
        "rf": "Random Forest",
        "svm": "SVM",
        "knn": "KNN",
    }

    return render_template_string(
        PAGE_TEMPLATE,
        data_path=data_path,
        url=url,
        prediction=prediction_label,
        error=error_message,
        info=info_message,
        current_model_name=model_name_map.get(current_model, ""),
        metrics=metrics_rows,
        rf_feature_img=rf_feature,
        rf_metrics_img=rf_metrics_img,
        svm_feature_img=svm_feature,
        svm_metrics_img=svm_metrics_img,
        knn_feature_img=knn_feature,
        knn_metrics_img=knn_metrics_img,
        dt_feature_img=None,
        dt_metrics_img=None,
    )


@app.route("/results/<path:filename>")
def results_files(filename: str):
    """Serve result images (metrics/feature selection graphs)."""
    return send_from_directory("results", filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON API compatible with the Tkinter prediction:
    Request JSON:
        {
          "data_path": "data.csv",
          "url": "https://example.com"
        }
    Response JSON:
        {
          "url": "...",
          "data_path": "...",
          "prediction": <class_value>
        }
    """
    try:
        data = request.get_json(silent=True) or {}
        data_path = (data.get("data_path") or "").strip()
        url = (data.get("url") or "").strip()

        if not data_path or not url:
            return jsonify({"error": "Both 'data_path' and 'url' are required."}), 400

        if not os.path.exists(data_path):
            return (
                jsonify(
                    {
                        "error": "Dataset not found",
                        "details": f"Path '{data_path}' does not exist.",
                    }
                ),
                400,
            )

        prediction = Single.process(data_path, url)
        result = prediction[0]

        return jsonify(
            {
                "url": url,
                "data_path": data_path,
                "prediction": int(result) if hasattr(result, "__int__") else result,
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
    # Run the Flask web app. Open http://127.0.0.1:5000/ in your browser.
    app.run(host="0.0.0.0", port=5000, debug=True)

