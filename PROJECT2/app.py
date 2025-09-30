from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import os

app = Flask(__name__)

df = pd.read_csv("corrected_fashion_dataset.csv")

label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object' and col not in ["user_id", "recommended"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

target_encoder = LabelEncoder()
df["recommended"] = target_encoder.fit_transform(df["recommended"])

X = df.drop(["user_id","recommended"], axis=1)
y = df["recommended"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

@app.route("/")
def index():
    # Pass dropdown options to HTML
    options = {col: list(le.classes_) for col, le in label_encoders.items()}
    return render_template("index.html", options=options)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        input_data = {}

    
        for col, le in label_encoders.items():
            if col in data and isinstance(data[col], str):
                input_data[col] = le.transform([data[col]])[0]

        
        numeric_cols = ["body_temperature_C", "breathability_score", "heat_retention_score", "trend_score"]
        for col in numeric_cols:
            if col in data:
                input_data[col] = float(data[col]) 

        
        input_df = pd.DataFrame([input_data])
        input_df = input_df[X.columns] 

        pred = model.predict(input_df)[0]
        dress_name = target_encoder.inverse_transform([pred])[0]

        
        img_file = dress_name.lower().replace(" ", "") + ".png"
        img_path = f"/static/images/{img_file}"
        if not os.path.exists("." + img_path):
            img_path = ""

        return jsonify({"dress_name": dress_name, "img_path": img_path})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    import sys
    if "ipykernel" in sys.modules:
        app.run(debug=True, use_reloader=False)
    else:
        app.run(debug=True)

    
