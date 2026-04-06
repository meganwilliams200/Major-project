import sys
import json
import joblib
import pandas as pd
import os

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "../models/randomforestclassifier_pipeline(1).pkl")

model = joblib.load(MODEL_PATH)

# Input comes from Next.js
input_data = json.loads(sys.argv[1])

# Convert to DataFrame (VERY IMPORTANT)
df = pd.DataFrame([input_data])

# Predict
prediction = model.predict(df)[0]
probability = model.predict_proba(df)[0][1]

print(json.dumps({
    "prediction": int(prediction),
    "probability": float(probability)
}))
