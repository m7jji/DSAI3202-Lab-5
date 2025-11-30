import os
import joblib
import json
import numpy as np

def find_model_file(model_dir, pattern_exts=(".pkl", ".joblib")):
    for root, dirs, files in os.walk(model_dir):
        for f in files:
            if f.lower().endswith(pattern_exts):
                return os.path.join(root, f)
    return None

def init():
    global model
    
    model_dir = os.getenv("AZUREML_MODEL_DIR", None)
    print("AZUREML_MODEL_DIR:", model_dir)
    
    if not model_dir:
        model_dir = "."
        print("Falling back to current directory:", model_dir)

    print("Files in model_dir:", os.listdir(model_dir))
    print("Files in .:", os.listdir("."))

    model_file = find_model_file(model_dir)
    print("Resolved model_file:", model_file)
    
    if model_file is None:
        raise FileNotFoundError(
            f"No model (.pkl/.joblib) found under model_dir={model_dir}."
        )
    
    model = joblib.load(model_file)
    print("Model loaded successfully!")


def run(raw_data):

    payload = json.loads(raw_data)
   
    X = np.array(payload["features"]).reshape(1, -1)
    pred = model.predict(X)[0]
    
    return {"prediction": int(pred)}
