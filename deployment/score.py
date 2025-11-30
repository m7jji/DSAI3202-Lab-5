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
    if not model_dir:
       
        model_dir = "."
   
    model_file = find_model_file(model_dir)
    if model_file is None:
      
        raise FileNotFoundError(f"No model (.pkl/.joblib) found under model_dir={model_dir}. Files: {os.listdir('.')}")
  
    model = joblib.load(model_file)
   
    globals()["model"] = model

def run(raw_data):

    payload = json.loads(raw_data)
   
    X = np.array(payload["features"]).reshape(1, -1)
    pred = model.predict(X)[0]
    
    return {"prediction": int(pred)}
