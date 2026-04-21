import json
import joblib
import numpy as np
import os

# 1. INIT: This runs ONCE when your Azure server starts up.
def init():
    global model
    
    # AZURE_MODEL_DIR is a system variable Azure creates automatically.
    # It points to the folder where Azure placed your registered model.
    model_path = os.path.join(os.getenv('AZURE_MODEL_DIR'), 'model.joblib')
    
    # Note: If your extracted file is a .pkl, change 'model.joblib' to 'model.pkl' above, 
    # and use pickle.load() instead of joblib.load() if necessary.
    model = joblib.load(model_path)

# 2. RUN: This runs EVERY TIME your React frontend sends a POST request.
def run(raw_data):
    try:
        # Step A: Parse the incoming JSON data
        # We expect the React frontend to send data like: {"data": [[25, 3, 85]]}
        parsed_data = json.loads(raw_data)['data']
        
        # Step B: Convert to a NumPy array and ask the brain for a prediction
        input_array = np.array(parsed_data)
        result = model.predict(input_array)
        
        # Step C: Convert the numpy result back to a standard list and return as JSON
        return json.dumps({"prediction": result.tolist()})
        
    except Exception as e:
        # If anything crashes (like sending the wrong data shape), return the exact error message
        return json.dumps({"error": str(e)})
