# Lab 5 – Feature Engineering, Silver/Gold Pipeline & Deployment on Azure ML  
### Notebook-Based Implementation

This repository contains the complete notebook-based solution for **DSAI3202 – Lab 5**,

✔ Each notebook is separate  
✔ Each notebook does one job  
✔ Structure similar to Databricks workflow  
✔ Fully implemented in **Azure ML Workspace Notebooks**  

---



##  **Notebook Overview**

### **1. Bronze Layer — Data Ingestion**
Notebook: `bronze_ingestion.ipynb`

- Reads local MRI dataset (`yes/`, `no/`)
- Uploads programmatically to ADLS Gen2:
raw/tumor_images/yes/
raw/tumor_images/no/

- Registers **Azure ML Data Asset**: `tumor_images_raw:1`

---

### **2. Silver Layer — Image Feature Extraction**
Notebook: `_silver_feature_extraction.ipynb`

Extracted image features using:

#### **Filters**
- Entropy  
- Gaussian  
- Sobel  
- Prewitt  
- Hessian  
- Gabor  

#### **GLCM features**
Angles: 0°, 45°, 90°, 135°  
Properties:
- contrast  
- dissimilarity  
- homogeneity  
- ASM  
- energy  
- correlation  

Outputs:
- `features.parquet`  
- Logs:
- number of images  
- number of features  
- extraction time  
- compute SKU  

---

### **3. Silver+ Layer**
Notebook: `silverplus_feature_set_simulation.ipynb`

⚠ **Azure Feature Store is NOT available in subscriptions.**  
Therefore, a **simulated Silver+ layer** is used.

Outputs:
- `features_clean.parquet`
- `labels.parquet`

These serve as the “materialized feature set” for the Gold layer.

---

### **4. Gold Layer — Feature Selection + Training**
Notebook: `gold_feature_selection_and_training.ipynb`

Includes:
- Load Silver+ feature set
- Train/Test (80/20 stratified)
- Variance Threshold (baseline selection)
- Model training:
- **RandomForestClassifier**
- Metrics:
- Accuracy
- Precision
- Recall
- F1
- Confusion matrix (seaborn)
- Saves:
- `final_model.pkl`
- `selected_features.json`
- `metrics.json`

---

### **5. Deployment Layer — Online Endpoint**
Notebook: `deployment_endpoint_testing.ipynb`

Steps:
1. Register model in Azure ML
2. Create endpoint
3. Deploy scoring script
4. Send test request  
5. Get prediction

Also includes:
- Endpoint keys
- How to call endpoint
- Sample prediction output

---

##  Final Architecture (Notebook-Only Version)

Bronze (Images)
↓
Silver (Feature Extraction)
↓
Silver+ (Simulated Feature Set)
↓
Gold (Feature Selection + Training)
↓
Deployment (Online Endpoint)


---

## Important Note: Feature Store

Azure Feature Store is **not available**

This solution includes:
- Documentation inside Silver+ notebook
- A clean simulation of Feature Store output
- Fully compatible downstream processing

---

##  How to Run the Project

1. Open Azure ML Workspace  
2. Create a Compute Instance  
3. Upload all notebooks  
4. Run them in order:


5. Upload generated artifacts to GitHub.


##  Developer Details

- Implementation done fully in Azure ML Notebooks  
- No Databricks used  
- No Feature Store due to subscription limitations  
- GA component replaced by baseline feature selection  
  (Documented in Final Report)

---
