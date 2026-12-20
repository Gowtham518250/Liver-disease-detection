# ILPD classifier and Streamlit screening app

This project trains a binary classifier on the headerless Indian Liver Patient
Dataset (ILPD) CSV and provides a local Streamlit app. Selector `1` means liver
patient; selector `2` means not liver patient in the source dataset. The model
imputes blank lab values and compares logistic regression with a random forest
using stratified cross-validation.

## Run

From this directory, install the dependencies and pass the CSV path:

```powershell
py -m pip install -r requirements.txt
py train_model.py --data "C:\path\to\Indian Liver Patient Dataset (ILPD).csv"
```

By default, the script writes `artifacts\ilpd_classifier.joblib` and
`artifacts\evaluation.json`. The JSON report includes holdout metrics and
cross-validation scores.

## Run the Streamlit app

Install dependencies, then start the app from this directory:

```powershell
py -m pip install -r requirements.txt
streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (normally `http://127.0.0.1:8501`).
The app loads the saved model locally and does not write submitted lab values
to a database. Symptom notes remain in the local Streamlit session and are not
model inputs. Urgent warning signs block prediction and show local safety
guidance.

Groq is optional. Its API request contains only a fixed generic education
prompt; it never receives symptoms, lab values, or the model result.

To enable Groq, set the key in the server terminal before starting the app:

```powershell
$env:GROQ_API_KEY = "your-key"
streamlit run streamlit_app.py --server.address 127.0.0.1
```

Keep the key out of source files and the browser. `GROQ_MODEL` can optionally
select a different model. Without a key, local screening still works and the
Groq button stays disabled with setup instructions.

This small, imbalanced model is not clinically validated and must not be used
to diagnose, rule out illness, or change treatment. Consult a licensed
healthcare professional about symptoms and actual test results.
"# Liver-disease-detection" 
