# Heart Disease Risk Prediction

A small PyTorch neural network predicts heart disease risk, with a Streamlit dashboard and a simple explanation of each prediction.

The work is split into four "agents" (data, features, prediction, explanation). They are plain Python classes run in a fixed order, not autonomous LLM agents.

## Results on 61 unseen records

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Neural network | 0.852 | 0.806 | 0.893 | 0.847 |
| Logistic regression | 0.869 | 0.812 | 0.929 | 0.867 |

## Run (PowerShell, inside this folder)

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

## Data
Cleveland subset of the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Janosi, Steinbrunn, Pfisterer, Detrano), CC BY 4.0. 303 records.

## Limitations
- Very small dataset and a single train/test split, so scores are uncertain.
- The explanation changes one value at a time and ignores interactions.
- A student demo, not for medical use. It is not deployed.
