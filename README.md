# CrediScope — Credit Risk Prediction

A React + Vite frontend and Flask API for the IEEE credit-risk research project. It trains six classifiers on the supplied `Loan_Default.csv`, reports actual hold-out metrics, supports individual predictions, and compares majority-voting and soft-voting combined predictions.

## Included
- Uploaded `Loan_Default.csv` and the uploaded research paper PDF.
- Six models: Logistic Regression, Random Forest, XGBoost, Gradient Boosting, SVM (calibrated LinearSVC), and KNN.
- Shared preprocessing approach: median imputation + StandardScaler for numeric columns; most-frequent imputation + OneHotEncoder (`handle_unknown="ignore"`, `max_categories=10`) for categorical columns.
- 80:20 stratified train/test split, random state 42.
- Dashboard, dataset preview and missing-value summary, model evaluation, individual prediction, combined prediction, research overview, and local prediction history.
- Dark/light theme toggle. Public access; no authentication.
- Local SQLite history.

## Dataset note — read before presenting results
The paper states 148,670 records, 34 columns, and 32 input features. The CSV uploaded with this conversation contains **27,979 records and 34 columns**. The implementation trains on the actual CSV included in `backend/data/Loan_Default.csv`; it does not fabricate or hardcode the paper's reported accuracy values. The split sizes and metrics shown by the website are calculated from this supplied file.

Target mapping: `Status=0` means Non-default; `Status=1` means Default. `ID` and `Status` are excluded from model input.

## Requirements
- Python 3.11 or newer recommended. The included model artifacts were trained with the exact package versions pinned in `backend/requirements.txt`.
- Node.js 20 or newer and npm.
- 4+ GB free RAM recommended. Model training can take several minutes depending on CPU/RAM.

## Windows setup

### 1. Start Flask backend
Open Command Prompt in the project folder and run:

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Backend: http://127.0.0.1:5000

### 2. Start React frontend
Open a second Command Prompt in the project folder:

```bat
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

The frontend calls `http://127.0.0.1:5000/api` by default. To change it, create `frontend/.env` with:

```env
VITE_API_URL=http://127.0.0.1:5000/api
```

## First-time training
Open the website and go to **Model Evaluation**, then click **Train / retrain all models**. Training is also triggered automatically if a prediction is requested before model files exist. Keep the backend terminal open while training. The trained model files and reports are stored locally in:
- `backend/models/`
- `backend/reports/metrics.json`
- `backend/reports/feature_schema.json`

You can retrain after replacing the CSV by clicking the retrain button. Keep the same target column name (`Status`) and binary labels 0/1.

## Prediction behavior
- Individual prediction runs the selected classifier.
- Combined prediction runs all six classifiers and displays each output.
- Majority voting uses the six hard class predictions; a 3–3 tie is resolved using the mean default probability.
- Soft voting averages the six predicted default probabilities and uses a 0.50 threshold.
- Combined predictions are saved to `backend/database/predictions.sqlite`.

The probability values are model estimates, not calibrated real-world borrower default likelihoods unless separately validated. This is a research prototype, not a lending decision system.

## API
- `GET /api/health`
- `GET /api/overview`
- `GET /api/dataset`
- `GET /api/feature-schema`
- `POST /api/train`
- `POST /api/predict/individual` — JSON: `{"model":"Random Forest","features":{...}}`
- `POST /api/predict/combined` — JSON: `{"features":{...}}`
- `GET /api/history`
- `GET /api/research-paper`

Prediction `features` must contain all 32 feature names expected by the training CSV. The React UI builds the form from the trained schema.

## Research integrity / limitations
A single random hold-out split does not prove cross-dataset or cross-institution generalization. The paper itself notes this limitation and flags unusually high tree-model accuracy for further checks such as data leakage and duplicate records. Review the newly calculated confusion matrices, class-wise performance, ROC-AUC, and data leakage risks before claiming robust real-world performance. Do not use predictions as the sole basis for credit approval or rejection.

## Deployment
For a real public deployment, host Flask and React separately, configure `VITE_API_URL` to the deployed API, enable HTTPS, add request validation/rate limiting, secure prediction history, and use a production WSGI server (for example Gunicorn on Linux). This starter is configured for local development and has no user authentication.
