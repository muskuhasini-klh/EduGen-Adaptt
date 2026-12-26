# EduGen-Adapt Website

A Flask prototype based on the uploaded EduGen-Adapt notebook and model archive.

## Features
- Student display-name login (prototype only; not institutional authentication)
- Dashboard and session progress history
- Learner profile prediction using the supplied early-prediction Random Forest model
- Retrieval over the supplied eight-item Python-loop knowledge base
- Topic lesson page, practice quiz, answer feedback and score-based adaptive difficulty

## Run locally
1. Install Python 3.10 or 3.11 (recommended for compatibility with the saved scikit-learn model).
2. Open this folder in VS Code.
3. Create and activate a virtual environment:
   - Windows PowerShell: `py -3.11 -m venv .venv` then `.venv\\Scripts\\Activate.ps1`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `python app.py`
6. Open `http://127.0.0.1:5000`.

## Important implementation notes
- The saved early-prediction model and its 25 feature columns are loaded from `models/`.
- The supplied project ZIP does not contain Qwen model weights or a running inference service. Therefore the website's lesson generator currently uses the supplied knowledge base and a transparent retrieval-grounded template. It does not pretend to be live Qwen generation.
- To enable Qwen generation, connect a separately installed Qwen2.5-1.5B-Instruct inference runtime and replace `make_learning_content()` with that runtime call.
- The uploaded model was serialized with scikit-learn 1.6.1. Use the pinned version above; loading with a different version may produce warnings or incompatibilities.
- The dataset target is derived from final course results. Predictions are experimental educational signals, not validated diagnoses or high-stakes decisions.
- Quiz questions currently serve as a functional UI demonstration and are generic templates, not an automatically generated validated assessment bank.
- Login is a local prototype display-name session, not secure production authentication. Do not deploy publicly without authentication, privacy, security, CSRF and data-protection work.
