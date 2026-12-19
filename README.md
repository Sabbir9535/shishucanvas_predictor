# ShishuCanvas Purchase Predictor

A Streamlit dashboard that estimates the probability that a visitor session ends in a purchase.

> **Important:** the models were trained on **simulated** sessions (`data/shishucanvas-dataset.csv`), not on real
> ShishuCanvas visitors. The project demonstrates a complete ML pipeline; its numbers are not a forecast of real sales.

## What is inside

```
shishucanvas_predictor/
├── app.py                         Streamlit dashboard (run this)
├── requirements.txt               Python packages (scikit-learn is pinned, see below)
├── src/
│   ├── predict.py                 Loads models, validates a session, returns probabilities
│   └── calibrate_stage3.py        Fits the checkout-stage probability calibrator
├── models/
│   ├── stage1_browse.joblib       Visitor browsing, no cart yet       (HistGradientBoosting)
│   ├── stage2_cart.joblib         Visitor has items in the cart       (HistGradientBoosting)
│   ├── stage3_checkout.joblib     Visitor started checkout            (Random Forest)
│   ├── stage3_calibrator.joblib   Small logistic calibrator for stage 3
│   ├── model_info.json            Features, categories and model choice per stage
│   └── calibration.json           Calibration results
├── reports/model_results/         metrics.json, model_comparison.csv (from Colab)
├── data/
│   ├── shishucanvas-dataset.csv   Simulated training data (20,000 sessions)
│   └── sample_sessions.csv        300 sessions to try the Batch tab
├── notebooks/shishucanvas_colab_train.ipynb   Training notebook (Google Colab)
└── tests/                         pytest checks (models load, validation, app runs)
```

## Run it in VS Code

1. Install **Python 3.10, 3.11 or 3.12** (scikit-learn 1.6.1 does not yet support the newest Python versions).
2. Open this folder in VS Code (`File > Open Folder`).
3. Open a terminal (`Terminal > New Terminal`) and create an environment:

   Windows:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```
   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Install packages and start the app:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. The browser opens at http://localhost:8501.

Select the `.venv` interpreter in VS Code (`Ctrl+Shift+P` > *Python: Select Interpreter*) so imports resolve.

### If the model will not load
You will see "The saved model could not be loaded". The models were saved with **scikit-learn 1.6.1**; run
`pip install scikit-learn==1.6.1 joblib==1.6.0`.

## How it works

The dashboard picks a model from how far the session has progressed:

| Stage | Chosen when | Model | Test ROC-AUC |
|---|---|---|---|
| 1 Browsing | no items in cart | HistGradientBoosting | 0.785 |
| 2 Cart | items in cart, checkout not started | HistGradientBoosting | 0.965 |
| 3 Checkout | checkout started | Random Forest | 0.995 |

Three models are used because a purchase can only happen after checkout. A single model that sees checkout
columns would simply read the answer off `checkout_started`.

**Tabs:** *Predict one visitor* (form + examples), *Batch (CSV)* (score many sessions, download results),
*Model performance*, *About & limits*.

## Run the tests
```
python -m pytest
```

## Retrain the model
1. Open `notebooks/shishucanvas_colab_train.ipynb` in Google Colab and run the cells (upload `data/shishucanvas-dataset.csv`).
2. Download `new_model_files.zip` and copy its `models/` and `reports/` folders over this project's folders.
3. Refit the checkout calibrator: `python -m src.calibrate_stage3`
4. `python -m pytest` then `streamlit run app.py`.

If you change the feature list, update `src/predict.py` (`add_derived`, `validate_session`) and the form in `app.py`.

## Using real ShishuCanvas data later
Log one row per session from WooCommerce with the same columns as `data/shishucanvas-dataset.csv`
(page counts and durations per page type, cart events and value in BDT, checkout steps, traffic/device fields,
visit number, and the final `purchase` flag). Then retrain with the notebook. Do not reuse these simulated
results as real accuracy.

## Limits
- Simulated data: patterns such as "returning visitors buy more" are assumptions built into the simulation.
- Only 2.2% of sessions buy, so the browsing-stage model has little signal (PR-AUC about 0.10).
- Only the checkout-stage probability is calibrated; browsing and cart probabilities are best read as a ranking.
- Features are full-session totals; on a live site they are partial, which will shift real-world performance.
