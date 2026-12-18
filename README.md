# House Price Prediction using Machine Learning

Academic project by Hamza Kiry (2025), with reproducibility and interface improvements added in December 2026. The original notebook is retained as historical exploratory work.

## Current data availability
The original notebook refers to `house.csv` and later `data.csv`, but neither file is included in the repository. The dataset source, licence and currency still need to be documented from the original copy. No replacement dataset or new real-world performance is fabricated. Historical notebook outputs are not validated results of the new workflow.

## Improvements
- Explicit feature whitelist, schema validation and counts of excluded rows.
- Positive-price target population; no repeated trimming of the most expensive properties.
- Split before fitted preprocessing. Median imputation, scaling and location encoding live inside scikit-learn pipelines, including cross-validation.
- Address-grouped split when complete street identifiers are present, preventing the same address from appearing on both sides of the split. Addresses are not predictors.
- Linear regression, Ridge and random forest compared using three-fold training validation MAE. One selected model evaluated on the reserved test set, alongside a median-price baseline.
- MAE, RMSE, R², observed/predicted and residual charts.
- Streamlit interface: CSV input, comparison, diagnostics, report download and educational prediction.

## Run locally
Install dependencies with `python -m pip install -r requirements.txt`.
Start with `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8782`.
Import your authorised original CSV in the local interface. Column `price` is required; recognised numerical features include `sqft_living`, `bedrooms`, `bathrooms`, `floors` and the other original notebook features. Optional `city` and `statezip` support location encoding. Surface units are square feet; confirm the price currency from the original source. At least 50 valid rows are required.

Command-line training: `python housing.py --data path/to/house.csv --output reports/run`.
The report contains the data fingerprint, split strategy, validation scores and test metrics. Do not commit private transaction data.

## Verification
`python -m unittest discover -s tests -v` uses explicitly synthetic fixtures to check validation, training, missing values and an unseen city. Synthetic test scores are not project performance claims.

## Limitations
Historical educational data cannot establish current market values. Random splits do not measure future-period forecasting. Without complete property identifiers, duplicate-property leakage cannot be ruled out. There is no certified valuation or deployment claim. The source dataset is required before comparing real results.

## Screenshots of the actual interface
These captures show the application before data import. They contain no synthetic model results and were captured from the running application in December 2026.

![House Price Prediction desktop interface before importing data](docs/screenshots/interface-1440.png)

[View the mobile screenshot](docs/screenshots/interface-390.png)

## Methodology and checks
See [the methodology review](docs/METHODOLOGY.md) for the corrections to the original experiment. GitHub Actions runs the Python checks. The complete upload, comparison and estimation workflow was also checked locally with an explicitly synthetic technical fixture; its scores are not published as model performance.
