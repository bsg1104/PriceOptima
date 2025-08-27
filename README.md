PRICEOPTIMA — Pricing & Revenue Strategy

What I added
- `notebooks/priceoptima_data_prep.ipynb`: starter notebook to load Olist CSVs, build a product×week panel, clean, plot, estimate elasticity (OLS & IV), and simulate revenue.
- `src/streamlit_app.py`: minimal Streamlit app skeleton that reads `data/panel.parquet` and shows a revenue curve simulation.

Quick start
1. Download the Olist dataset from Kaggle and place the CSVs in `data/olist/` (files: `order_items.csv`, `products.csv`, `orders.csv`, `sellers.csv`).
2. Create and activate a virtualenv, then install dependencies:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

3. Run the notebook (Jupyter) or run the Streamlit app after saving the panel:

```sh
# In notebook: run cells and at the end save panel to parquet
panel.to_parquet('data/panel.parquet')

# Run the Streamlit app
streamlit run src/streamlit_app.py
```

Notes & next steps
- The notebook uses `freight_value` as a candidate instrument for price; verify the column exists in your CSV variant.
- Consider saving intermediate `panel` as Parquet for fast dashboard loading.
- I can now: (a) wire a full Streamlit dashboard UI, (b) run OLS/IV per-category and save elasticity table, (c) generate a 2-page report. Tell me which one to do next.

Compute per-category elasticities
--------------------------------

Once you have `data/panel.parquet`, you can compute category-level elasticity estimates (OLS and IV) with the provided script:

```sh
python src/compute_elasticities.py --panel data/panel.parquet --out data/elasticities
```

This writes `data/elasticities_ols.csv` and `data/elasticities_iv.csv` with columns: category, n_rows, beta, se, ci_lower, ci_upper, nobs (and an `error` column when estimation fails).

Next recommended steps:
- Run the compute script and examine categories with |beta| between 0 and 3 (typical elasticity range).
- Use the results to populate the Streamlit app's sidebar with per-category recommended prices.
