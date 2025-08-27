# PriceOptima — Price Optimization Report (2 pages)

## Methods
We estimate price elasticities using log-log OLS regression of quantity on price at the category level. For robustness, we use heteroskedasticity-robust (HC3) standard errors. The log-log specification implies elasticity = d ln Q / d ln P.

Where available, we include an instrumental variables (IV) specification implemented with IV2SLS (from the `linearmodels` package) using a cost-based instrument. The IV specification controls for endogeneity in price caused by unobserved demand shocks that may correlate with price.

Controls and robustness: we recommend running additional specifications with product fixed effects and time dummies to account for time trends and persistent product-level heterogeneity. Sensitivity analyses should vary elasticity within the 95% CI to recompute optimal prices and revenue impacts.

---

## Findings
A summary table (from `outputs/elasticity_by_category.csv`) highlights which categories are elastic (elasticity magnitude > 1) or inelastic (|elasticity| < 1). Example conclusions from our sample data:

- Food: most elastic (e.g., -1.60) — consumers respond strongly to price changes.
- Books: least elastic (e.g., -1.31) — demand is relatively less sensitive.

(Include the actual table and plots from notebook outputs when generating the final PDF.)

---

## Recommendation
Using predicted revenue curves and grid-search optimization, we compute an optimal price per category based on current mean price and predicted demand. Recommendations include:

- Implement gradual price increases for categories where optimal price is higher than current price, starting with small A/B tests.
- For categories with high elasticity (e.g., Food), consider conservative increases and monitor units sold closely.

We also provide a downloadable CSV `outputs/price_recommendations.csv` with the recommended optimal prices and expected revenue.

---

## Implementation notes
- Dashboard: `dashboard/streamlit_app.py` connects to `data/panel_clean.parquet` and uses the CSV outputs to display interactive results.
- Reproducibility: the `notebooks/price_analysis.ipynb` runs the end-to-end pipeline and saves outputs to `outputs/`.

