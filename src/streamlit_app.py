import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(layout='wide', page_title='PriceOptima — Pricing Explorer')
st.title('PriceOptima — Pricing & Revenue Explorer')


@st.cache_data
def load_panel(path='data/panel.parquet'):
    return pd.read_parquet(path)


@st.cache_data
def load_elasticities(ols_path='data/elasticities_ols.csv', iv_path='data/elasticities_iv.csv'):
    res = {}
    if Path(ols_path).exists():
        res['ols'] = pd.read_csv(ols_path)
    else:
        res['ols'] = None
    if Path(iv_path).exists():
        res['iv'] = pd.read_csv(iv_path)
    else:
        res['iv'] = None
    return res


st.sidebar.header('Inputs')
st.sidebar.markdown('Select a category and a sample product to simulate pricing scenarios.')

st.write('Note: place the pre-processed panel dataset at `data/panel.parquet`. Optional: `data/elasticities_ols.csv` and `data/elasticities_iv.csv` to pre-load estimates.')

try:
    panel = load_panel()
except Exception as e:
    st.error(f'Could not load panel dataset: {e}')
    st.stop()

elasticities = load_elasticities()

# prepare category options
panel['category_filled'] = panel['category'].fillna('UNKNOWN')
categories = sorted(panel['category_filled'].unique().tolist())

category = st.sidebar.selectbox('Category', ['ALL'] + categories)
product = st.sidebar.selectbox('Product (optional, sample)', ['-- none --'] + panel['product_id'].unique().tolist()[:200])

sub = panel.copy()
if category and category != 'ALL':
    sub = sub[sub['category_filled'] == category]
if product and product != '-- none --':
    sub = sub[sub['product_id'] == product]

st.sidebar.markdown(f'Rows: {len(sub)}')

if len(sub) == 0:
    st.warning('No data for selection')
    st.stop()

# Elasticity selection
beta_source = st.sidebar.selectbox('Elasticity source', ['OLS (per-category)', 'IV (per-category)', 'Manual override'])
beta_val = None
ci_text = ''
if beta_source == 'OLS (per-category)' and elasticities.get('ols') is not None:
    df_ols = elasticities['ols']
    match = df_ols[df_ols['category'] == (category if category != 'ALL' else df_ols['category'].iloc[0])]
    if not match.empty:
        beta_val = float(match.iloc[0]['beta'])
        ci_text = f"OLS β={beta_val:.3f} (CI {match.iloc[0]['ci_lower']:.3f}, {match.iloc[0]['ci_upper']:.3f})"
elif beta_source == 'IV (per-category)' and elasticities.get('iv') is not None:
    df_iv = elasticities['iv']
    match = df_iv[df_iv['category'] == (category if category != 'ALL' else df_iv['category'].iloc[0])]
    if not match.empty:
        beta_val = float(match.iloc[0]['beta'])
        ci_text = f"IV β={beta_val:.3f} (CI {match.iloc[0]['ci_lower']:.3f}, {match.iloc[0]['ci_upper']:.3f})"

if beta_source == 'Manual override' or beta_val is None:
    beta_val = st.sidebar.number_input('Elasticity (β)', value=-1.5, step=0.1)
else:
    # still allow minor adjustments
    beta_val = st.sidebar.number_input('Elasticity (β)', value=float(beta_val), step=0.05)

if ci_text:
    st.sidebar.caption(ci_text)

# pick a sample row to display / simulate
sample_idx = st.selectbox('Select row to simulate (index)', sub.index[:200])
row = sub.loc[sample_idx]


def revenue_for_prices(p0, Q0, beta, prices):
    # handle nonpositive
    prices = np.array(prices)
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = Q0 * (prices / p0) ** beta
        R = prices * Q
    return Q, R


st.header('Revenue Curve — Sample')
st.write('Selected row:')
st.dataframe(row.to_frame().T)

p0 = float(row['avg_price'])
Q0 = float(row['units_sold'])
if 'revenue_alt' in row.index and not pd.isna(row['revenue_alt']):
    current_rev = float(row['revenue_alt'])
else:
    current_rev = p0 * Q0

prices = np.linspace(p0 * 0.5, p0 * 1.5, 300)
Q_grid, R_grid = revenue_for_prices(p0, Q0, beta_val, prices)
opt_idx = int(np.nanargmax(R_grid))
opt_price = prices[opt_idx]
opt_rev = R_grid[opt_idx]

fig = px.line(x=prices, y=R_grid, labels={'x': 'Price', 'y': 'Revenue'}, title='Revenue vs Price')
fig.add_scatter(x=[p0], y=[current_rev], mode='markers', name='Current')
fig.add_scatter(x=[opt_price], y=[opt_rev], mode='markers', name='Optimal')
st.plotly_chart(fig, use_container_width=True)

st.markdown(f"**Current price:** {p0:.2f} — **Current revenue:** {current_rev:.2f}")
st.markdown(f"**Estimated optimal price:** {opt_price:.2f} — **Projected revenue:** {opt_rev:.2f}")

# scenarios table
st.header('Scenarios')
scenarios = [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]
rows = []
for pct in scenarios:
    p = p0 * (1 + pct)
    q = Q0 * (p / p0) ** beta_val
    rows.append({'pct': pct, 'price': p, 'demand': q, 'revenue': p * q})
sc_df = pd.DataFrame(rows)
st.dataframe(sc_df)


st.header('Recommendations')
st.write('You can export recommended prices for all rows in the selected category using the estimated elasticity.')
if st.button('Compute recommendations for category'):
    cat_df = sub.copy()
    # compute optimal price per row on a coarse grid
    def compute_optimal(row):
        p0 = float(row['avg_price'])
        Q0 = float(row['units_sold'])
        grid = np.linspace(p0 * 0.5, p0 * 1.5, 201)
        _, R = revenue_for_prices(p0, Q0, beta_val, grid)
        arg = np.nanargmax(R)
        return pd.Series({'recommended_price': grid[arg], 'expected_revenue': R[arg]})

    recs = cat_df.apply(compute_optimal, axis=1)
    out = pd.concat([cat_df.reset_index(drop=True), recs.reset_index(drop=True)], axis=1)
    st.dataframe(out[['product_id', 'avg_price', 'recommended_price', 'expected_revenue']].head(200))
    csv = out[['product_id', 'avg_price', 'recommended_price', 'expected_revenue']].to_csv(index=False)
    st.download_button('Download recommendations CSV', csv, file_name='price_recommendations.csv')
