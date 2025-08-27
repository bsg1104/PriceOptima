import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.graph_objects as go
from pathlib import Path
import io

st.set_page_config(page_title='Price Optimization', layout='wide')

# --- Load data ---
DATA_DIR = Path('/Users/brightgadzo/Documents/PriceOptima/data')
PANEL_PATH = DATA_DIR / 'panel_clean.parquet'

@st.cache_data
def load_data(path):
    return pd.read_parquet(path)

try:
    panel = load_data(PANEL_PATH)
except Exception as e:
    st.error(f'Could not load data from {PANEL_PATH}: {e}')
    st.stop()

# Check for optional seller column
has_seller = 'seller' in panel.columns

# Sidebar inputs
st.sidebar.header('Filters')
category_list = sorted(panel['category'].dropna().unique())
category = st.sidebar.selectbox('Product category', category_list)

if has_seller:
    sellers = sorted(panel.loc[panel['category'] == category, 'seller'].dropna().unique())
    seller = st.sidebar.selectbox('Seller', ['All'] + sellers)
else:
    seller = None

st.sidebar.markdown('---')
st.sidebar.write('Estimation and scenario settings')
min_obs = st.sidebar.number_input('Minimum observations required for elasticity estimation', value=10, min_value=3)
scenarios = st.sidebar.multiselect('Scenario price changes (%) to show', [-10, -5, 0, 5, 10, 20], default=[-10, -5, 0, 5, 10, 20])

# Filter data
df = panel[panel['category'] == category].copy()
if has_seller and seller and seller != 'All':
    df = df[df['seller'] == seller]

st.title('Price Optimization — Streamlit')
st.subheader(f'Category: {category}' + (f' | Seller: {seller}' if seller and seller != 'All' else ''))

st.write('Data points:', len(df))

# Elasticity estimation
def estimate_elasticity(df):
    # Need positive price and quantity
    df = df[(df['price'] > 0) & (df['quantity'] > 0)].copy()
    if len(df) < min_obs:
        return None

    df['log_q'] = np.log(df['quantity'])
    df['log_p'] = np.log(df['price'])

    X = sm.add_constant(df['log_p'])
    model = sm.OLS(df['log_q'], X).fit(cov_type='HC3')
    coef = model.params['log_p']
    se = model.bse['log_p']
    ci_low, ci_high = model.conf_int(alpha=0.05).loc['log_p']
    return {
        'elasticity': float(coef),
        'se': float(se),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'n': len(df)
    }

with st.expander('Elasticity estimate'):
    est = estimate_elasticity(df)
    if est is None:
        st.warning(f'Not enough data to estimate elasticity (need >= {min_obs} observations with price>0 and quantity>0).')
    else:
        st.metric('Elasticity (log-log)', f"{est['elasticity']:.3f}")
        st.write(f"95% CI: [{est['ci_low']:.3f}, {est['ci_high']:.3f}] (n={est['n']})")
        st.write('Notes: elasticity is the coefficient from OLS regression of log(quantity) on log(price).')

# Revenue curve and optimal price
with st.expander('Revenue curve and optimal price', expanded=True):
    st.write('We predict quantity using q = q0 * (p / p0) ** elasticity where q0 and p0 are the sample means.')

    if est is None:
        st.info('Elasticity not estimated, cannot show revenue curve.')
    else:
        base_price = df['price'].mean()
        q0 = df['quantity'].mean()
        e = est['elasticity']

        price_grid = np.linspace(base_price * 0.5, base_price * 1.5, 201)
        q_pred = q0 * (price_grid / base_price) ** e
        revenue = price_grid * q_pred

        # Find optimal
        opt_idx = int(np.nanargmax(revenue))
        opt_price = price_grid[opt_idx]
        opt_revenue = revenue[opt_idx]

        current_price = base_price
        current_revenue = current_price * q0

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=price_grid, y=revenue, mode='lines', name='Predicted revenue'))
        fig.add_trace(go.Scatter(x=[current_price], y=[current_revenue], mode='markers', name='Current price', marker=dict(color='orange', size=10)))
        fig.add_trace(go.Scatter(x=[opt_price], y=[opt_revenue], mode='markers', name='Optimal price', marker=dict(color='green', size=10)))

        fig.update_layout(title='Predicted Revenue vs Price', xaxis_title='Price ($)', yaxis_title='Revenue ($)')
        st.plotly_chart(fig, use_container_width=True)

        st.write(f'Current avg price: ${current_price:.2f} — Current revenue (approx): ${current_revenue:,.0f}')
        st.success(f'Estimated optimal price: ${opt_price:.2f} (expected revenue ${opt_revenue:,.0f})')

        # Scenarios table
        scenario_rows = []
        for sc in scenarios:
            p = current_price * (1 + sc / 100.0)
            q = q0 * (p / base_price) ** e
            rev = p * q
            scenario_rows.append({'scenario': f'{sc:+}%', 'price': p, 'revenue': rev, 'rev_change_pct': (rev / current_revenue - 1) * 100})

        scen_df = pd.DataFrame(scenario_rows)
        scen_df['price'] = scen_df['price'].map(lambda x: f'${x:,.2f}')
        scen_df['revenue'] = scen_df['revenue'].map(lambda x: f'${x:,.0f}')
        scen_df['rev_change_pct'] = scen_df['rev_change_pct'].map(lambda x: f'{x:+.2f}%')

        st.table(scen_df.set_index('scenario'))

# Bonus: export CSV of recommended prices (all categories / sellers)
st.markdown('---')
with st.expander('Export recommended prices for all categories'):
    st.write('This creates a CSV with one row per category (and seller if available) with estimated elasticity and optimal price based on current sample means.')

    rows = []
    group_cols = ['category']
    if has_seller:
        group_cols.append('seller')

    groups = panel.groupby(group_cols)
    for name, g in groups:
        # name may be tuple or single
        if isinstance(name, tuple):
            # handle cases where the group key is a tuple of length 1 (or unexpected length)
            cat = name[0] if len(name) > 0 else None
            sell = name[1] if len(name) > 1 else None
        else:
            cat = name
            sell = None

        # skip malformed group keys
        if cat is None:
            continue

        # skip groups without enough data
        g2 = g[(g['price'] > 0) & (g['quantity'] > 0)]
        if len(g2) < 5:
            continue

        # estimate elasticity
        g2['log_q'] = np.log(g2['quantity'])
        g2['log_p'] = np.log(g2['price'])
        X = sm.add_constant(g2['log_p'])
        model = sm.OLS(g2['log_q'], X).fit(cov_type='HC3')
        coef = float(model.params['log_p'])
        ci_low, ci_high = model.conf_int(alpha=0.05).loc['log_p']

        base_p = g2['price'].mean()
        q0 = g2['quantity'].mean()
        prices = np.linspace(base_p * 0.5, base_p * 1.5, 201)
        revenues = prices * (q0 * (prices / base_p) ** coef)
        opt_i = int(np.nanargmax(revenues))
        opt_p = prices[opt_i]
        opt_rev = revenues[opt_i]

        rows.append({
            'category': cat,
            'seller': sell if sell is not None else '',
            'observations': len(g2),
            'elasticity': coef,
            'elasticity_ci_low': float(ci_low),
            'elasticity_ci_high': float(ci_high),
            'base_price': float(base_p),
            'optimal_price': float(opt_p),
            'optimal_rev': float(opt_rev)
        })

    export_df = pd.DataFrame(rows)
    if export_df.empty:
        st.info('No groups with sufficient data to export.')
    else:
        st.dataframe(export_df)
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button('Download CSV', csv, file_name='recommended_prices.csv', mime='text/csv')

st.sidebar.markdown('---')
st.sidebar.write('Built with Streamlit — PriceOptima')
