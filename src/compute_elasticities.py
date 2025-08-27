"""
Compute category-level price elasticity (OLS and IV) from a preprocessed panel (product × week).
Saves results to data/elasticities_ols.csv and data/elasticities_iv.csv

Usage:
    python src/compute_elasticities.py --panel data/panel.parquet --out data/elasticities.csv

"""
import argparse
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS


def estimate_ols(df):
    formula = 'log_units ~ log_price + C(product_id) + C(week_of_year)'
    try:
        res = smf.ols(formula=formula, data=df).fit()
        coef = res.params.get('log_price', np.nan)
        se = res.bse.get('log_price', np.nan)
        ci_lower, ci_upper = res.conf_int().loc['log_price'] if 'log_price' in res.params.index else (np.nan, np.nan)
        return dict(beta=coef, se=se, ci_lower=ci_lower, ci_upper=ci_upper, nobs=int(res.nobs))
    except Exception as e:
        return dict(beta=np.nan, se=np.nan, ci_lower=np.nan, ci_upper=np.nan, nobs=0, error=str(e))


def estimate_iv(df):
    # Requires shipping_cost -> log_freight instrument
    if 'shipping_cost' not in df.columns or df['shipping_cost'].dropna().shape[0] < 50:
        return dict(beta=np.nan, se=np.nan, ci_lower=np.nan, ci_upper=np.nan, nobs=0, error='no_instrument')
    df = df.copy()
    df['log_freight'] = np.log(df['shipping_cost'].replace(0, np.nan))
    if df['log_freight'].dropna().empty:
        return dict(beta=np.nan, se=np.nan, ci_lower=np.nan, ci_upper=np.nan, nobs=0, error='instrument_all_na')
    formula = 'log_units ~ 1 + C(product_id) + C(week_of_year) + [log_price ~ log_freight]'
    try:
        iv_res = IV2SLS.from_formula(formula, data=df).fit()
        # linearmodels stores params differently
        coef = iv_res.params.get('log_price', np.nan)
        se = iv_res.std_errors.get('log_price', np.nan)
        ci_lower = coef - 1.96 * se if (not pd.isna(coef) and not pd.isna(se)) else np.nan
        ci_upper = coef + 1.96 * se if (not pd.isna(coef) and not pd.isna(se)) else np.nan
        return dict(beta=coef, se=se, ci_lower=ci_lower, ci_upper=ci_upper, nobs=int(iv_res.nobs))
    except Exception as e:
        return dict(beta=np.nan, se=np.nan, ci_lower=np.nan, ci_upper=np.nan, nobs=0, error=str(e))


def prepare(df):
    df = df.dropna(subset=['units_sold','avg_price']).copy()
    df['units_sold'] = df['units_sold'].astype(float)
    df['avg_price'] = df['avg_price'].astype(float)
    df = df[df['avg_price']>0]
    df['log_units'] = np.log(df['units_sold'].replace(0, np.nan))
    df['log_price'] = np.log(df['avg_price'])
    return df


def run(panel_path, out_prefix='data/elasticities'):
    panel = pd.read_parquet(panel_path)
    panel = prepare(panel)
    panel['category_filled'] = panel['category'].fillna('UNKNOWN')

    rows_ols = []
    rows_iv = []
    categories = panel['category_filled'].unique()
    for cat in categories:
        sub = panel[panel['category_filled']==cat]
        if len(sub) < 50:
            # skip small samples
            continue
        ols = estimate_ols(sub)
        iv = estimate_iv(sub)
        rows_ols.append({'category': cat, 'n_rows': len(sub), **ols})
        rows_iv.append({'category': cat, 'n_rows': len(sub), **iv})

    df_ols = pd.DataFrame(rows_ols).sort_values('n_rows', ascending=False)
    df_iv = pd.DataFrame(rows_iv).sort_values('n_rows', ascending=False)

    df_ols.to_csv(f'{out_prefix}_ols.csv', index=False)
    df_iv.to_csv(f'{out_prefix}_iv.csv', index=False)
    print('Saved:', f'{out_prefix}_ols.csv', f'{out_prefix}_iv.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', default='data/panel.parquet', help='Path to panel parquet')
    parser.add_argument('--out', default='data/elasticities', help='Output prefix (without extension)')
    args = parser.parse_args()
    run(args.panel, args.out)
