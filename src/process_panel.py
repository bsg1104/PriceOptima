"""
Process the sample data into a panel dataset (product × week).
Saves panel.parquet in the data directory.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path

def load_and_process():
    data_dir = Path('data/olist')
    
    # Load all tables
    order_items = pd.read_csv(data_dir / 'order_items.csv')
    products = pd.read_csv(data_dir / 'products.csv')
    orders = pd.read_csv(data_dir / 'orders.csv')
    sellers = pd.read_csv(data_dir / 'sellers.csv')
    
    print('Loaded:', order_items.shape, products.shape, orders.shape, sellers.shape)
    
    # Convert timestamps
    orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'])
    orders['week_of_year'] = orders['order_purchase_timestamp'].dt.isocalendar().week
    
    # Join tables
    df = order_items.merge(
        orders[['order_id','order_purchase_timestamp','week_of_year']], 
        on='order_id', 
        how='left'
    )
    df = df.merge(
        products[['product_id','product_category_name']], 
        on='product_id', 
        how='left'
    )
    df = df.merge(sellers[['seller_id']], on='seller_id', how='left')
    
    print('Joined data shape:', df.shape)
    
    # Aggregate to product-week-seller level
    panel = df.groupby(
        ['product_id','week_of_year','seller_id','product_category_name'], 
        dropna=False
    ).agg(
        units_sold = ('order_id','count'),
        avg_price = ('price','mean'),
        revenue = ('price','sum'),
        shipping_cost = ('freight_value','mean')
    ).reset_index()
    
    # Clean up
    panel = panel[panel['avg_price'] > 0].copy()  # remove zero prices
    upper = panel['avg_price'].quantile(0.995)    # remove extreme outliers
    panel = panel[panel['avg_price'] <= upper]
    
    # Add log transforms for elasticity estimation
    panel['log_units'] = np.log(panel['units_sold'])
    panel['log_price'] = np.log(panel['avg_price'])
    
    print('Final panel shape:', panel.shape)
    
    # Save
    out_dir = Path('data')
    out_dir.mkdir(exist_ok=True)
    panel.to_parquet(out_dir / 'panel.parquet')
    print('Saved panel to data/panel.parquet')
    
    return panel

if __name__ == '__main__':
    panel = load_and_process()
