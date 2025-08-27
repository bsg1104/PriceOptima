"""
Generate synthetic e-commerce data matching Olist schema for testing.
Creates CSVs in data/olist/ with realistic price/demand patterns.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

np.random.seed(42)  # for reproducibility

def generate_sample_data(n_products=50, n_sellers=10, weeks=52):
    """Generate synthetic e-commerce data."""
    data_dir = Path('data/olist')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate sellers
    seller_ids = [f'seller_{i:03d}' for i in range(n_sellers)]
    sellers = pd.DataFrame({
        'seller_id': seller_ids
    })
    
    # Generate products with categories
    categories = ['electronics', 'home_appliances', 'furniture', 'books', 'fashion']
    product_ids = [f'prod_{i:04d}' for i in range(n_products)]
    products = pd.DataFrame({
        'product_id': product_ids,
        'product_category_name': np.random.choice(categories, size=n_products)
    })
    
    # Generate orders over time
    start_date = datetime(2024, 1, 1)
    dates = []
    order_ids = []
    current_order = 0
    
    for week in range(weeks):
        # More orders during holidays/December
        n_orders = np.random.poisson(
            50 * (1.5 if week in [48,49,50,51] else 1)  # holiday boost
        )
        week_start = start_date + timedelta(weeks=week)
        
        for _ in range(n_orders):
            dates.append(week_start + timedelta(
                days=np.random.randint(0, 7),
                hours=np.random.randint(0, 24)
            ))
            order_ids.append(f'order_{current_order:05d}')
            current_order += 1
    
    orders = pd.DataFrame({
        'order_id': order_ids,
        'order_purchase_timestamp': dates
    })
    
    # Generate order items with price patterns
    base_prices = {
        'electronics': 500,
        'home_appliances': 300,
        'furniture': 200,
        'books': 30,
        'fashion': 50
    }
    
    rows = []
    for order_id in orders['order_id']:
        # 1-3 items per order
        n_items = np.random.randint(1, 4)
        products_in_order = np.random.choice(products.index, size=n_items, replace=False)
        
        for i, prod_idx in enumerate(products_in_order):
            product_id = products.loc[prod_idx, 'product_id']
            category = products.loc[prod_idx, 'product_category_name']
            base_price = base_prices[category]
            
            # Add noise to prices
            price = base_price * np.random.lognormal(0, 0.2)
            # Shipping cost correlates with price but has noise
            freight = price * 0.1 * np.random.lognormal(0, 0.3)
            
            rows.append({
                'order_id': order_id,
                'order_item_id': i + 1,
                'product_id': product_id,
                'seller_id': np.random.choice(seller_ids),
                'price': price,
                'freight_value': freight
            })
    
    order_items = pd.DataFrame(rows)
    
    # Save all files
    order_items.to_csv(data_dir / 'order_items.csv', index=False)
    products.to_csv(data_dir / 'products.csv', index=False)
    orders.to_csv(data_dir / 'orders.csv', index=False)
    sellers.to_csv(data_dir / 'sellers.csv', index=False)
    
    print(f'Generated {len(order_items)} order items')
    print(f'         {len(orders)} orders')
    print(f'         {len(products)} products')
    print(f'         {len(sellers)} sellers')
    print('\nFiles saved in data/olist/:')
    print('- order_items.csv')
    print('- products.csv')
    print('- orders.csv')
    print('- sellers.csv')
    
    return order_items, products, orders, sellers

if __name__ == '__main__':
    generate_sample_data()
