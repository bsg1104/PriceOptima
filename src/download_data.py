"""
Download the Olist dataset from Kaggle and extract required CSVs.
Requires kaggle API credentials in ~/.kaggle/kaggle.json

Usage:
    python src/download_data.py
"""
import os
import subprocess
from pathlib import Path
import shutil

def setup_kaggle():
    """Check/create ~/.kaggle and download dataset."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    if not (kaggle_dir / 'kaggle.json').exists():
        print('Please create a Kaggle API token:')
        print('1. Go to https://www.kaggle.com/account')
        print('2. Click "Create New API Token"')
        print('3. Move the downloaded kaggle.json to ~/.kaggle/kaggle.json')
        print('4. Run this script again')
        return False
    
    # Ensure correct permissions
    os.chmod(kaggle_dir / 'kaggle.json', 0o600)
    return True

def download_olist():
    """Download and extract Olist dataset."""
    data_dir = Path('data/olist')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if files already exist
    required = ['olist_order_items_dataset.csv', 'olist_products_dataset.csv',
                'olist_orders_dataset.csv', 'olist_sellers_dataset.csv']
    
    if all((data_dir / f.replace('olist_', '').replace('_dataset', '')).exists() 
           for f in required):
        print('All required files already present in data/olist/')
        return True
    
    print('Downloading Olist dataset from Kaggle...')
    try:
        # Download dataset
        subprocess.run(['kaggle', 'datasets', 'download', 
                       'olistbr/brazilian-ecommerce',
                       '--path', str(data_dir)], check=True)
        
        # Unzip
        subprocess.run(['unzip', '-o', str(data_dir / 'brazilian-ecommerce.zip'),
                       '-d', str(data_dir)], check=True)
        
        # Rename files to simpler names
        for f in required:
            src = data_dir / f
            if src.exists():
                dst = data_dir / f.replace('olist_', '').replace('_dataset', '')
                shutil.move(str(src), str(dst))
        
        # Clean up zip
        (data_dir / 'brazilian-ecommerce.zip').unlink(missing_ok=True)
        return True
        
    except Exception as e:
        print(f'Error downloading dataset: {e}')
        return False

if __name__ == '__main__':
    if setup_kaggle() and download_olist():
        print('\nSuccess! Files downloaded to data/olist/:')
        print('- order_items.csv (prices, quantities)')
        print('- products.csv (categories)')
        print('- orders.csv (timestamps)')
        print('- sellers.csv (seller info)')
        print('\nNext: Run the notebook to build the panel dataset.')
