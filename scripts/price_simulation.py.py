#!/usr/bin/env python
# coding: utf-8

# # Price Simulation Analysis
# 
# In this notebook, we'll:
# 1. Compute demand curves using elasticity estimates
# 2. Simulate revenue under different price scenarios
# 3. Find revenue-maximizing prices
# 
# ## Model
# - Demand curve: Q(p) = Q₀ × (p/p₀)^β
# - Revenue function: R(p) = p × Q(p)
# 
# Where:
# - Q₀: baseline quantity
# - p₀: baseline price
# - β: price elasticity
# - p: new price

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import seaborn as sns
from pathlib import Path

# Load the cleaned panel data and elasticity estimates
data_dir = Path('/Users/brightgadzo/Documents/PriceOptima/data')
panel_clean = pd.read_parquet(data_dir / 'panel_clean.parquet')

# Load elasticity results from previous analysis
elasticity_results = {
    'Books': -1.307,
    'Clothing': -1.545,
    'Electronics': -1.522,
    'Food': -1.608,
    'Home': -1.388
}

# Convert to DataFrame for easier access
results_df = pd.DataFrame([
    {'category': k, 'elasticity': v} 
    for k, v in elasticity_results.items()
]).set_index('category')


# In[4]:


print("Panel Data Sample:")
print("----------------")
print(panel_clean.head())

print("\nElasticity Results:")
print("-----------------")
print(results_df)


# ## 1. Define Demand Curve Function
# 
# We'll implement the constant elasticity demand function:
# Q(p) = Q₀ × (p/p₀)^β

# In[ ]:


def demand_curve(p, p0, q0, elasticity):
    """Calculate demand at price p.

    Args:
        p: New price
        p0: Baseline price
        q0: Baseline quantity
        elasticity: Price elasticity

    Returns:
        Predicted quantity demanded
    """
    return q0 * (p/p0)**elasticity

def revenue_curve(p, p0, q0, elasticity):
    """Calculate revenue at price p."""
    q = demand_curve(p, p0, q0, elasticity)
    return p * q


# ## 2. Create Price Range Simulations
# 
# We'll simulate price changes of ±5%, ±10%, and ±20% from baseline.

# In[ ]:


# Get baseline metrics by category
baseline_metrics = panel_clean.groupby('category').agg({
    'price': 'mean',
    'quantity': 'mean',
    'revenue': 'mean'
}).reset_index()

# Create price variations
price_changes = np.array([0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2])  # -20% to +20%

# Store simulation results
simulations = []

# Run simulations for each category
for _, row in baseline_metrics.iterrows():
    category = row['category']
    p0 = row['price']
    q0 = row['quantity']
    elasticity = results_df.loc[category, 'elasticity']  # from previous analysis

    # Simulate each price point
    prices = p0 * price_changes
    quantities = [demand_curve(p, p0, q0, elasticity) for p in prices]
    revenues = [p * q for p, q in zip(prices, quantities)]

    for p, q, r, pc in zip(prices, quantities, revenues, price_changes):
        simulations.append({
            'category': category,
            'price_change': f'{(pc-1)*100:+.0f}%',
            'price': p,
            'quantity': q,
            'revenue': r,
            'revenue_change': r/row['revenue'] - 1
        })

simulations_df = pd.DataFrame(simulations)

# Display results
print("Price Simulation Results by Category")
print("==================================")
for category in baseline_metrics['category']:
    print(f"\n{category}:")
    cat_sims = simulations_df[simulations_df['category'] == category]
    print(cat_sims[['price_change', 'price', 'revenue', 'revenue_change']].to_string(index=False))


# ## 3. Calculate Revenue Function
# 
# Now we'll create a more detailed revenue analysis with finer price points.

# In[ ]:


# Create finer price points for smooth curves
fine_changes = np.linspace(0.7, 1.3, 100)  # 70% to 130% of baseline

revenue_curves = {}
for _, row in baseline_metrics.iterrows():
    category = row['category']
    p0 = row['price']
    q0 = row['quantity']
    elasticity = results_df.loc[category, 'elasticity']

    prices = p0 * fine_changes
    revenues = [revenue_curve(p, p0, q0, elasticity) for p in prices]
    revenue_curves[category] = {'prices': prices, 'revenues': revenues}

# Theoretical optimal price (when elasticity < -1)
def theoretical_optimal_markup(elasticity):
    return abs(1/elasticity) if elasticity < -1 else np.nan


# ## 4. Visualize Revenue vs Price
# 
# We'll create plots showing revenue curves and optimal points.

# In[ ]:


# Plot revenue curves
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for i, category in enumerate(revenue_curves.keys()):
    data = revenue_curves[category]
    baseline = baseline_metrics[baseline_metrics['category'] == category].iloc[0]

    ax = axes[i]

    # Plot revenue curve
    ax.plot(data['prices']/baseline['price'] - 1, 
            data['revenues']/baseline['revenue'],
            'b-', label='Revenue')

    # Add price change markers
    cat_sims = simulations_df[simulations_df['category'] == category]
    ax.scatter(cat_sims['price']/baseline['price'] - 1,
              cat_sims['revenue']/baseline['revenue'],
              c='red', marker='o')

    # Formatting
    ax.set_title(category)
    ax.set_xlabel('Price Change (%)')
    ax.set_ylabel('Relative Revenue')
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='--', alpha=0.3)
    ax.axhline(y=1, color='k', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.show()


# ## 5. Find Revenue-Maximizing Price
# 
# We'll use numerical optimization to find the exact revenue-maximizing price for each category.

# In[ ]:


def negative_revenue(price_mult, p0, q0, elasticity):
    """Negative revenue function for minimization."""
    return -revenue_curve(p0 * price_mult, p0, q0, elasticity)

# Find optimal prices
optimal_prices = []
for _, row in baseline_metrics.iterrows():
    category = row['category']
    p0 = row['price']
    q0 = row['quantity']
    elasticity = results_df.loc[category, 'elasticity']

    # Numerical optimization
    result = minimize_scalar(
        negative_revenue,
        bounds=(0.5, 2.0),
        args=(p0, q0, elasticity),
        method='bounded'
    )

    optimal_mult = result.x
    optimal_price = p0 * optimal_mult
    optimal_revenue = -result.fun
    theoretical_markup = theoretical_optimal_markup(elasticity)

    optimal_prices.append({
        'category': category,
        'current_price': p0,
        'optimal_price': optimal_price,
        'price_change': f'{(optimal_mult-1)*100:+.1f}%',
        'revenue_increase': f'{(optimal_revenue/row["revenue"]-1)*100:+.1f}%',
        'elasticity': elasticity,
        'theoretical_markup': theoretical_markup
    })

optimal_df = pd.DataFrame(optimal_prices)

print("Optimal Pricing Strategy")
print("======================")
for _, row in optimal_df.iterrows():
    print(f"\n{row['category']}:")
    print(f"Current price: ${row['current_price']:.2f}")
    print(f"Optimal price: ${row['optimal_price']:.2f} ({row['price_change']} change)")
    print(f"Expected revenue increase: {row['revenue_increase']}")
    if not np.isnan(row['theoretical_markup']):
        print(f"Theoretical markup factor: {row['theoretical_markup']:.2f}x")


# ## Summary of Findings
# 
# 1. **Price Sensitivity**
#    - Categories show different levels of price sensitivity
#    - Elasticity values indicate how much demand changes with price
# 
# 2. **Revenue Optimization**
#    - Optimal price points vary by category
#    - Some categories can benefit from price increases
#    - Others show potential for revenue growth through price reductions
# 
# 3. **Implementation Considerations**
#    - Consider gradual price changes
#    - Monitor actual results against predictions
#    - Account for competition and market conditions
#    - Regular re-evaluation may be necessary
