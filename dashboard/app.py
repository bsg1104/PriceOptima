import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from pathlib import Path

# Initialize the Dash app
app = dash.Dash(__name__, title='Price Optimization Dashboard')

# Load and prepare data
data_dir = Path('/Users/brightgadzo/Documents/PriceOptima/data')
panel_clean = pd.read_parquet(data_dir / 'panel_clean.parquet')

# Define elasticity results
elasticity_results = {
    'Books': -1.307,
    'Clothing': -1.545,
    'Electronics': -1.522,
    'Food': -1.608,
    'Home': -1.388
}

# Calculate average prices and revenues by category
category_metrics = panel_clean.groupby('category').agg({
    'base_price': 'mean',
    'price': 'mean',
    'quantity': 'mean',
    'revenue': 'mean'
}).round(2)

def calculate_revenue(price_change, base_price, elasticity):
    quantity_change = (1 + price_change) ** elasticity - 1
    new_revenue = base_price * (1 + price_change) * (1 + quantity_change)
    return new_revenue

# App layout
app.layout = html.Div([
    # Header
    html.H1('Price Optimization Dashboard', 
            style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 30}),
    
    # Top row with key metrics
    html.Div([
        html.Div([
            html.H4('Key Metrics'),
            html.Table([
                html.Tr([html.Th('Category'), html.Th('Current Price'), 
                         html.Th('Elasticity'), html.Th('Avg Revenue')])
            ] + [
                html.Tr([
                    html.Td(cat),
                    html.Td(f'${category_metrics.loc[cat, "price"]:,.2f}'),
                    html.Td(f'{elasticity_results[cat]:.3f}'),
                    html.Td(f'${category_metrics.loc[cat, "revenue"]:,.2f}')
                ]) for cat in elasticity_results.keys()
            ], style={'width': '100%', 'marginBottom': 20})
        ], style={'width': '100%', 'marginBottom': 30}),
    ]),
    
    # Interactive price simulation section
    html.Div([
        html.H4('Price Simulation'),
        html.Div([
            # Category selector
            html.Div([
                html.Label('Select Category:'),
                dcc.Dropdown(
                    id='category-selector',
                    options=[{'label': cat, 'value': cat} 
                            for cat in elasticity_results.keys()],
                    value='Books',
                    style={'width': '200px'}
                ),
            ], style={'marginBottom': 20}),
            
            # Price change slider
            html.Div([
                html.Label('Price Change (%):'),
                dcc.Slider(
                    id='price-change-slider',
                    min=-20,
                    max=20,
                    step=1,
                    value=0,
                    marks={i: f'{i}%' for i in range(-20, 21, 5)},
                )
            ], style={'marginBottom': 30}),
        ]),
        
        # Revenue impact graph
        dcc.Graph(id='revenue-impact-graph'),
    ]),
    
    # Price elasticity visualization
    html.Div([
        html.H4('Price Elasticity Analysis'),
        dcc.Graph(id='elasticity-graph')
    ]),
], style={'padding': '20px'})

# Callback for updating revenue impact graph
@app.callback(
    Output('revenue-impact-graph', 'figure'),
    [Input('category-selector', 'value')]
)
def update_revenue_graph(category):
    price_changes = np.linspace(-0.2, 0.2, 100)
    base_price = category_metrics.loc[category, 'base_price']
    elasticity = elasticity_results[category]
    
    revenues = [calculate_revenue(pc, base_price, elasticity) 
               for pc in price_changes]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=price_changes * 100,
        y=revenues,
        mode='lines',
        name='Revenue'
    ))
    
    fig.update_layout(
        title=f'Revenue Impact of Price Changes - {category}',
        xaxis_title='Price Change (%)',
        yaxis_title='Revenue ($)',
        hovermode='x'
    )
    
    return fig

# Callback for updating elasticity graph
@app.callback(
    Output('elasticity-graph', 'figure'),
    [Input('category-selector', 'value')]
)
def update_elasticity_graph(selected_category):
    fig = go.Figure()
    
    for category in elasticity_results.keys():
        price_changes = np.linspace(-0.2, 0.2, 100)
        base_price = category_metrics.loc[category, 'base_price']
        elasticity = elasticity_results[category]
        revenues = [calculate_revenue(pc, base_price, elasticity) 
                   for pc in price_changes]
        normalized_revenues = np.array(revenues) / revenues[50]
        
        fig.add_trace(go.Scatter(
            x=price_changes * 100,
            y=normalized_revenues,
            mode='lines',
            name=category,
            line={'dash': 'solid' if category == selected_category else 'dot'}
        ))
    
    fig.update_layout(
        title='Price Elasticity Comparison',
        xaxis_title='Price Change (%)',
        yaxis_title='Relative Revenue',
        hovermode='x'
    )
    
    return fig

if __name__ == '__main__':
    app.run_server(debug=True, port=8050)
