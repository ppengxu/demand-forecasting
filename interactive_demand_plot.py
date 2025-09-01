import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output
import numpy as np

# Read the data
df = pd.read_csv('data/kaggle_forecasts_for_product_demand.csv')

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Clean and convert Order_Demand to numeric
def clean_order_demand(value):
    if isinstance(value, str):
        # Remove parentheses and any other non-numeric characters except minus sign
        cleaned = ''.join(c for c in value if c.isdigit() or c == '-')
        return float(cleaned) if cleaned else 0
    return float(value)

# Clean the Order_Demand column
print("\nCleaning Order_Demand data...")
df['Order_Demand'] = df['Order_Demand'].apply(clean_order_demand)
print("Data cleaning completed.")

# Print initial data analysis
print("\nInitial Data Analysis:")
print(f"Total number of records: {len(df):,}")
print(f"Date range: from {df['Date'].min()} to {df['Date'].max()}")
print("\nProduct Code statistics:")
product_stats = df.groupby('Product_Code')['Order_Demand'].agg(['count', 'mean', 'sum']).round(2)
print(f"Number of unique products: {len(product_stats)}")
print("\nWarehouse statistics:")
warehouse_stats = df.groupby('Warehouse')['Order_Demand'].agg(['count', 'mean', 'sum']).round(2)
print(f"Number of unique warehouses: {len(warehouse_stats)}")

# Create the Dash app
app = Dash(__name__)

# Get unique values for dropdowns
product_codes = ['all'] + sorted(df['Product_Code'].unique().tolist())
warehouses = ['all'] + sorted(df['Warehouse'].unique().tolist())

# Layout
app.layout = html.Div([
    html.H1('Product Demand Time Series Explorer', 
            style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 30}),
    
    html.Div([
        # Product Code Dropdown
        html.Div([
            html.Label('Select Product Code:', 
                      style={'fontSize': 16, 'marginBottom': 10}),
            dcc.Dropdown(
                id='product-dropdown',
                options=[{'label': str(code), 'value': str(code)} for code in product_codes],
                value='all',
                style={'width': '100%'}
            )
        ], style={'width': '45%', 'display': 'inline-block', 'marginRight': '5%'}),
        
        # Warehouse Dropdown
        html.Div([
            html.Label('Select Warehouse:', 
                      style={'fontSize': 16, 'marginBottom': 10}),
            dcc.Dropdown(
                id='warehouse-dropdown',
                options=[{'label': str(w), 'value': str(w)} for w in warehouses],
                value='all',
                style={'width': '100%'}
            )
        ], style={'width': '45%', 'display': 'inline-block'})
    ], style={'marginBottom': 30}),
    
    # Time Series Graph
    html.Div([
        html.H3('Time Series of Order Demand', 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 20}),
        dcc.Graph(id='demand-time-series')
    ], style={'marginBottom': 40}),
    
    # Histogram
    html.Div([
        html.H3('Demand Distribution', 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 20}),
        dcc.Graph(id='demand-histogram')
    ], style={'marginBottom': 40})
])

@app.callback(
    Output('demand-time-series', 'figure'),
    [Input('product-dropdown', 'value'),
     Input('warehouse-dropdown', 'value')]
)
def update_graph(selected_product, selected_warehouse):
    # Filter data based on selections
    filtered_df = df.copy()
    
    # Print some diagnostic information
    print(f"\nUpdating graph for Product: {selected_product}, Warehouse: {selected_warehouse}")
    print(f"Initial data shape: {filtered_df.shape}")
    
    if selected_product != 'all':
        filtered_df = filtered_df[filtered_df['Product_Code'] == selected_product]
        print(f"After product filter shape: {filtered_df.shape}")
    if selected_warehouse != 'all':
        filtered_df = filtered_df[filtered_df['Warehouse'] == selected_warehouse]
        print(f"After warehouse filter shape: {filtered_df.shape}")
    
    # Aggregate data by date
    daily_demand = filtered_df.groupby('Date')['Order_Demand'].sum().reset_index()
    print(f"Daily demand range: Min={daily_demand['Order_Demand'].min():.2f}, Max={daily_demand['Order_Demand'].max():.2f}")
    print(f"Total demand sum: {daily_demand['Order_Demand'].sum():.2f}")
    
    # Create the figure
    title = f'Daily Order Demand (Total)'
    subtitle = []
    if selected_product != 'all':
        subtitle.append(f'Product: {selected_product}')
    else:
        subtitle.append('All Products (Summed)')
    if selected_warehouse != 'all':
        subtitle.append(f'Warehouse: {selected_warehouse}')
    else:
        subtitle.append('All Warehouses (Summed)')
    
    title = f'{title}<br><sub>{" | ".join(subtitle)}</sub>'
    
    fig = px.line(daily_demand, 
                  x='Date', 
                  y='Order_Demand',
                  title=title)
    
    # Update layout
    fig.update_layout(
        xaxis_title='Date',
        yaxis_title='Order Demand',
        template='plotly_white',
        hovermode='x unified',
        title_x=0.5,
        title_font_size=20
    )
    
    return fig

@app.callback(
    Output('demand-histogram', 'figure'),
    [Input('product-dropdown', 'value'),
     Input('warehouse-dropdown', 'value')]
)
def update_demand_histogram(selected_product, selected_warehouse):
    filtered_df = df.copy()
    
    # Build title based on selections
    title_parts = []
    if selected_product != 'all':
        filtered_df = filtered_df[filtered_df['Product_Code'] == selected_product]
        title_parts.append(f'Product: {selected_product}')
    else:
        title_parts.append('All Products')
        
    if selected_warehouse != 'all':
        filtered_df = filtered_df[filtered_df['Warehouse'] == selected_warehouse]
        title_parts.append(f'Warehouse: {selected_warehouse}')
    else:
        title_parts.append('All Warehouses')
    
    title = f'Demand Distribution ({" | ".join(title_parts)})'
    
    # Create histogram
    fig = px.histogram(filtered_df, 
                      x='Order_Demand',
                      nbins=50,
                      title=title)
    
    # Add mean line
    mean_demand = filtered_df['Order_Demand'].mean()
    fig.add_vline(x=mean_demand, 
                  line_dash="dash", 
                  line_color="red",
                  annotation_text=f"Mean: {mean_demand:.2f}",
                  annotation_position="top")
    
    fig.update_layout(
        xaxis_title='Order Demand',
        yaxis_title='Count',
        template='plotly_white',
        title_x=0.5,
        title_font_size=16,
        bargap=0.1,
        showlegend=False
    )
    
    return fig

if __name__ == '__main__':
    try:
        print("Reading data file...")
        if not df.empty:
            print(f"Successfully loaded data with {len(df)} rows")
        print("\nStarting the dashboard...")
        print("Once running, open your web browser and go to: http://127.0.0.1:8050/")
        print("\nPress Ctrl+C to stop the server")
        app.run(debug=True, host='0.0.0.0')
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        import traceback
        print("\nFull error details:")
        print(traceback.format_exc())
