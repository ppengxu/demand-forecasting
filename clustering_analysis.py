import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from sklearn.cluster import AgglomerativeClustering
from dash import Dash, html, dcc, Input, Output

# Read and prepare the data
df = pd.read_csv('data/kaggle_forecasts_for_product_demand.csv')
df['Date'] = pd.to_datetime(df['Date'])

def clean_order_demand(value):
    if isinstance(value, str):
        cleaned = ''.join(c for c in value if c.isdigit() or c == '-')
        return float(cleaned) if cleaned else 0
    return float(value)

# Clean the Order_Demand column
df['Order_Demand'] = df['Order_Demand'].apply(clean_order_demand)

# Create interactive dashboard
app = Dash(__name__)

# Get unique products and warehouses
products = ['all'] + sorted(df['Product_Code'].unique())
warehouses = ['all'] + sorted(df['Warehouse'].unique())

app.layout = html.Div([
    html.H1('Time Series Clustering Analysis', 
            style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 30}),
    
    html.Div([
        # Product Code filter
        html.Div([
            html.Label('Select Products:', 
                      style={'fontSize': 16, 'marginBottom': 10}),
            dcc.Dropdown(
                id='product-dropdown',
                options=[{'label': str(p), 'value': str(p)} for p in products],
                value=['Product_0001'],  # Start with first product selected
                multi=True,
                style={'width': '100%'},
                placeholder="Select products (max 20)"
            )
        ], style={'width': '45%', 'display': 'inline-block', 'marginRight': '5%'}),
        
        # Warehouse filter
        html.Div([
            html.Label('Select Warehouse:', 
                      style={'fontSize': 16, 'marginBottom': 10}),
            dcc.Dropdown(
                id='warehouse-dropdown',
                options=[{'label': str(w), 'value': str(w)} for w in warehouses],
                value='all',
                style={'width': '100%'}
            )
        ], style={'width': '45%', 'display': 'inline-block'}),
        
        # Number of clusters slider
        html.Div([
            html.Label('Number of Clusters:', 
                      style={'fontSize': 16, 'marginBottom': 10}),
            dcc.Slider(
                id='cluster-slider',
                min=2,
                max=10,
                step=1,
                value=5,
                marks={i: str(i) for i in range(2, 11)},
            )
        ], style={'width': '100%', 'marginTop': '20px'})
    ], style={'marginBottom': 30}),
    
    # Info Display
    html.Div(id='info-display', 
             style={'textAlign': 'center', 'margin': '20px', 'color': '#2c3e50'}),
             
    # Cluster Time Series Plot
    html.Div([
        html.H3('Clustered Time Series Patterns', 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 20}),
        dcc.Graph(id='cluster-series')
    ])
])

@app.callback(
    [Output('cluster-series', 'figure'),
     Output('info-display', 'children')],
    [Input('product-dropdown', 'value'),
     Input('warehouse-dropdown', 'value'),
     Input('cluster-slider', 'value')]
)
def update_plots(selected_products, selected_warehouse, n_clusters):
    try:
        # Handle empty or None selections
        if not selected_products:
            selected_products = ['all']
            
        # Ensure selected_products is a list
        if not isinstance(selected_products, list):
            selected_products = [selected_products]
            
        print(f"\nSelected products: {selected_products}")
        print(f"Selected warehouse: {selected_warehouse}")
        
        # Start with base dataset
        filtered_df = df.copy()
        
        # Filter by warehouse if selected
        if selected_warehouse != 'all':
            filtered_df = filtered_df[filtered_df['Warehouse'] == selected_warehouse]
            print(f"After warehouse filter: {len(filtered_df)} rows")
        
        # Determine which products to analyze
        products_to_analyze = []
        if 'all' in selected_products:
            # Get top 20 products by total demand
            top_products = (filtered_df.groupby('Product_Code')['Order_Demand']
                          .sum()
                          .sort_values(ascending=False)
                          .head(20)
                          .index.tolist())
            products_to_analyze = top_products
            print(f"Using top 20 products by demand: {products_to_analyze}")
        else:
            # Use specifically selected products
            products_to_analyze = selected_products[:20]  # Limit to 20 products
            print(f"Using selected products: {products_to_analyze}")
        
        # Filter to only the selected products
        filtered_df = filtered_df[filtered_df['Product_Code'].isin(products_to_analyze)]
        print(f"Final filtered shape: {filtered_df.shape}")
        
        if filtered_df.empty:
            raise ValueError(f"No data found for selected products: {products_to_analyze}")
            
        print(f"Unique products in filtered data: {filtered_df['Product_Code'].unique()}")
        
        # Ensure we have enough data for clustering
        if len(filtered_df['Product_Code'].unique()) < 2:
            raise ValueError("Need at least 2 products for clustering analysis")
        
        # Create time series matrix
        pivot_df = filtered_df.pivot_table(
            index='Product_Code',
            columns='Date',
            values='Order_Demand',
            aggfunc='sum'
        ).fillna(0)
        
        # Normalize the time series
        scaler = StandardScaler()
        normalized_data = scaler.fit_transform(pivot_df)
        
        # Perform clustering
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        clusters = clustering.fit_predict(normalized_data)
        
        # Create time series plot by cluster
        fig_series = go.Figure()
        
        for cluster in range(n_clusters):
            cluster_indices = clusters == cluster
            cluster_data = normalized_data[cluster_indices]
            mean_pattern = cluster_data.mean(axis=0)
            
            # Get products in this cluster
            cluster_products = np.array(products_to_analyze)[cluster_indices]
            
            fig_series.add_trace(go.Scatter(
                x=pivot_df.columns,
                y=mean_pattern,
                name=f'Cluster {cluster + 1}',
                mode='lines',
                line=dict(width=2),
                hovertemplate=(
                    'Date: %{x}<br>'
                    'Value: %{y:.2f}<br>'
                    f'Products: {", ".join(cluster_products)}'
                    '<extra>Cluster %{customdata}</extra>'
                ),
                customdata=[cluster + 1] * len(mean_pattern)
            ))
        
        fig_series.update_layout(
            title=f'Average Time Series Pattern by Cluster (n_clusters={n_clusters})',
            xaxis_title='Date',
            yaxis_title='Normalized Demand',
            title_x=0.5,
            showlegend=True,
            hovermode='x unified',
            height=600
        )
        
        # Create info text
        products_analyzed = sorted(pivot_df.index.tolist())
        cluster_info = []
        for cluster in range(n_clusters):
            cluster_indices = clusters == cluster
            cluster_products = np.array(products_to_analyze)[cluster_indices]
            cluster_info.append(f"Cluster {cluster + 1}: {', '.join(cluster_products)}")
        
        info_text = [
            html.H4('Clustering Results:', style={'marginBottom': '10px'}),
            html.Div([
                f"Number of products: {len(products_analyzed)}",
                html.Br(),
                f"Warehouse: {selected_warehouse}",
                html.Br(),
                html.Br(),
                "Products by cluster:",
                html.Br(),
                html.Br(),
                *[html.Div([info, html.Br()]) for info in cluster_info]
            ])
        ]
        
        return fig_series, info_text
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        # Create empty figure with error message
        fig_error = go.Figure()
        fig_error.add_annotation(
            text=f"Error: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color="red")
        )
        fig_error.update_layout(
            title="Error occurred while processing data",
            title_x=0.5
        )
        
        info_text = [
            html.H4('Error in Analysis:', style={'marginBottom': '10px', 'color': 'red'}),
            html.Div(str(e))
        ]
        
        return fig_error, info_text

if __name__ == '__main__':
    print("Starting clustering analysis dashboard...")
    print("Once running, open your web browser and go to: http://127.0.0.1:8050/")
    app.run(debug=True, host='0.0.0.0')