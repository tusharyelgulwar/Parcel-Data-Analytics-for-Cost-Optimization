"""
Power BI Data Preparation for Parcel Cost Optimization Dashboard
Prepares data exports and creates Power BI-ready datasets
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

class PowerBIDataPrep:
    def __init__(self, df):
        """
        Initialize Power BI data preparator
        
        Args:
            df (pandas.DataFrame): Parcel shipment data
        """
        self.df = df.copy()
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data for Power BI dashboard"""
        print("Preparing data for Power BI dashboard...")
        
        # Convert date columns
        self.df['ship_date'] = pd.to_datetime(self.df['ship_date'])
        self.df['delivery_date'] = pd.to_datetime(self.df['delivery_date'])
        
        # Create additional metrics for Power BI
        self.df['delivery_time_days'] = (self.df['delivery_date'] - self.df['ship_date']).dt.days
        self.df['volume'] = self.df['package_length'] * self.df['package_width'] * self.df['package_height']
        self.df['density'] = self.df['package_weight'] / (self.df['volume'] + 1e-6)
        self.df['dimensional_weight'] = self.df['volume'] / 139
        
        # Create time-based dimensions
        self.df['year'] = self.df['ship_date'].dt.year
        self.df['month'] = self.df['ship_date'].dt.month
        self.df['quarter'] = self.df['ship_date'].dt.quarter
        self.df['year_month'] = self.df['ship_date'].dt.to_period('M')
        self.df['day_of_week'] = self.df['ship_date'].dt.day_name()
        self.df['is_weekend'] = self.df['ship_date'].dt.dayofweek >= 5
        
        # Create weight categories
        self.df['weight_class'] = pd.cut(self.df['package_weight'], 
                                       bins=[0, 1, 5, 20, 50, float('inf')], 
                                       labels=['<1lb', '1-5lb', '5-20lb', '20-50lb', '>50lb'])
        
        # Create region mappings
        region_mapping = {
            'CA': 'West', 'OR': 'West', 'WA': 'West', 'NV': 'West', 'AZ': 'West',
            'UT': 'West', 'CO': 'West', 'WY': 'West', 'MT': 'West', 'ID': 'West',
            'TX': 'South', 'OK': 'South', 'AR': 'South', 'LA': 'South',
            'MS': 'South', 'AL': 'South', 'TN': 'South', 'KY': 'South',
            'VA': 'South', 'NC': 'South', 'SC': 'South', 'GA': 'South', 'FL': 'South',
            'NY': 'Northeast', 'PA': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast',
            'RI': 'Northeast', 'MA': 'Northeast', 'VT': 'Northeast', 'NH': 'Northeast',
            'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest',
            'WI': 'Midwest', 'MN': 'Midwest', 'IA': 'Midwest', 'MO': 'Midwest'
        }
        
        self.df['origin_region'] = self.df['origin_state'].map(region_mapping)
        self.df['destination_region'] = self.df['destination_state'].map(region_mapping)
        
        # Create distance categories
        self.df['distance_category'] = pd.cut(self.df['zone'], 
                                            bins=[0, 2, 4, 6, 8, float('inf')], 
                                            labels=['Local', 'Regional', 'Cross-Country', 'Long Distance', 'Overseas'])
        
        # Create cost metrics
        self.df['cost_per_pound'] = self.df['total_cost'] / self.df['package_weight']
        self.df['cost_per_package'] = self.df['total_cost'] / self.df['package_count']
        self.df['cost_per_volume'] = self.df['total_cost'] / self.df['volume']
        
        # Create efficiency metrics
        self.df['delivery_efficiency'] = self.df['package_weight'] / (self.df['delivery_time_days'] + 1)
        self.df['cost_efficiency_score'] = 1 / (self.df['cost_per_pound'] + 0.01)
        
        # Create performance categories
        avg_cost = self.df['total_cost'].mean()
        self.df['cost_performance'] = pd.cut(self.df['total_cost'], 
                                           bins=[0, avg_cost * 0.8, avg_cost * 1.2, float('inf')],
                                           labels=['Low Cost', 'Average Cost', 'High Cost'])
        
        # Handle missing values
        self.df = self.df.fillna({
            'origin_region': 'Unknown',
            'destination_region': 'Unknown',
            'delivery_time_days': self.df['delivery_time_days'].median()
        })
        
        print(f"Data prepared for Power BI: {len(self.df)} records")
    
    def create_main_dataset(self):
        """Create main dataset for Power BI"""
        print("Creating main dataset for Power BI...")
        
        # Select key columns for main dataset
        main_columns = [
            'shipment_id', 'tracking_number', 'ship_date', 'delivery_date',
            'carrier_name', 'service_type', 'origin_state', 'origin_region',
            'destination_state', 'destination_region', 'zone', 'distance_category',
            'package_weight', 'weight_class', 'package_length', 'package_width', 
            'package_height', 'volume', 'density', 'dimensional_weight',
            'declared_value', 'shipping_cost', 'fuel_surcharge', 'residential_surcharge',
            'delivery_confirmation_fee', 'signature_confirmation_fee', 'total_cost',
            'cost_per_pound', 'cost_per_package', 'cost_per_volume',
            'delivery_time_days', 'delivery_efficiency', 'cost_efficiency_score',
            'delivery_status', 'delivery_attempts', 'cost_performance',
            'year', 'month', 'quarter', 'year_month', 'day_of_week', 'is_weekend'
        ]
        
        main_dataset = self.df[main_columns].copy()
        
        # Add calculated measures
        main_dataset['total_cost_formatted'] = main_dataset['total_cost'].apply(lambda x: f"${x:.2f}")
        main_dataset['cost_per_pound_formatted'] = main_dataset['cost_per_pound'].apply(lambda x: f"${x:.2f}")
        
        return main_dataset
    
    def create_summary_datasets(self):
        """Create summary datasets for Power BI"""
        print("Creating summary datasets...")
        
        summaries = {}
        
        # Carrier summary
        carrier_summary = self.df.groupby('carrier_name').agg({
            'total_cost': ['count', 'sum', 'mean', 'std', 'min', 'max'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean',
            'delivery_time_days': 'mean',
            'delivery_status': lambda x: (x == 'Delivered').mean()
        }).round(2)
        
        carrier_summary.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Cost_Std', 
                                  'Min_Cost', 'Max_Cost', 'Avg_Weight', 'Cost_Per_Lb', 
                                  'Avg_Delivery_Days', 'Delivery_Success_Rate']
        
        carrier_summary = carrier_summary.reset_index()
        summaries['carrier_summary'] = carrier_summary
        
        # Regional summary
        regional_summary = self.df.groupby(['origin_region', 'destination_region']).agg({
            'total_cost': ['count', 'sum', 'mean'],
            'package_weight': 'mean',
            'delivery_time_days': 'mean'
        }).round(2)
        
        regional_summary.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Avg_Weight', 'Avg_Delivery_Days']
        regional_summary = regional_summary.reset_index()
        summaries['regional_summary'] = regional_summary
        
        # Weight class summary
        weight_summary = self.df.groupby('weight_class').agg({
            'total_cost': ['count', 'sum', 'mean', 'std'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean',
            'delivery_time_days': 'mean'
        }).round(2)
        
        weight_summary.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Cost_Std',
                                 'Avg_Weight', 'Cost_Per_Lb', 'Avg_Delivery_Days']
        weight_summary = weight_summary.reset_index()
        summaries['weight_summary'] = weight_summary
        
        # Service type summary
        service_summary = self.df.groupby('service_type').agg({
            'total_cost': ['count', 'sum', 'mean', 'std'],
            'package_weight': 'mean',
            'delivery_time_days': 'mean',
            'delivery_status': lambda x: (x == 'Delivered').mean()
        }).round(2)
        
        service_summary.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Cost_Std',
                                  'Avg_Weight', 'Avg_Delivery_Days', 'Delivery_Success_Rate']
        service_summary = service_summary.reset_index()
        summaries['service_summary'] = service_summary
        
        # Monthly trends
        monthly_trends = self.df.groupby('year_month').agg({
            'total_cost': ['count', 'sum', 'mean'],
            'package_weight': 'mean',
            'delivery_time_days': 'mean'
        }).round(2)
        
        monthly_trends.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Avg_Weight', 'Avg_Delivery_Days']
        monthly_trends = monthly_trends.reset_index()
        monthly_trends['year_month_str'] = monthly_trends['year_month'].astype(str)
        summaries['monthly_trends'] = monthly_trends
        
        return summaries
    
    def create_cost_drivers_dataset(self):
        """Create cost drivers analysis dataset"""
        print("Creating cost drivers dataset...")
        
        # Calculate correlations with total cost
        numeric_cols = ['package_weight', 'package_length', 'package_width', 'package_height',
                       'declared_value', 'zone', 'delivery_time_days', 'volume', 'density']
        
        correlations = self.df[numeric_cols + ['total_cost']].corr()['total_cost'].drop('total_cost').sort_values(ascending=False)
        
        cost_drivers = pd.DataFrame({
            'variable': correlations.index,
            'correlation': correlations.values,
            'abs_correlation': abs(correlations.values)
        }).sort_values('abs_correlation', ascending=False)
        
        # Add category for drivers
        cost_drivers['driver_category'] = pd.cut(cost_drivers['abs_correlation'], 
                                                bins=[0, 0.3, 0.6, 1.0],
                                                labels=['Weak', 'Moderate', 'Strong'])
        
        return cost_drivers
    
    def create_optimization_opportunities(self):
        """Create optimization opportunities dataset"""
        print("Creating optimization opportunities dataset...")
        
        # Calculate benchmarks
        avg_cost = self.df['total_cost'].mean()
        median_cost = self.df['total_cost'].median()
        
        # High-cost shipments (top 20%)
        high_cost_threshold = self.df['total_cost'].quantile(0.8)
        high_cost_shipments = self.df[self.df['total_cost'] > high_cost_threshold].copy()
        
        # Inefficient carriers (above average cost)
        carrier_avg_costs = self.df.groupby('carrier_name')['total_cost'].mean()
        inefficient_carriers = carrier_avg_costs[carrier_avg_costs > avg_cost * 1.1].reset_index()
        inefficient_carriers.columns = ['carrier_name', 'avg_cost']
        inefficient_carriers['savings_potential'] = inefficient_carriers['avg_cost'] - avg_cost
        inefficient_carriers['savings_percentage'] = (inefficient_carriers['savings_potential'] / inefficient_carriers['avg_cost']) * 100
        
        # Regional inefficiencies
        regional_avg_costs = self.df.groupby(['origin_region', 'destination_region'])['total_cost'].mean().reset_index()
        regional_avg_costs.columns = ['origin_region', 'destination_region', 'avg_cost']
        
        # Service type inefficiencies
        service_avg_costs = self.df.groupby('service_type')['total_cost'].mean().reset_index()
        service_avg_costs.columns = ['service_type', 'avg_cost']
        service_inefficiencies = service_avg_costs[service_avg_costs['avg_cost'] > avg_cost * 1.05].copy()
        service_inefficiencies['savings_potential'] = service_inefficiencies['avg_cost'] - avg_cost
        
        optimization_opportunities = {
            'high_cost_shipments': high_cost_shipments,
            'inefficient_carriers': inefficient_carriers,
            'regional_costs': regional_avg_costs,
            'service_inefficiencies': service_inefficiencies,
            'benchmarks': pd.DataFrame({
                'metric': ['Overall Average Cost', 'Overall Median Cost', 'High Cost Threshold'],
                'value': [avg_cost, median_cost, high_cost_threshold]
            })
        }
        
        return optimization_opportunities
    
    def export_powerbi_datasets(self):
        """Export all datasets for Power BI"""
        print("Exporting Power BI datasets...")
        
        # Create powerbi directory
        os.makedirs('powerbi', exist_ok=True)
        
        # Export main dataset
        main_dataset = self.create_main_dataset()
        main_dataset.to_csv('powerbi/parcel_main_dataset.csv', index=False)
        print(f"Main dataset exported: {len(main_dataset)} records")
        
        # Export summary datasets
        summaries = self.create_summary_datasets()
        for name, dataset in summaries.items():
            filename = f'powerbi/{name}.csv'
            dataset.to_csv(filename, index=False)
            print(f"{name} exported: {len(dataset)} records")
        
        # Export cost drivers
        cost_drivers = self.create_cost_drivers_dataset()
        cost_drivers.to_csv('powerbi/cost_drivers.csv', index=False)
        print(f"Cost drivers exported: {len(cost_drivers)} variables")
        
        # Export optimization opportunities
        optimization_opps = self.create_optimization_opportunities()
        for name, dataset in optimization_opps.items():
            if isinstance(dataset, pd.DataFrame):
                filename = f'powerbi/{name}.csv'
                dataset.to_csv(filename, index=False)
                print(f"{name} exported: {len(dataset)} records")
        
        print("\nAll Power BI datasets exported successfully!")
        return True
    
    def create_powerbi_instructions(self):
        """Create instructions for Power BI dashboard setup"""
        instructions = """
# Power BI Dashboard Setup Instructions

## Data Sources
All datasets are available in the 'powerbi' folder as CSV files:
- parcel_main_dataset.csv: Main dataset with all shipment details
- carrier_summary.csv: Carrier performance summary
- regional_summary.csv: Regional cost analysis
- weight_summary.csv: Weight class analysis
- service_summary.csv: Service type analysis
- monthly_trends.csv: Monthly trend data
- cost_drivers.csv: Cost driver correlations
- optimization_opportunities.csv: Various optimization datasets

## Recommended Dashboard Layout

### Page 1: Executive Summary
- Total cost KPI
- Average cost per shipment KPI
- Cost trend over time (line chart)
- Top carriers by volume (bar chart)
- Cost performance by region (map or matrix)

### Page 2: Carrier Analysis
- Carrier cost comparison (bar chart)
- Carrier volume vs cost (scatter plot)
- Carrier efficiency metrics (table)
- Delivery performance by carrier (gauge charts)

### Page 3: Regional Analysis
- Cost heatmap by origin/destination region
- Regional volume analysis
- Distance vs cost analysis
- Zone-based cost breakdown

### Page 4: Cost Optimization
- High-cost shipment analysis
- Inefficient carrier identification
- Service type optimization opportunities
- Weight class cost efficiency

### Page 5: Time Analysis
- Monthly cost trends
- Seasonal patterns
- Day-of-week analysis
- Delivery time vs cost correlation

## Key Measures to Create in Power BI

1. Total Cost = SUM(parcel_main_dataset[total_cost])
2. Average Cost = AVERAGE(parcel_main_dataset[total_cost])
3. Total Shipments = COUNTROWS(parcel_main_dataset)
4. Cost per Pound = DIVIDE(SUM(parcel_main_dataset[total_cost]), SUM(parcel_main_dataset[package_weight]))
5. Average Delivery Time = AVERAGE(parcel_main_dataset[delivery_time_days])
6. Cost Efficiency Score = 1 / (AVERAGE(parcel_main_dataset[cost_per_pound]) + 0.01)

## Filters to Add
- Date range (ship_date)
- Carrier name
- Service type
- Origin/Destination region
- Weight class
- Cost performance category

## Color Coding
- Use red for high costs/inefficiencies
- Use green for low costs/efficiencies
- Use blue for neutral/standard metrics
- Use orange for warnings/attention items

## Interactivity
- Cross-filter all charts
- Enable drill-through for detailed analysis
- Add tooltips with additional metrics
- Implement bookmarks for different views

## Refresh Schedule
- Set up automatic refresh if connected to live data source
- Manual refresh for static CSV files
- Consider daily refresh for operational dashboards
"""
        
        with open('powerbi/PowerBI_Setup_Instructions.md', 'w') as f:
            f.write(instructions)
        
        print("Power BI setup instructions created: powerbi/PowerBI_Setup_Instructions.md")
        return True

def main():
    """Main function to prepare Power BI datasets"""
    # Load sample data
    from data_extraction import ParcelDataExtractor
    
    # Generate sample data for demonstration
    extractor = ParcelDataExtractor('localhost', 'ParcelAnalytics')
    df = extractor.extract_parcel_data(limit=10000)
    
    if df is not None:
        # Initialize Power BI data preparator
        pb_prep = PowerBIDataPrep(df)
        
        # Export all datasets
        pb_prep.export_powerbi_datasets()
        
        # Create setup instructions
        pb_prep.create_powerbi_instructions()
        
        print("\nPower BI data preparation completed successfully!")
        print("Check the 'powerbi' folder for all datasets and setup instructions.")
        
        return pb_prep
    else:
        print("Failed to load data for Power BI preparation")
        return None

if __name__ == "__main__":
    pb_prep = main()

