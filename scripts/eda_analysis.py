"""
Exploratory Data Analysis for Parcel Cost Optimization
Identifies cost inefficiencies by carrier, region, and weight class
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ParcelEDA:
    def __init__(self, df):
        """
        Initialize EDA with parcel data
        
        Args:
            df (pandas.DataFrame): Parcel shipment data
        """
        self.df = df.copy()
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data for analysis"""
        print("Preparing data for analysis...")
        
        # Convert date columns
        self.df['ship_date'] = pd.to_datetime(self.df['ship_date'])
        self.df['delivery_date'] = pd.to_datetime(self.df['delivery_date'])
        
        # Calculate additional metrics
        self.df['delivery_time_days'] = (self.df['delivery_date'] - self.df['ship_date']).dt.days
        self.df['volume'] = self.df['package_length'] * self.df['package_width'] * self.df['package_height']
        self.df['density'] = self.df['package_weight'] / self.df['volume']
        self.df['cost_per_pound'] = self.df['total_cost'] / self.df['package_weight']
        self.df['cost_per_package'] = self.df['total_cost'] / self.df['package_count']
        
        # Create weight categories
        self.df['weight_class'] = pd.cut(self.df['package_weight'], 
                                       bins=[0, 1, 5, 20, 50, float('inf')], 
                                       labels=['<1lb', '1-5lb', '5-20lb', '20-50lb', '>50lb'])
        
        # Create region categories
        self.df['origin_region'] = self.df['origin_state'].map(self._get_region_mapping())
        self.df['destination_region'] = self.df['destination_state'].map(self._get_region_mapping())
        
        # Create shipping distance category (simplified based on zone)
        self.df['distance_category'] = pd.cut(self.df['zone'], 
                                            bins=[0, 2, 4, 6, 8, float('inf')], 
                                            labels=['Local', 'Regional', 'Cross-Country', 'Long Distance', 'Overseas'])
        
        print(f"Data prepared: {len(self.df)} records")
        
    def _get_region_mapping(self):
        """Map US states to regions"""
        return {
            'CA': 'West', 'OR': 'West', 'WA': 'West', 'NV': 'West', 'AZ': 'West',
            'UT': 'West', 'CO': 'West', 'WY': 'West', 'MT': 'West', 'ID': 'West',
            'NM': 'West', 'TX': 'South', 'OK': 'South', 'AR': 'South', 'LA': 'South',
            'MS': 'South', 'AL': 'South', 'TN': 'South', 'KY': 'South', 'WV': 'South',
            'VA': 'South', 'NC': 'South', 'SC': 'South', 'GA': 'South', 'FL': 'South',
            'NY': 'Northeast', 'PA': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast',
            'RI': 'Northeast', 'MA': 'Northeast', 'VT': 'Northeast', 'NH': 'Northeast',
            'ME': 'Northeast', 'DE': 'Northeast', 'MD': 'Northeast', 'DC': 'Northeast',
            'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest',
            'WI': 'Midwest', 'MN': 'Midwest', 'IA': 'Midwest', 'MO': 'Midwest',
            'ND': 'Midwest', 'SD': 'Midwest', 'NE': 'Midwest', 'KS': 'Midwest'
        }
    
    def basic_statistics(self):
        """Generate basic statistics summary"""
        print("\n=== BASIC STATISTICS ===")
        
        stats = {
            'Total Shipments': len(self.df),
            'Total Cost': f"${self.df['total_cost'].sum():,.2f}",
            'Average Cost per Shipment': f"${self.df['total_cost'].mean():.2f}",
            'Cost Standard Deviation': f"${self.df['total_cost'].std():.2f}",
            'Median Cost': f"${self.df['total_cost'].median():.2f}",
            'Date Range': f"{self.df['ship_date'].min().strftime('%Y-%m-%d')} to {self.df['ship_date'].max().strftime('%Y-%m-%d')}",
            'Unique Carriers': self.df['carrier_name'].nunique(),
            'Average Package Weight': f"{self.df['package_weight'].mean():.2f} lbs",
            'Average Delivery Time': f"{self.df['delivery_time_days'].mean():.1f} days"
        }
        
        for key, value in stats.items():
            print(f"{key}: {value}")
        
        return stats
    
    def carrier_analysis(self):
        """Analyze cost efficiency by carrier"""
        print("\n=== CARRIER ANALYSIS ===")
        
        carrier_stats = self.df.groupby('carrier_name').agg({
            'total_cost': ['count', 'sum', 'mean', 'std'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean',
            'delivery_time_days': 'mean',
            'delivery_status': lambda x: (x == 'Delivered').mean()
        }).round(2)
        
        carrier_stats.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Cost_Std', 
                                'Avg_Weight', 'Cost_Per_Lb', 'Avg_Delivery_Days', 'Delivery_Success_Rate']
        
        # Sort by average cost
        carrier_stats = carrier_stats.sort_values('Avg_Cost', ascending=False)
        
        print("Carrier Performance Summary:")
        print(carrier_stats)
        
        # Identify cost inefficiencies
        avg_cost_overall = self.df['total_cost'].mean()
        inefficient_carriers = carrier_stats[carrier_stats['Avg_Cost'] > avg_cost_overall * 1.1]
        
        print(f"\nInefficient Carriers (>{avg_cost_overall:.2f} avg cost):")
        for carrier in inefficient_carriers.index:
            cost_diff = carrier_stats.loc[carrier, 'Avg_Cost'] - avg_cost_overall
            print(f"{carrier}: ${cost_diff:.2f} above average")
        
        return carrier_stats
    
    def regional_analysis(self):
        """Analyze cost patterns by region"""
        print("\n=== REGIONAL ANALYSIS ===")
        
        # Origin region analysis
        origin_analysis = self.df.groupby('origin_region').agg({
            'total_cost': ['count', 'mean'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean'
        }).round(2)
        
        origin_analysis.columns = ['Shipments', 'Avg_Cost', 'Avg_Weight', 'Cost_Per_Lb']
        
        # Destination region analysis
        dest_analysis = self.df.groupby('destination_region').agg({
            'total_cost': ['count', 'mean'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean'
        }).round(2)
        
        dest_analysis.columns = ['Shipments', 'Avg_Cost', 'Avg_Weight', 'Cost_Per_Lb']
        
        print("Origin Region Analysis:")
        print(origin_analysis.sort_values('Avg_Cost', ascending=False))
        
        print("\nDestination Region Analysis:")
        print(dest_analysis.sort_values('Avg_Cost', ascending=False))
        
        # Cross-region analysis
        cross_region = self.df.groupby(['origin_region', 'destination_region']).agg({
            'total_cost': ['count', 'mean'],
            'package_weight': 'mean'
        }).round(2)
        
        cross_region.columns = ['Shipments', 'Avg_Cost', 'Avg_Weight']
        
        print("\nCross-Region Analysis (Top 10 by Average Cost):")
        print(cross_region.sort_values('Avg_Cost', ascending=False).head(10))
        
        return origin_analysis, dest_analysis, cross_region
    
    def weight_class_analysis(self):
        """Analyze cost efficiency by weight class"""
        print("\n=== WEIGHT CLASS ANALYSIS ===")
        
        weight_analysis = self.df.groupby('weight_class').agg({
            'total_cost': ['count', 'sum', 'mean', 'std'],
            'package_weight': 'mean',
            'cost_per_pound': 'mean',
            'cost_per_package': 'mean'
        }).round(2)
        
        weight_analysis.columns = ['Shipments', 'Total_Cost', 'Avg_Cost', 'Cost_Std',
                                 'Avg_Weight', 'Cost_Per_Lb', 'Cost_Per_Package']
        
        print("Weight Class Analysis:")
        print(weight_analysis)
        
        # Identify inefficient weight classes
        print("\nCost Efficiency by Weight Class:")
        for weight_class in weight_analysis.index:
            cost_per_lb = weight_analysis.loc[weight_class, 'Cost_Per_Lb']
            avg_weight = weight_analysis.loc[weight_class, 'Avg_Weight']
            print(f"{weight_class}: ${cost_per_lb:.2f}/lb (avg weight: {avg_weight:.1f}lbs)")
        
        return weight_analysis
    
    def service_type_analysis(self):
        """Analyze cost efficiency by service type"""
        print("\n=== SERVICE TYPE ANALYSIS ===")
        
        service_analysis = self.df.groupby('service_type').agg({
            'total_cost': ['count', 'mean', 'std'],
            'package_weight': 'mean',
            'delivery_time_days': 'mean',
            'delivery_status': lambda x: (x == 'Delivered').mean()
        }).round(2)
        
        service_analysis.columns = ['Shipments', 'Avg_Cost', 'Cost_Std', 'Avg_Weight',
                                   'Avg_Delivery_Days', 'Delivery_Success_Rate']
        
        print("Service Type Analysis:")
        print(service_analysis.sort_values('Avg_Cost', ascending=False))
        
        # Calculate cost per day for delivery
        service_analysis['Cost_Per_Day'] = service_analysis['Avg_Cost'] / service_analysis['Avg_Delivery_Days']
        
        print("\nCost Efficiency (Cost per Delivery Day):")
        for service in service_analysis.index:
            cost_per_day = service_analysis.loc[service, 'Cost_Per_Day']
            avg_days = service_analysis.loc[service, 'Avg_Delivery_Days']
            print(f"{service}: ${cost_per_day:.2f}/day (avg {avg_days:.1f} days)")
        
        return service_analysis
    
    def cost_driver_analysis(self):
        """Identify top cost drivers"""
        print("\n=== COST DRIVER ANALYSIS ===")
        
        # Correlation analysis
        numeric_cols = ['total_cost', 'package_weight', 'package_length', 'package_width', 
                       'package_height', 'declared_value', 'zone', 'delivery_time_days',
                       'volume', 'density']
        
        correlation_matrix = self.df[numeric_cols].corr()
        cost_correlations = correlation_matrix['total_cost'].sort_values(ascending=False)
        
        print("Top Cost Correlations:")
        for variable, correlation in cost_correlations.items():
            if variable != 'total_cost':
                print(f"{variable}: {correlation:.3f}")
        
        # Cost breakdown analysis
        cost_components = ['shipping_cost', 'fuel_surcharge', 'residential_surcharge',
                          'delivery_confirmation_fee', 'signature_confirmation_fee']
        
        component_analysis = self.df[cost_components].describe()
        print("\nCost Component Analysis:")
        print(component_analysis)
        
        # Percentage of total cost by component
        total_component_cost = self.df[cost_components].sum().sum()
        print(f"\nCost Component Percentages:")
        for component in cost_components:
            component_total = self.df[component].sum()
            percentage = (component_total / total_component_cost) * 100
            print(f"{component}: {percentage:.1f}%")
        
        return cost_correlations, component_analysis
    
    def generate_insights(self):
        """Generate key insights from EDA"""
        print("\n=== KEY INSIGHTS ===")
        
        insights = []
        
        # Carrier insights
        carrier_stats = self.carrier_analysis()
        most_expensive_carrier = carrier_stats['Avg_Cost'].idxmax()
        cheapest_carrier = carrier_stats['Avg_Cost'].idxmin()
        
        insights.append(f"Most expensive carrier: {most_expensive_carrier} (${carrier_stats.loc[most_expensive_carrier, 'Avg_Cost']:.2f})")
        insights.append(f"Most cost-effective carrier: {cheapest_carrier} (${carrier_stats.loc[cheapest_carrier, 'Avg_Cost']:.2f})")
        
        # Weight class insights
        weight_stats = self.weight_class_analysis()
        most_expensive_weight = weight_stats['Cost_Per_Lb'].idxmax()
        cheapest_weight = weight_stats['Cost_Per_Lb'].idxmin()
        
        insights.append(f"Most expensive weight class: {most_expensive_weight} (${weight_stats.loc[most_expensive_weight, 'Cost_Per_Lb']:.2f}/lb)")
        insights.append(f"Most cost-effective weight class: {cheapest_weight} (${weight_stats.loc[cheapest_weight, 'Cost_Per_Lb']:.2f}/lb)")
        
        # Regional insights
        origin_stats, _, _ = self.regional_analysis()
        most_expensive_origin = origin_stats['Avg_Cost'].idxmax()
        cheapest_origin = origin_stats['Avg_Cost'].idxmin()
        
        insights.append(f"Most expensive origin region: {most_expensive_origin} (${origin_stats.loc[most_expensive_origin, 'Avg_Cost']:.2f})")
        insights.append(f"Most cost-effective origin region: {cheapest_origin} (${origin_stats.loc[cheapest_origin, 'Avg_Cost']:.2f})")
        
        # Cost savings potential
        avg_cost = self.df['total_cost'].mean()
        expensive_shipments = self.df[self.df['total_cost'] > avg_cost * 1.5]
        potential_savings = (expensive_shipments['total_cost'] - avg_cost * 1.2).sum()
        
        insights.append(f"Potential cost savings from expensive shipments: ${potential_savings:,.2f}")
        insights.append(f"Number of expensive shipments (>1.5x avg): {len(expensive_shipments)}")
        
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
        
        return insights
    
    def export_analysis_results(self, filename=None):
        """Export analysis results to Excel"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"reports/eda_analysis_{timestamp}.xlsx"
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Basic statistics
            stats_df = pd.DataFrame([self.basic_statistics()]).T
            stats_df.to_excel(writer, sheet_name='Basic_Stats')
            
            # Carrier analysis
            carrier_stats = self.carrier_analysis()
            carrier_stats.to_excel(writer, sheet_name='Carrier_Analysis')
            
            # Regional analysis
            origin_stats, dest_stats, cross_stats = self.regional_analysis()
            origin_stats.to_excel(writer, sheet_name='Origin_Region')
            dest_stats.to_excel(writer, sheet_name='Destination_Region')
            cross_stats.to_excel(writer, sheet_name='Cross_Region')
            
            # Weight class analysis
            weight_stats = self.weight_class_analysis()
            weight_stats.to_excel(writer, sheet_name='Weight_Class')
            
            # Service type analysis
            service_stats = self.service_type_analysis()
            service_stats.to_excel(writer, sheet_name='Service_Type')
            
            # Cost correlations
            cost_corr, _ = self.cost_driver_analysis()
            cost_corr.to_excel(writer, sheet_name='Cost_Correlations')
        
        print(f"\nAnalysis results exported to: {filename}")
        return filename

def main():
    """Main function to run EDA analysis"""
    # Load sample data (in real scenario, this would come from data_extraction.py)
    from data_extraction import ParcelDataExtractor
    
    # Generate sample data for demonstration
    extractor = ParcelDataExtractor('localhost', 'ParcelAnalytics')
    df = extractor.extract_parcel_data(limit=10000)
    
    if df is not None:
        # Initialize EDA
        eda = ParcelEDA(df)
        
        # Run all analyses
        eda.basic_statistics()
        eda.carrier_analysis()
        eda.regional_analysis()
        eda.weight_class_analysis()
        eda.service_type_analysis()
        eda.cost_driver_analysis()
        eda.generate_insights()
        
        # Export results
        eda.export_analysis_results()
        
        return eda
    else:
        print("Failed to load data for analysis")
        return None

if __name__ == "__main__":
    eda = main()

