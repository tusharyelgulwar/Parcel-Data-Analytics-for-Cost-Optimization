"""
Parcel Cost Optimization Visualizations
Creates comprehensive visualizations for cost analysis using Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for professional-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ParcelVisualizer:
    def __init__(self, df):
        """
        Initialize visualizer with parcel data
        
        Args:
            df (pandas.DataFrame): Parcel shipment data
        """
        self.df = df.copy()
        self.prepare_data()
        
        # Set up the plotting parameters
        self.fig_size = (12, 8)
        self.dpi = 300
        
    def prepare_data(self):
        """Prepare data for visualization"""
        # Ensure date columns are datetime
        self.df['ship_date'] = pd.to_datetime(self.df['ship_date'])
        
        # Create additional metrics for visualization
        self.df['month'] = self.df['ship_date'].dt.month
        self.df['quarter'] = self.df['ship_date'].dt.quarter
        self.df['year_month'] = self.df['ship_date'].dt.to_period('M')
        
        # Create weight categories
        self.df['weight_class'] = pd.cut(self.df['package_weight'], 
                                       bins=[0, 1, 5, 20, 50, float('inf')], 
                                       labels=['<1lb', '1-5lb', '5-20lb', '20-50lb', '>50lb'])
        
        # Create region categories (simplified)
        region_mapping = {
            'CA': 'West', 'OR': 'West', 'WA': 'West', 'NV': 'West', 'AZ': 'West',
            'TX': 'South', 'FL': 'South', 'GA': 'South', 'NC': 'South',
            'NY': 'Northeast', 'PA': 'Northeast', 'NJ': 'Northeast',
            'IL': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest', 'WI': 'Midwest'
        }
        
        self.df['origin_region'] = self.df['origin_state'].map(region_mapping)
        self.df['destination_region'] = self.df['destination_state'].map(region_mapping)
    
    def plot_cost_trends_over_time(self):
        """Plot cost trends over time"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Parcel Cost Trends Over Time', fontsize=16, fontweight='bold')
        
        # Monthly cost trends
        monthly_costs = self.df.groupby('year_month')['total_cost'].agg(['mean', 'sum', 'count'])
        
        axes[0, 0].plot(monthly_costs.index.astype(str), monthly_costs['mean'], 
                       marker='o', linewidth=2, markersize=6)
        axes[0, 0].set_title('Average Cost per Shipment by Month')
        axes[0, 0].set_ylabel('Average Cost ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Total monthly costs
        axes[0, 1].bar(monthly_costs.index.astype(str), monthly_costs['sum'], 
                      color='skyblue', alpha=0.7)
        axes[0, 1].set_title('Total Monthly Shipping Costs')
        axes[0, 1].set_ylabel('Total Cost ($)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Volume trends
        axes[1, 0].bar(monthly_costs.index.astype(str), monthly_costs['count'], 
                      color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Monthly Shipment Volume')
        axes[1, 0].set_ylabel('Number of Shipments')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Cost per shipment distribution over time
        quarterly_stats = self.df.groupby('quarter')['total_cost'].describe()
        axes[1, 1].boxplot([self.df[self.df['quarter'] == q]['total_cost'].values 
                           for q in quarterly_stats.index], 
                          labels=quarterly_stats.index)
        axes[1, 1].set_title('Cost Distribution by Quarter')
        axes[1, 1].set_ylabel('Cost ($)')
        axes[1, 1].set_xlabel('Quarter')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('reports/cost_trends_over_time.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_carrier_analysis(self):
        """Plot carrier performance analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Carrier Performance Analysis', fontsize=16, fontweight='bold')
        
        # Carrier cost comparison
        carrier_costs = self.df.groupby('carrier_name')['total_cost'].agg(['mean', 'std', 'count'])
        carrier_costs = carrier_costs.sort_values('mean', ascending=True)
        
        bars = axes[0, 0].bar(carrier_costs.index, carrier_costs['mean'], 
                             color='steelblue', alpha=0.7)
        axes[0, 0].errorbar(carrier_costs.index, carrier_costs['mean'], 
                           yerr=carrier_costs['std'], fmt='none', color='black', capsize=5)
        axes[0, 0].set_title('Average Cost by Carrier')
        axes[0, 0].set_ylabel('Average Cost ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, carrier_costs['mean']):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'${value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Carrier volume vs cost scatter
        axes[0, 1].scatter(carrier_costs['count'], carrier_costs['mean'], 
                          s=100, alpha=0.7, c=range(len(carrier_costs)), cmap='viridis')
        for i, carrier in enumerate(carrier_costs.index):
            axes[0, 1].annotate(carrier, (carrier_costs['count'].iloc[i], 
                                        carrier_costs['mean'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=9)
        axes[0, 1].set_title('Volume vs Average Cost by Carrier')
        axes[0, 1].set_xlabel('Number of Shipments')
        axes[0, 1].set_ylabel('Average Cost ($)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cost distribution by carrier
        carrier_list = self.df['carrier_name'].unique()
        cost_data = [self.df[self.df['carrier_name'] == carrier]['total_cost'].values 
                    for carrier in carrier_list]
        
        box_plot = axes[1, 0].boxplot(cost_data, labels=carrier_list, patch_artist=True)
        colors = plt.cm.Set3(np.linspace(0, 1, len(carrier_list)))
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
        
        axes[1, 0].set_title('Cost Distribution by Carrier')
        axes[1, 0].set_ylabel('Cost ($)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Cost efficiency (cost per pound)
        carrier_efficiency = self.df.groupby('carrier_name').apply(
            lambda x: x['total_cost'].sum() / x['package_weight'].sum()).sort_values()
        
        bars = axes[1, 1].bar(carrier_efficiency.index, carrier_efficiency.values,
                             color='coral', alpha=0.7)
        axes[1, 1].set_title('Cost Efficiency (Cost per Pound)')
        axes[1, 1].set_ylabel('Cost per Pound ($)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars, carrier_efficiency.values):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'${value:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('reports/carrier_analysis.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_regional_analysis(self):
        """Plot regional cost analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Regional Cost Analysis', fontsize=16, fontweight='bold')
        
        # Origin region costs
        origin_costs = self.df.groupby('origin_region')['total_cost'].agg(['mean', 'count'])
        origin_costs = origin_costs.sort_values('mean', ascending=False)
        
        bars = axes[0, 0].bar(origin_costs.index, origin_costs['mean'], 
                             color='lightcoral', alpha=0.7)
        axes[0, 0].set_title('Average Cost by Origin Region')
        axes[0, 0].set_ylabel('Average Cost ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add volume annotations
        for bar, count in zip(bars, origin_costs['count']):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'n={count}', ha='center', va='bottom', fontsize=9)
        
        # Destination region costs
        dest_costs = self.df.groupby('destination_region')['total_cost'].agg(['mean', 'count'])
        dest_costs = dest_costs.sort_values('mean', ascending=False)
        
        bars = axes[0, 1].bar(dest_costs.index, dest_costs['mean'], 
                             color='lightblue', alpha=0.7)
        axes[0, 1].set_title('Average Cost by Destination Region')
        axes[0, 1].set_ylabel('Average Cost ($)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        for bar, count in zip(bars, dest_costs['count']):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'n={count}', ha='center', va='bottom', fontsize=9)
        
        # Cross-region heatmap
        cross_region_costs = self.df.groupby(['origin_region', 'destination_region'])['total_cost'].mean().unstack()
        sns.heatmap(cross_region_costs, annot=True, fmt='.1f', cmap='YlOrRd', 
                   ax=axes[1, 0], cbar_kws={'label': 'Average Cost ($)'})
        axes[1, 0].set_title('Cross-Region Cost Heatmap')
        axes[1, 0].set_xlabel('Destination Region')
        axes[1, 0].set_ylabel('Origin Region')
        
        # Zone analysis
        zone_costs = self.df.groupby('zone')['total_cost'].agg(['mean', 'count'])
        zone_costs = zone_costs.sort_values('mean', ascending=False)
        
        bars = axes[1, 1].bar(zone_costs.index.astype(str), zone_costs['mean'], 
                             color='gold', alpha=0.7)
        axes[1, 1].set_title('Average Cost by Shipping Zone')
        axes[1, 1].set_ylabel('Average Cost ($)')
        axes[1, 1].set_xlabel('Zone')
        
        for bar, count in zip(bars, zone_costs['count']):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'n={count}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('reports/regional_analysis.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_weight_class_analysis(self):
        """Plot weight class cost analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Weight Class Cost Analysis', fontsize=16, fontweight='bold')
        
        # Weight class cost comparison
        weight_costs = self.df.groupby('weight_class')['total_cost'].agg(['mean', 'std', 'count'])
        weight_costs = weight_costs.sort_values('mean', ascending=True)
        
        bars = axes[0, 0].bar(weight_costs.index, weight_costs['mean'], 
                             color='mediumseagreen', alpha=0.7)
        axes[0, 0].errorbar(weight_costs.index, weight_costs['mean'], 
                           yerr=weight_costs['std'], fmt='none', color='black', capsize=5)
        axes[0, 0].set_title('Average Cost by Weight Class')
        axes[0, 0].set_ylabel('Average Cost ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Cost per pound analysis
        cost_per_pound = self.df.groupby('weight_class').apply(
            lambda x: x['total_cost'].mean() / x['package_weight'].mean())
        
        bars = axes[0, 1].bar(cost_per_pound.index, cost_per_pound.values,
                             color='orange', alpha=0.7)
        axes[0, 1].set_title('Cost Efficiency by Weight Class')
        axes[0, 1].set_ylabel('Cost per Pound ($)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Weight distribution
        weight_dist = self.df['weight_class'].value_counts().sort_index()
        wedges, texts, autotexts = axes[1, 0].pie(weight_dist.values, labels=weight_dist.index,
                                                  autopct='%1.1f%%', startangle=90)
        axes[1, 0].set_title('Weight Class Distribution')
        
        # Scatter plot: Weight vs Cost
        scatter = axes[1, 1].scatter(self.df['package_weight'], self.df['total_cost'], 
                                   c=self.df['total_cost'], cmap='viridis', alpha=0.6, s=20)
        axes[1, 1].set_title('Package Weight vs Total Cost')
        axes[1, 1].set_xlabel('Package Weight (lbs)')
        axes[1, 1].set_ylabel('Total Cost ($)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=axes[1, 1])
        cbar.set_label('Total Cost ($)')
        
        plt.tight_layout()
        plt.savefig('reports/weight_class_analysis.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_service_type_analysis(self):
        """Plot service type analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Service Type Analysis', fontsize=16, fontweight='bold')
        
        # Service type cost comparison
        service_costs = self.df.groupby('service_type')['total_cost'].agg(['mean', 'count'])
        service_costs = service_costs.sort_values('mean', ascending=True)
        
        bars = axes[0, 0].bar(service_costs.index, service_costs['mean'], 
                             color='purple', alpha=0.7)
        axes[0, 0].set_title('Average Cost by Service Type')
        axes[0, 0].set_ylabel('Average Cost ($)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Delivery time vs cost
        service_delivery = self.df.groupby('service_type').agg({
            'total_cost': 'mean',
            'delivery_time_days': 'mean'
        })
        
        scatter = axes[0, 1].scatter(service_delivery['delivery_time_days'], 
                                   service_delivery['total_cost'],
                                   s=service_costs['count'] * 3, alpha=0.7, c=range(len(service_delivery)), 
                                   cmap='plasma')
        
        for i, service in enumerate(service_delivery.index):
            axes[0, 1].annotate(service, 
                               (service_delivery['delivery_time_days'].iloc[i], 
                                service_delivery['total_cost'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        axes[0, 1].set_title('Delivery Time vs Cost by Service Type')
        axes[0, 1].set_xlabel('Average Delivery Time (days)')
        axes[0, 1].set_ylabel('Average Cost ($)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Service type volume
        service_volume = self.df['service_type'].value_counts()
        wedges, texts, autotexts = axes[1, 0].pie(service_volume.values, labels=service_volume.index,
                                                  autopct='%1.1f%%', startangle=90)
        axes[1, 0].set_title('Service Type Volume Distribution')
        
        # Cost efficiency (cost per delivery day)
        service_efficiency = service_delivery['total_cost'] / service_delivery['delivery_time_days']
        service_efficiency = service_efficiency.sort_values(ascending=True)
        
        bars = axes[1, 1].bar(service_efficiency.index, service_efficiency.values,
                             color='teal', alpha=0.7)
        axes[1, 1].set_title('Cost Efficiency (Cost per Delivery Day)')
        axes[1, 1].set_ylabel('Cost per Day ($)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('reports/service_type_analysis.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_cost_components_breakdown(self):
        """Plot cost components breakdown"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Cost Components Analysis', fontsize=16, fontweight='bold')
        
        # Cost components pie chart
        cost_components = ['shipping_cost', 'fuel_surcharge', 'residential_surcharge',
                          'delivery_confirmation_fee', 'signature_confirmation_fee']
        
        component_totals = self.df[cost_components].sum()
        component_percentages = (component_totals / component_totals.sum()) * 100
        
        wedges, texts, autotexts = axes[0, 0].pie(component_totals.values, 
                                                  labels=[comp.replace('_', ' ').title() 
                                                         for comp in cost_components],
                                                  autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Total Cost Breakdown by Component')
        
        # Cost components over time
        monthly_components = self.df.groupby('year_month')[cost_components].sum()
        
        for component in cost_components:
            axes[0, 1].plot(monthly_components.index.astype(str), monthly_components[component],
                           marker='o', label=component.replace('_', ' ').title(), linewidth=2)
        
        axes[0, 1].set_title('Cost Components Trend Over Time')
        axes[0, 1].set_ylabel('Cost ($)')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cost components by carrier
        carrier_components = self.df.groupby('carrier_name')[cost_components].mean()
        
        x = np.arange(len(carrier_components.index))
        width = 0.15
        
        for i, component in enumerate(cost_components):
            axes[1, 0].bar(x + i * width, carrier_components[component], width,
                          label=component.replace('_', ' ').title(), alpha=0.8)
        
        axes[1, 0].set_title('Average Cost Components by Carrier')
        axes[1, 0].set_ylabel('Average Cost ($)')
        axes[1, 0].set_xlabel('Carrier')
        axes[1, 0].set_xticks(x + width * 2)
        axes[1, 0].set_xticklabels(carrier_components.index, rotation=45)
        axes[1, 0].legend()
        
        # Cost component correlations
        correlation_matrix = self.df[cost_components + ['total_cost']].corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   ax=axes[1, 1], cbar_kws={'label': 'Correlation Coefficient'})
        axes[1, 1].set_title('Cost Components Correlation Matrix')
        
        plt.tight_layout()
        plt.savefig('reports/cost_components_analysis.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def plot_cost_optimization_insights(self):
        """Plot cost optimization insights and recommendations"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Cost Optimization Insights', fontsize=16, fontweight='bold')
        
        # Top cost drivers
        cost_correlations = self.df[['package_weight', 'zone', 'declared_value', 
                                   'delivery_time_days', 'volume']].corrwith(self.df['total_cost'])
        cost_correlations = cost_correlations.sort_values(ascending=True)
        
        bars = axes[0, 0].barh(cost_correlations.index, cost_correlations.values,
                              color='red', alpha=0.7)
        axes[0, 0].set_title('Top Cost Drivers (Correlation with Total Cost)')
        axes[0, 0].set_xlabel('Correlation Coefficient')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Potential savings by carrier
        carrier_avg = self.df['total_cost'].mean()
        carrier_savings = self.df.groupby('carrier_name').apply(
            lambda x: (x['total_cost'].mean() - carrier_avg) * x['total_cost'].count())
        carrier_savings = carrier_savings.sort_values(ascending=False)
        
        colors = ['red' if x > 0 else 'green' for x in carrier_savings.values]
        bars = axes[0, 1].bar(carrier_savings.index, carrier_savings.values, color=colors, alpha=0.7)
        axes[0, 1].set_title('Potential Savings by Switching Carriers')
        axes[0, 1].set_ylabel('Potential Savings ($)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Cost outliers identification
        Q1 = self.df['total_cost'].quantile(0.25)
        Q3 = self.df['total_cost'].quantile(0.75)
        IQR = Q3 - Q1
        outliers = self.df[(self.df['total_cost'] < Q1 - 1.5 * IQR) | 
                          (self.df['total_cost'] > Q3 + 1.5 * IQR)]
        
        axes[1, 0].hist(self.df['total_cost'], bins=50, alpha=0.7, color='skyblue', label='Normal')
        axes[1, 0].hist(outliers['total_cost'], bins=20, alpha=0.7, color='red', label='Outliers')
        axes[1, 0].set_title('Cost Distribution and Outliers')
        axes[1, 0].set_xlabel('Total Cost ($)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Optimization recommendations
        recommendations = [
            f"Outliers identified: {len(outliers)} shipments",
            f"Potential savings from outliers: ${outliers['total_cost'].sum() - len(outliers) * Q3:.2f}",
            f"Most expensive carrier: {self.df.groupby('carrier_name')['total_cost'].mean().idxmax()}",
            f"Most cost-effective carrier: {self.df.groupby('carrier_name')['total_cost'].mean().idxmin()}",
            f"Average cost per pound: ${(self.df['total_cost'].sum() / self.df['package_weight'].sum()):.2f}"
        ]
        
        axes[1, 1].text(0.1, 0.9, "Key Recommendations:", fontsize=14, fontweight='bold',
                       transform=axes[1, 1].transAxes)
        
        for i, rec in enumerate(recommendations):
            axes[1, 1].text(0.1, 0.8 - i*0.12, f"• {rec}", fontsize=11,
                           transform=axes[1, 1].transAxes)
        
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('reports/cost_optimization_insights.png', dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def generate_all_visualizations(self):
        """Generate all visualizations"""
        print("Generating comprehensive parcel cost analysis visualizations...")
        
        # Create reports directory if it doesn't exist
        import os
        os.makedirs('reports', exist_ok=True)
        
        # Generate all plots
        self.plot_cost_trends_over_time()
        self.plot_carrier_analysis()
        self.plot_regional_analysis()
        self.plot_weight_class_analysis()
        self.plot_service_type_analysis()
        self.plot_cost_components_breakdown()
        self.plot_cost_optimization_insights()
        
        print("All visualizations generated and saved to 'reports/' directory")

def main():
    """Main function to run visualization analysis"""
    # Load sample data
    from data_extraction import ParcelDataExtractor
    
    # Generate sample data for demonstration
    extractor = ParcelDataExtractor('localhost', 'ParcelAnalytics')
    df = extractor.extract_parcel_data(limit=10000)
    
    if df is not None:
        # Initialize visualizer
        visualizer = ParcelVisualizer(df)
        
        # Generate all visualizations
        visualizer.generate_all_visualizations()
        
        return visualizer
    else:
        print("Failed to load data for visualization")
        return None

if __name__ == "__main__":
    visualizer = main()

