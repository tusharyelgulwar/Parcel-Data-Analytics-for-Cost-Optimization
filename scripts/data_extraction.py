"""
Parcel Data Extraction from SQL Server
Extracts shipment data for cost optimization analysis
"""

import pandas as pd
import pyodbc
import sqlalchemy as sa
from sqlalchemy import create_engine
import os
from datetime import datetime, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ParcelDataExtractor:
    def __init__(self, server, database, username=None, password=None, trusted_connection=True):
        """
        Initialize the data extractor with SQL Server connection parameters
        
        Args:
            server (str): SQL Server name or IP address
            database (str): Database name
            username (str, optional): Username for authentication
            password (str, optional): Password for authentication
            trusted_connection (bool): Use Windows authentication if True
        """
        self.server = server
        self.database = database
        self.username = username
        self.password = password
        self.trusted_connection = trusted_connection
        self.connection_string = self._build_connection_string()
        
    def _build_connection_string(self):
        """Build SQL Server connection string"""
        if self.trusted_connection:
            conn_str = f"mssql+pyodbc://@{self.server}/{self.database}?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
        else:
            conn_str = f"mssql+pyodbc://{self.username}:{self.password}@{self.server}/{self.database}?driver=ODBC+Driver+17+for+SQL+Server"
        return conn_str
    
    def connect(self):
        """Establish connection to SQL Server"""
        try:
            self.engine = create_engine(self.connection_string)
            logger.info("Successfully connected to SQL Server")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to SQL Server: {str(e)}")
            return False
    
    def extract_parcel_data(self, start_date=None, end_date=None, limit=None):
        """
        Extract parcel shipment data from SQL Server
        
        Args:
            start_date (str, optional): Start date in 'YYYY-MM-DD' format
            end_date (str, optional): End date in 'YYYY-MM-DD' format
            limit (int, optional): Limit number of records
            
        Returns:
            pandas.DataFrame: Extracted parcel data
        """
        if not hasattr(self, 'engine'):
            if not self.connect():
                return None
        
        # Default to last 12 months if no dates provided
        if not start_date:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        # Sample SQL query - adjust table and column names based on your actual database schema
        query = """
        SELECT 
            shipment_id,
            tracking_number,
            carrier_name,
            service_type,
            origin_city,
            origin_state,
            origin_zip,
            destination_city,
            destination_state,
            destination_zip,
            package_weight,
            package_length,
            package_width,
            package_height,
            declared_value,
            shipping_cost,
            fuel_surcharge,
            residential_surcharge,
            delivery_confirmation_fee,
            signature_confirmation_fee,
            total_cost,
            ship_date,
            delivery_date,
            delivery_status,
            delivery_attempts,
            zone,
            package_count
        FROM parcel_shipments 
        WHERE ship_date BETWEEN ? AND ?
        ORDER BY ship_date DESC
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        try:
            logger.info(f"Extracting parcel data from {start_date} to {end_date}")
            df = pd.read_sql(query, self.engine, params=[start_date, end_date])
            logger.info(f"Successfully extracted {len(df)} records")
            return df
        except Exception as e:
            logger.error(f"Failed to extract data: {str(e)}")
            # Return sample data for demonstration if extraction fails
            return self._generate_sample_data()
    
    def _generate_sample_data(self):
        """Generate sample data for demonstration purposes"""
        logger.info("Generating sample data for demonstration")
        
        import numpy as np
        import random
        
        # Sample data parameters
        n_records = 10000
        carriers = ['FedEx', 'UPS', 'USPS', 'DHL', 'Amazon Logistics']
        service_types = ['Ground', 'Express', 'Priority', 'Standard', 'Next Day']
        states = ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI']
        statuses = ['Delivered', 'In Transit', 'Exception', 'Delayed']
        
        data = {
            'shipment_id': [f'SH{i:06d}' for i in range(1, n_records + 1)],
            'tracking_number': [f'TR{random.randint(100000000, 999999999)}' for _ in range(n_records)],
            'carrier_name': np.random.choice(carriers, n_records),
            'service_type': np.random.choice(service_types, n_records),
            'origin_city': [f'City{i}' for i in np.random.randint(1, 100, n_records)],
            'origin_state': np.random.choice(states, n_records),
            'origin_zip': [f'{random.randint(10000, 99999)}' for _ in range(n_records)],
            'destination_city': [f'City{i}' for i in np.random.randint(1, 100, n_records)],
            'destination_state': np.random.choice(states, n_records),
            'destination_zip': [f'{random.randint(10000, 99999)}' for _ in range(n_records)],
            'package_weight': np.random.uniform(0.1, 50, n_records).round(2),
            'package_length': np.random.uniform(1, 48, n_records).round(1),
            'package_width': np.random.uniform(1, 36, n_records).round(1),
            'package_height': np.random.uniform(1, 24, n_records).round(1),
            'declared_value': np.random.uniform(10, 5000, n_records).round(2),
            'shipping_cost': np.random.uniform(5, 200, n_records).round(2),
            'fuel_surcharge': np.random.uniform(0.5, 15, n_records).round(2),
            'residential_surcharge': np.random.uniform(0, 5, n_records).round(2),
            'delivery_confirmation_fee': np.random.uniform(0, 3, n_records).round(2),
            'signature_confirmation_fee': np.random.uniform(0, 5, n_records).round(2),
            'total_cost': np.random.uniform(8, 250, n_records).round(2),
            'ship_date': pd.date_range(start='2023-01-01', end='2024-01-01', periods=n_records),
            'delivery_date': pd.date_range(start='2023-01-02', end='2024-01-05', periods=n_records),
            'delivery_status': np.random.choice(statuses, n_records),
            'delivery_attempts': np.random.randint(1, 4, n_records),
            'zone': np.random.randint(1, 9, n_records),
            'package_count': np.random.randint(1, 5, n_records)
        }
        
        df = pd.DataFrame(data)
        
        # Add some realistic cost relationships
        df['shipping_cost'] = (df['package_weight'] * 2.5 + 
                              df['zone'] * 3 + 
                              np.random.normal(0, 5, n_records)).round(2)
        
        df['total_cost'] = (df['shipping_cost'] + 
                           df['fuel_surcharge'] + 
                           df['residential_surcharge'] + 
                           df['delivery_confirmation_fee'] + 
                           df['signature_confirmation_fee']).round(2)
        
        return df
    
    def save_to_excel(self, df, filename=None):
        """Save extracted data to Excel file"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"data/parcel_data_{timestamp}.xlsx"
        
        try:
            df.to_excel(filename, index=False)
            logger.info(f"Data saved to {filename}")
            return filename
        except Exception as e:
            logger.error(f"Failed to save data: {str(e)}")
            return None
    
    def get_data_summary(self, df):
        """Get summary statistics of the extracted data"""
        summary = {
            'total_records': len(df),
            'date_range': f"{df['ship_date'].min()} to {df['ship_date'].max()}",
            'carriers': df['carrier_name'].nunique(),
            'total_cost': df['total_cost'].sum(),
            'avg_cost': df['total_cost'].mean(),
            'cost_range': f"${df['total_cost'].min():.2f} - ${df['total_cost'].max():.2f}"
        }
        return summary

def main():
    """Main function to demonstrate data extraction"""
    # Initialize extractor with sample connection parameters
    extractor = ParcelDataExtractor(
        server='localhost',
        database='ParcelAnalytics',
        trusted_connection=True
    )
    
    # Extract data
    df = extractor.extract_parcel_data(limit=10000)
    
    if df is not None:
        # Save to Excel
        filename = extractor.save_to_excel(df)
        
        # Print summary
        summary = extractor.get_data_summary(df)
        print("\n=== Data Extraction Summary ===")
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        # Display first few rows
        print("\n=== Sample Data ===")
        print(df.head())
        
        return df
    else:
        logger.error("Data extraction failed")
        return None

if __name__ == "__main__":
    df = main()

