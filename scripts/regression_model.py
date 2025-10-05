"""
Parcel Cost Variance Regression Modeling
Uses scikit-learn to model cost variance and predict shipping costs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

class ParcelCostPredictor:
    def __init__(self, df):
        """
        Initialize cost predictor with parcel data
        
        Args:
            df (pandas.DataFrame): Parcel shipment data
        """
        self.df = df.copy()
        self.models = {}
        self.results = {}
        self.feature_importance = {}
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data for machine learning"""
        print("Preparing data for regression modeling...")
        
        # Convert date columns
        self.df['ship_date'] = pd.to_datetime(self.df['ship_date'])
        self.df['delivery_date'] = pd.to_datetime(self.df['delivery_date'])
        
        # Create additional features
        self.df['delivery_time_days'] = (self.df['delivery_date'] - self.df['ship_date']).dt.days
        self.df['volume'] = self.df['package_length'] * self.df['package_width'] * self.df['package_height']
        self.df['density'] = self.df['package_weight'] / (self.df['volume'] + 1e-6)  # Avoid division by zero
        self.df['dimensional_weight'] = self.df['volume'] / 139  # Standard dimensional weight divisor
        
        # Create categorical features
        self.df['weight_class'] = pd.cut(self.df['package_weight'], 
                                       bins=[0, 1, 5, 20, 50, float('inf')], 
                                       labels=['<1lb', '1-5lb', '5-20lb', '20-50lb', '>50lb'])
        
        # Create region features
        region_mapping = {
            'CA': 'West', 'OR': 'West', 'WA': 'West', 'NV': 'West', 'AZ': 'West',
            'TX': 'South', 'FL': 'South', 'GA': 'South', 'NC': 'South',
            'NY': 'Northeast', 'PA': 'Northeast', 'NJ': 'Northeast',
            'IL': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest', 'WI': 'Midwest'
        }
        
        self.df['origin_region'] = self.df['origin_state'].map(region_mapping)
        self.df['destination_region'] = self.df['destination_state'].map(region_mapping)
        
        # Handle missing values
        self.df = self.df.fillna({
            'origin_region': 'Unknown',
            'destination_region': 'Unknown',
            'delivery_time_days': self.df['delivery_time_days'].median()
        })
        
        print(f"Data prepared: {len(self.df)} records")
    
    def select_features(self):
        """Select and prepare features for modeling"""
        # Numerical features
        numerical_features = [
            'package_weight', 'package_length', 'package_width', 'package_height',
            'declared_value', 'zone', 'delivery_time_days', 'volume', 'density',
            'dimensional_weight'
        ]
        
        # Categorical features
        categorical_features = [
            'carrier_name', 'service_type', 'origin_region', 'destination_region',
            'weight_class'
        ]
        
        # Target variable
        target = 'total_cost'
        
        # Prepare feature matrix
        X_numerical = self.df[numerical_features].copy()
        X_categorical = self.df[categorical_features].copy()
        
        # Encode categorical variables
        self.label_encoders = {}
        for feature in categorical_features:
            le = LabelEncoder()
            X_categorical[feature] = le.fit_transform(X_categorical[feature].astype(str))
            self.label_encoders[feature] = le
        
        # Combine features
        X = pd.concat([X_numerical, X_categorical], axis=1)
        y = self.df[target].copy()
        
        # Remove outliers using IQR method
        Q1 = y.quantile(0.25)
        Q3 = y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        mask = (y >= lower_bound) & (y <= upper_bound)
        X = X[mask]
        y = y[mask]
        
        print(f"Features selected: {X.shape[1]} features")
        print(f"Outliers removed: {len(self.df) - len(X)} records")
        
        return X, y, numerical_features, categorical_features
    
    def train_models(self, X, y):
        """Train multiple regression models"""
        print("\nTraining regression models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale numerical features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scaler = scaler
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        # Train and evaluate models
        for name, model in models.items():
            print(f"Training {name}...")
            
            if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                # Use scaled features for linear models
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                # Use original features for tree-based models
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Cross-validation
            if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
            else:
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            
            # Store results
            self.models[name] = model
            self.results[name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'CV_R2_Mean': cv_scores.mean(),
                'CV_R2_Std': cv_scores.std(),
                'y_test': y_test,
                'y_pred': y_pred
            }
            
            print(f"{name} - R²: {r2:.4f}, RMSE: ${rmse:.2f}, MAE: ${mae:.2f}")
    
    def hyperparameter_tuning(self, X, y):
        """Perform hyperparameter tuning for best models"""
        print("\nPerforming hyperparameter tuning...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Ridge Regression tuning
        ridge_params = {'alpha': [0.1, 1.0, 10.0, 100.0]}
        ridge_grid = GridSearchCV(Ridge(), ridge_params, cv=5, scoring='r2')
        ridge_grid.fit(self.scaler.fit_transform(X_train), y_train)
        
        # Random Forest tuning
        rf_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10]
        }
        rf_grid = GridSearchCV(RandomForestRegressor(random_state=42), rf_params, cv=5, scoring='r2')
        rf_grid.fit(X_train, y_train)
        
        # Update models with best parameters
        self.models['Ridge Regression (Tuned)'] = ridge_grid.best_estimator_
        self.models['Random Forest (Tuned)'] = rf_grid.best_estimator_
        
        print(f"Best Ridge alpha: {ridge_grid.best_params_['alpha']}")
        print(f"Best Random Forest params: {rf_grid.best_params_}")
        
        return ridge_grid.best_estimator_, rf_grid.best_estimator_
    
    def analyze_feature_importance(self, X):
        """Analyze feature importance for tree-based models"""
        print("\nAnalyzing feature importance...")
        
        feature_names = X.columns.tolist()
        
        # Random Forest feature importance
        rf_model = self.models['Random Forest']
        rf_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Gradient Boosting feature importance
        gb_model = self.models['Gradient Boosting']
        gb_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': gb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance['Random Forest'] = rf_importance
        self.feature_importance['Gradient Boosting'] = gb_importance
        
        print("Top 10 Most Important Features (Random Forest):")
        print(rf_importance.head(10))
        
        print("\nTop 10 Most Important Features (Gradient Boosting):")
        print(gb_importance.head(10))
        
        return rf_importance, gb_importance
    
    def plot_model_performance(self):
        """Plot model performance comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Regression Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # Model comparison metrics
        model_names = list(self.results.keys())
        r2_scores = [self.results[name]['R2'] for name in model_names]
        rmse_scores = [self.results[name]['RMSE'] for name in model_names]
        mae_scores = [self.results[name]['MAE'] for name in model_names]
        
        # R² scores comparison
        bars = axes[0, 0].bar(model_names, r2_scores, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Model R² Scores Comparison')
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, score in zip(bars, r2_scores):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # RMSE comparison
        bars = axes[0, 1].bar(model_names, rmse_scores, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Model RMSE Comparison')
        axes[0, 1].set_ylabel('RMSE ($)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        for bar, score in zip(bars, rmse_scores):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'${score:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # MAE comparison
        bars = axes[1, 0].bar(model_names, mae_scores, color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Model MAE Comparison')
        axes[1, 0].set_ylabel('MAE ($)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        for bar, score in zip(bars, mae_scores):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'${score:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Best model predictions vs actual
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['R2'])
        y_test = self.results[best_model_name]['y_test']
        y_pred = self.results[best_model_name]['y_pred']
        
        axes[1, 1].scatter(y_test, y_pred, alpha=0.6, color='purple')
        axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                       'r--', linewidth=2)
        axes[1, 1].set_title(f'Predictions vs Actual - {best_model_name}')
        axes[1, 1].set_xlabel('Actual Cost ($)')
        axes[1, 1].set_ylabel('Predicted Cost ($)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add R² score to plot
        r2 = self.results[best_model_name]['R2']
        axes[1, 1].text(0.05, 0.95, f'R² = {r2:.3f}', transform=axes[1, 1].transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('reports/model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self):
        """Plot feature importance analysis"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold')
        
        # Random Forest feature importance
        rf_importance = self.feature_importance['Random Forest'].head(15)
        bars = axes[0].barh(rf_importance['feature'], rf_importance['importance'], 
                           color='steelblue', alpha=0.7)
        axes[0].set_title('Random Forest Feature Importance')
        axes[0].set_xlabel('Importance Score')
        axes[0].grid(True, alpha=0.3)
        
        # Gradient Boosting feature importance
        gb_importance = self.feature_importance['Gradient Boosting'].head(15)
        bars = axes[1].barh(gb_importance['feature'], gb_importance['importance'], 
                           color='orange', alpha=0.7)
        axes[1].set_title('Gradient Boosting Feature Importance')
        axes[1].set_xlabel('Importance Score')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('reports/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def cost_variance_analysis(self):
        """Analyze cost variance and identify optimization opportunities"""
        print("\n=== COST VARIANCE ANALYSIS ===")
        
        # Get best model predictions
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['R2'])
        best_model = self.models[best_model_name]
        
        # Prepare data for prediction
        X, y, _, _ = self.select_features()
        
        if best_model_name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
            X_scaled = self.scaler.transform(X)
            predictions = best_model.predict(X_scaled)
        else:
            predictions = best_model.predict(X)
        
        # Calculate residuals (actual - predicted)
        residuals = y - predictions
        
        # Identify high-variance shipments
        residual_std = residuals.std()
        high_variance_threshold = 2 * residual_std
        
        high_variance_mask = abs(residuals) > high_variance_threshold
        high_variance_shipments = self.df.loc[high_variance_mask].copy()
        high_variance_shipments['residual'] = residuals[high_variance_mask]
        high_variance_shipments['predicted_cost'] = predictions[high_variance_mask]
        
        # Analyze high-variance patterns
        print(f"High variance shipments identified: {len(high_variance_shipments)}")
        print(f"Percentage of total: {len(high_variance_shipments) / len(self.df) * 100:.1f}%")
        
        if len(high_variance_shipments) > 0:
            print("\nHigh Variance Shipment Analysis:")
            print(f"Average actual cost: ${high_variance_shipments['total_cost'].mean():.2f}")
            print(f"Average predicted cost: ${high_variance_shipments['predicted_cost'].mean():.2f}")
            print(f"Average residual: ${high_variance_shipments['residual'].mean():.2f}")
            
            # Top carriers with high variance
            carrier_variance = high_variance_shipments.groupby('carrier_name').agg({
                'residual': ['count', 'mean', 'std']
            }).round(2)
            carrier_variance.columns = ['Count', 'Avg_Residual', 'Std_Residual']
            carrier_variance = carrier_variance.sort_values('Avg_Residual', ascending=False)
            
            print("\nCarriers with High Cost Variance:")
            print(carrier_variance.head())
            
            # Top service types with high variance
            service_variance = high_variance_shipments.groupby('service_type').agg({
                'residual': ['count', 'mean']
            }).round(2)
            service_variance.columns = ['Count', 'Avg_Residual']
            service_variance = service_variance.sort_values('Avg_Residual', ascending=False)
            
            print("\nService Types with High Cost Variance:")
            print(service_variance.head())
        
        # Cost optimization recommendations
        print("\n=== COST OPTIMIZATION RECOMMENDATIONS ===")
        
        # Calculate potential savings
        potential_savings = high_variance_shipments['residual'].sum()
        print(f"Potential savings from variance reduction: ${potential_savings:,.2f}")
        
        # Model accuracy insights
        best_r2 = self.results[best_model_name]['R2']
        print(f"Model explains {best_r2:.1%} of cost variance")
        
        if best_r2 < 0.8:
            print("Recommendation: Model accuracy could be improved with additional features")
        
        # Feature importance insights
        rf_top_features = self.feature_importance['Random Forest'].head(5)
        print("\nTop cost drivers identified:")
        for idx, row in rf_top_features.iterrows():
            print(f"• {row['feature']}: {row['importance']:.3f}")
        
        return high_variance_shipments, residuals
    
    def export_model_results(self):
        """Export model results and predictions"""
        print("\nExporting model results...")
        
        # Prepare comprehensive results
        X, y, numerical_features, categorical_features = self.select_features()
        
        # Get predictions from best model
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['R2'])
        best_model = self.models[best_model_name]
        
        if best_model_name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
            X_scaled = self.scaler.transform(X)
            predictions = best_model.predict(X_scaled)
        else:
            predictions = best_model.predict(X)
        
        # Create results dataframe
        results_df = self.df.loc[X.index].copy()
        results_df['predicted_cost'] = predictions
        results_df['residual'] = y - predictions
        results_df['residual_percentage'] = (results_df['residual'] / results_df['total_cost']) * 100
        
        # Add feature importance
        feature_importance_df = self.feature_importance['Random Forest'].copy()
        
        # Export to Excel
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"reports/regression_results_{timestamp}.xlsx"
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Model performance summary
            performance_summary = pd.DataFrame([
                {
                    'Model': name,
                    'R2_Score': results['R2'],
                    'RMSE': results['RMSE'],
                    'MAE': results['MAE'],
                    'CV_R2_Mean': results['CV_R2_Mean'],
                    'CV_R2_Std': results['CV_R2_Std']
                }
                for name, results in self.results.items()
            ])
            performance_summary.to_excel(writer, sheet_name='Model_Performance', index=False)
            
            # Predictions and residuals
            results_df.to_excel(writer, sheet_name='Predictions_Residuals', index=False)
            
            # Feature importance
            feature_importance_df.to_excel(writer, sheet_name='Feature_Importance', index=False)
            
            # High variance analysis
            high_variance_shipments, _ = self.cost_variance_analysis()
            if len(high_variance_shipments) > 0:
                high_variance_shipments.to_excel(writer, sheet_name='High_Variance_Shipments', index=False)
        
        print(f"Model results exported to: {filename}")
        return filename

def main():
    """Main function to run regression modeling"""
    # Load sample data
    from data_extraction import ParcelDataExtractor
    
    # Generate sample data for demonstration
    extractor = ParcelDataExtractor('localhost', 'ParcelAnalytics')
    df = extractor.extract_parcel_data(limit=10000)
    
    if df is not None:
        # Initialize predictor
        predictor = ParcelCostPredictor(df)
        
        # Select features
        X, y, numerical_features, categorical_features = predictor.select_features()
        
        # Train models
        predictor.train_models(X, y)
        
        # Hyperparameter tuning
        predictor.hyperparameter_tuning(X, y)
        
        # Analyze feature importance
        predictor.analyze_feature_importance(X)
        
        # Generate visualizations
        predictor.plot_model_performance()
        predictor.plot_feature_importance()
        
        # Cost variance analysis
        predictor.cost_variance_analysis()
        
        # Export results
        predictor.export_model_results()
        
        return predictor
    else:
        print("Failed to load data for modeling")
        return None

if __name__ == "__main__":
    predictor = main()

