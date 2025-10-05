# Parcel Data Analytics for Cost Optimization

## Project Overview
This project analyzes parcel shipment data to identify cost inefficiencies by carrier, region, and weight class. The analysis includes exploratory data analysis (EDA), trend visualization, regression modeling, and Power BI dashboard creation.

## Technologies Used
- **Python**: Pandas, NumPy, Matplotlib, Scikit-learn
- **Database**: SQL Server
- **Visualization**: Power BI
- **Data Processing**: Excel

## Project Structure
```
├── data/                          # Data files and exports
├── notebooks/                     # Jupyter notebooks for analysis
├── scripts/                       # Python scripts
│   ├── data_extraction.py        # SQL Server data extraction
│   ├── eda_analysis.py           # Exploratory data analysis
│   ├── visualization.py          # Matplotlib visualizations
│   └── regression_model.py       # Cost variance modeling
├── powerbi/                      # Power BI dashboard files
├── reports/                      # Analysis reports and summaries
└── requirements.txt              # Python dependencies
```

## Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Configure SQL Server connection in `scripts/data_extraction.py`
3. Run analysis scripts in order
4. Open Power BI dashboard for interactive visualization

## Key Deliverables
- Cost inefficiency analysis by carrier, region, and weight class
- Regression model for cost variance prediction
- Interactive Power BI dashboard
- Executive summary with cost reduction recommendations

