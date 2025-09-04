from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

class TATAnalyzer:
    """Advanced TAT analysis with ML predictions"""
    
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.thresholds = {
            "stat": 30,  # 30 minutes for STAT orders
            "routine": 60,  # 60 minutes for routine
            "critical": 15  # 15 minutes for critical values
        }
    
    def calculate_tat(self, collected: datetime, resulted: datetime) -> float:
        """Calculate TAT in minutes"""
        return (resulted - collected).total_seconds() / 60
    
    def analyze_performance(self, data: pd.DataFrame) -> Dict:
        """Comprehensive TAT performance analysis"""
        results = {
            "mean_tat": data['tat'].mean(),
            "median_tat": data['tat'].median(),
            "90th_percentile": data['tat'].quantile(0.9),
            "compliance_rate": self.calculate_compliance(data),
            "outliers": self.detect_outliers(data),
            "trends": self.identify_trends(data)
        }
        return results
    
    def calculate_compliance(self, data: pd.DataFrame) -> float:
        """Calculate compliance rate based on thresholds"""
        compliant = 0
        for _, row in data.iterrows():
            threshold = self.thresholds.get(row['priority'], 60)
            if row['tat'] <= threshold:
                compliant += 1
        return (compliant / len(data)) * 100 if len(data) > 0 else 0
    
    def detect_outliers(self, data: pd.DataFrame) -> List[Dict]:
        """Identify TAT outliers requiring attention"""
        q1 = data['tat'].quantile(0.25)
        q3 = data['tat'].quantile(0.75)
        iqr = q3 - q1
        outliers = data[data['tat'] > q3 + 1.5 * iqr]
        return outliers.to_dict('records')
    
    def identify_trends(self, data: pd.DataFrame) -> Dict:
        """Identify TAT trends over time"""
        data['hour'] = pd.to_datetime(data['collected_time']).dt.hour
        hourly_avg = data.groupby('hour')['tat'].mean()
        return {
            "peak_hours": hourly_avg.nlargest(3).index.tolist(),
            "optimal_hours": hourly_avg.nsmallest(3).index.tolist()
        }
    
    def predict_tat(self, volume: int, hour: int, day_of_week: int, 
                   shift: str, test_type: str) -> float:
        """Predict TAT based on current conditions"""
        # Feature engineering
        features = [
            volume,
            hour,
            day_of_week,
            1 if shift == "second" else 0,
            1 if test_type == "stat" else 0
        ]
        
        # Make prediction
        features_scaled = self.scaler.transform([features])
        predicted_tat = self.model.predict(features_scaled)[0]
        
        return predicted_tat
