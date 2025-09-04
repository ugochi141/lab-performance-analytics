from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

class TATMonitor:
    def __init__(self):
        self.target_tat = {"routine": 60, "stat": 30, "critical": 15}
    
    def calculate_tat(self, collect_time, result_time):
        """Calculate turnaround time in minutes"""
        return (result_time - collect_time).total_seconds() / 60
    
    def predict_tat(self, volume, shift, day_of_week):
        """Predict TAT based on volume and other factors"""
        # ML model would go here
        base_tat = 45
        volume_factor = volume * 0.01
        shift_factor = 10 if shift == "second" else 0
        return base_tat + volume_factor + shift_factor
    
    def alert_threshold_breach(self, current_tat, test_type):
        """Generate alert if TAT exceeds threshold"""
        if current_tat > self.target_tat.get(test_type, 60):
            return {
                "alert": "TAT_BREACH",
                "severity": "HIGH",
                "message": f"TAT {current_tat} exceeds target {self.target_tat[test_type]}"
            }
        return None
