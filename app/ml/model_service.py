import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import KMeans
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import xgboost as xgb
import lightgbm as lgb
import joblib
import asyncio
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import redis
import json
import logging
from pathlib import Path
import pickle
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

class MLModelService:
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client
        self.models = {}
        self.model_metrics = {}
        self.scalers = {}
        self.pipelines = {}
        self.logger = logging.getLogger(__name__)
        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    async def train_model(self, model_name: str, X: pd.DataFrame, y: pd.Series, 
                          model_type: str = "rf", task_type: str = "regression", 
                          hyperparameter_tuning: bool = True) -> Dict:
        """Train advanced ML model with cross-validation and hyperparameter tuning"""
        try:
            # Data preprocessing
            X_processed, scaler = await self._preprocess_data(X)
            X_train, X_test, y_train, y_test = train_test_split(
                X_processed, y, test_size=0.2, random_state=42
            )
            
            # Model selection and configuration
            model, param_grid = self._get_model_config(model_type, task_type)
            
            if hyperparameter_tuning and param_grid:
                self.logger.info(f"Starting hyperparameter tuning for {model_name}")
                model = await self._hyperparameter_tuning(model, param_grid, X_train, y_train)
            
            # Create pipeline
            pipeline = Pipeline([
                ('scaler', scaler),
                ('model', model)
            ])
            
            # Train model
            await asyncio.get_event_loop().run_in_executor(
                self.executor, pipeline.fit, X_train, y_train
            )
            
            # Evaluate model
            metrics = await self._evaluate_model(pipeline, X_train, X_test, y_train, y_test, task_type)
            
            # Save model artifacts
            self.models[model_name] = model
            self.pipelines[model_name] = pipeline
            self.scalers[model_name] = scaler
            
            model_path = self.model_dir / f"{model_name}.pkl"
            pipeline_path = self.model_dir / f"{model_name}_pipeline.pkl"
            
            await asyncio.get_event_loop().run_in_executor(
                self.executor, joblib.dump, pipeline, pipeline_path
            )
            
            # Enhanced metrics
            enhanced_metrics = {
                **metrics,
                "model_type": model_type,
                "task_type": task_type,
                "trained_at": datetime.now().isoformat(),
                "features": list(X.columns),
                "samples": len(X),
                "test_samples": len(X_test),
                "hyperparameter_tuning": hyperparameter_tuning
            }
            
            self.model_metrics[model_name] = enhanced_metrics
            self.redis.set(f"model_metrics:{model_name}", json.dumps(enhanced_metrics), ex=86400)
            
            self.logger.info(f"Model {model_name} trained successfully")
            return enhanced_metrics
            
        except Exception as e:
            self.logger.error(f"Error training model {model_name}: {str(e)}")
            raise
    
    async def predict(self, model_name: str, X: pd.DataFrame, 
                     return_confidence: bool = False) -> Dict[str, Any]:
        """Make predictions with caching and confidence intervals"""
        try:
            # Create cache key based on data hash
            data_hash = str(hash(X.to_json()))
            cache_key = f"predictions:{model_name}:{data_hash}"
            
            # Check cache
            cached = self.redis.get(cache_key)
            if cached:
                return json.loads(cached)
            
            # Load pipeline if not in memory
            if model_name not in self.pipelines:
                pipeline_path = self.model_dir / f"{model_name}_pipeline.pkl"
                if pipeline_path.exists():
                    self.pipelines[model_name] = await asyncio.get_event_loop().run_in_executor(
                        self.executor, joblib.load, pipeline_path
                    )
                else:
                    raise FileNotFoundError(f"Model pipeline {model_name} not found")
            
            pipeline = self.pipelines[model_name]
            
            # Make predictions
            predictions = await asyncio.get_event_loop().run_in_executor(
                self.executor, pipeline.predict, X
            )
            
            result = {
                "predictions": predictions.tolist(),
                "model_name": model_name,
                "timestamp": datetime.now().isoformat(),
                "samples": len(X)
            }
            
            # Add confidence intervals if requested
            if return_confidence and hasattr(pipeline.named_steps['model'], 'predict_proba'):
                confidence = await asyncio.get_event_loop().run_in_executor(
                    self.executor, pipeline.predict_proba, X
                )
                result["confidence"] = confidence.tolist()
            elif return_confidence and hasattr(pipeline.named_steps['model'], 'decision_function'):
                confidence = await asyncio.get_event_loop().run_in_executor(
                    self.executor, pipeline.named_steps['model'].decision_function, X
                )
                result["confidence"] = confidence.tolist()
            
            # Cache results for 5 minutes
            self.redis.set(cache_key, json.dumps(result), ex=300)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error making predictions with model {model_name}: {str(e)}")
            raise
    
    async def get_feature_importance(self, model_name: str) -> Dict:
        """Get feature importance from trained model"""
        try:
            if model_name not in self.pipelines:
                pipeline_path = self.model_dir / f"{model_name}_pipeline.pkl"
                self.pipelines[model_name] = await asyncio.get_event_loop().run_in_executor(
                    self.executor, joblib.load, pipeline_path
                )
            
            pipeline = self.pipelines[model_name]
            model = pipeline.named_steps['model']
            
            features = self.model_metrics[model_name].get('features', [])
            
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                return {
                    "importance": dict(zip(features, importance.tolist())),
                    "type": "tree_based"
                }
            elif hasattr(model, 'coef_'):
                # For linear models
                coef = model.coef_
                if coef.ndim > 1:
                    coef = np.mean(np.abs(coef), axis=0)
                return {
                    "importance": dict(zip(features, coef.tolist())),
                    "type": "linear_coefficients"
                }
            
            return {"importance": {}, "type": "not_available"}
            
        except Exception as e:
            self.logger.error(f"Error getting feature importance for {model_name}: {str(e)}")
            return {"importance": {}, "error": str(e)}
    
    def _get_model_config(self, model_type: str, task_type: str) -> Tuple[Any, Dict]:
        """Get model and hyperparameter grid based on type"""
        if task_type == "regression":
            if model_type == "rf":
                model = RandomForestRegressor(random_state=42)
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            elif model_type == "gb":
                model = GradientBoostingRegressor(random_state=42)
                param_grid = {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            elif model_type == "xgb":
                model = xgb.XGBRegressor(random_state=42)
                param_grid = {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            elif model_type == "lgb":
                model = lgb.LGBMRegressor(random_state=42, verbose=-1)
                param_grid = {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            elif model_type == "neural":
                model = MLPRegressor(random_state=42, max_iter=1000)
                param_grid = {
                    'hidden_layer_sizes': [(100,), (100, 50), (200, 100)],
                    'alpha': [0.001, 0.01, 0.1]
                }
            else:
                model = RandomForestRegressor(random_state=42)
                param_grid = {}
        else:
            raise ValueError(f"Task type {task_type} not supported yet")
        
        return model, param_grid
    
    async def _preprocess_data(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
        """Preprocess data for training"""
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        return X_scaled, scaler
    
    async def _hyperparameter_tuning(self, model, param_grid: Dict, X_train, y_train):
        """Perform hyperparameter tuning"""
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='r2', n_jobs=-1
        )
        
        await asyncio.get_event_loop().run_in_executor(
            self.executor, grid_search.fit, X_train, y_train
        )
        
        return grid_search.best_estimator_
    
    async def _evaluate_model(self, pipeline, X_train, X_test, y_train, y_test, task_type: str) -> Dict:
        """Evaluate model performance"""
        # Training predictions
        y_train_pred = await asyncio.get_event_loop().run_in_executor(
            self.executor, pipeline.predict, X_train
        )
        
        # Test predictions
        y_test_pred = await asyncio.get_event_loop().run_in_executor(
            self.executor, pipeline.predict, X_test
        )
        
        if task_type == "regression":
            metrics = {
                "train_r2": r2_score(y_train, y_train_pred),
                "test_r2": r2_score(y_test, y_test_pred),
                "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
                "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
                "train_mae": np.mean(np.abs(y_train - y_train_pred)),
                "test_mae": np.mean(np.abs(y_test - y_test_pred))
            }
        else:
            raise ValueError(f"Task type {task_type} not implemented")
        
        return metrics
    
    async def train_lstm_model(self, model_name: str, X: pd.DataFrame, y: pd.Series, 
                              sequence_length: int = 10, epochs: int = 50) -> Dict:
        """Train LSTM model for time series prediction"""
        try:
            # Prepare sequences for LSTM
            X_seq, y_seq = self._create_sequences(X.values, y.values, sequence_length)
            
            # Split data
            train_size = int(len(X_seq) * 0.8)
            X_train, X_test = X_seq[:train_size], X_seq[train_size:]
            y_train, y_test = y_seq[:train_size], y_seq[train_size:]
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(sequence_length, X.shape[1])),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1)
            ])
            
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            # Train model
            history = model.fit(
                X_train, y_train,
                batch_size=32,
                epochs=epochs,
                validation_data=(X_test, y_test),
                verbose=0
            )
            
            # Evaluate
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            
            metrics = {
                "model_type": "lstm",
                "train_r2": r2_score(y_train, train_pred),
                "test_r2": r2_score(y_test, test_pred),
                "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
                "test_rmse": np.sqrt(mean_squared_error(y_test, test_pred)),
                "sequence_length": sequence_length,
                "epochs": epochs,
                "trained_at": datetime.now().isoformat()
            }
            
            # Save model
            model_path = self.model_dir / f"{model_name}_lstm.h5"
            model.save(model_path)
            
            self.model_metrics[model_name] = metrics
            self.redis.set(f"model_metrics:{model_name}", json.dumps(metrics), ex=86400)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error training LSTM model {model_name}: {str(e)}")
            raise
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        X_seq, y_seq = [], []
        for i in range(sequence_length, len(X)):
            X_seq.append(X[i-sequence_length:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)
    
    async def detect_anomalies(self, model_name: str, X: pd.DataFrame, contamination: float = 0.1) -> Dict:
        """Detect anomalies using Isolation Forest"""
        try:
            # Train anomaly detection model
            model = IsolationForest(contamination=contamination, random_state=42)
            
            # Preprocess data
            X_processed, scaler = await self._preprocess_data(X)
            
            # Fit model
            await asyncio.get_event_loop().run_in_executor(
                self.executor, model.fit, X_processed
            )
            
            # Predict anomalies
            anomaly_scores = await asyncio.get_event_loop().run_in_executor(
                self.executor, model.decision_function, X_processed
            )
            
            predictions = await asyncio.get_event_loop().run_in_executor(
                self.executor, model.predict, X_processed
            )
            
            # Save model
            model_path = self.model_dir / f"{model_name}_anomaly.pkl"
            await asyncio.get_event_loop().run_in_executor(
                self.executor, joblib.dump, model, model_path
            )
            
            anomalies = X[predictions == -1]
            
            result = {
                "anomaly_count": len(anomalies),
                "anomaly_percentage": len(anomalies) / len(X) * 100,
                "anomaly_scores": anomaly_scores.tolist(),
                "anomaly_predictions": predictions.tolist(),
                "contamination": contamination,
                "timestamp": datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error detecting anomalies: {str(e)}")
            raise
    
    async def get_model_status(self) -> Dict:
        """Get status of all trained models"""
        status = {
            "total_models": len(self.model_metrics),
            "models": {},
            "system_info": {
                "redis_connected": self.redis.ping(),
                "model_directory": str(self.model_dir),
                "executor_threads": self.executor._max_workers
            }
        }
        
        for name, metrics in self.model_metrics.items():
            model_path = self.model_dir / f"{name}_pipeline.pkl"
            status["models"][name] = {
                **metrics,
                "model_file_exists": model_path.exists(),
                "in_memory": name in self.pipelines
            }
        
        return status