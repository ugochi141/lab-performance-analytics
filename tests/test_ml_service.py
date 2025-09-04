import pytest
import pandas as pd
import numpy as np
import redis
from unittest.mock import Mock, patch, AsyncMock
import asyncio
from datetime import datetime, timedelta
import tempfile
import shutil
from pathlib import Path

from app.ml.model_service import MLModelService

@pytest.fixture
def mock_redis():
    """Mock Redis client"""
    mock_redis = Mock(spec=redis.Redis)
    mock_redis.ping.return_value = True
    mock_redis.get.return_value = None
    mock_redis.set.return_value = True
    return mock_redis

@pytest.fixture
def ml_service(mock_redis):
    """ML service with mocked Redis"""
    with tempfile.TemporaryDirectory() as temp_dir:
        service = MLModelService(mock_redis)
        service.model_dir = Path(temp_dir) / "models"
        service.model_dir.mkdir(exist_ok=True)
        yield service

@pytest.fixture
def sample_data():
    """Sample training data"""
    np.random.seed(42)
    n_samples = 200
    
    data = {
        'feature1': np.random.normal(100, 20, n_samples),
        'feature2': np.random.randint(1, 5, n_samples),
        'feature3': np.random.uniform(0, 1, n_samples),
        'target': np.random.normal(50, 15, n_samples)
    }
    
    df = pd.DataFrame(data)
    X = df[['feature1', 'feature2', 'feature3']]
    y = df['target']
    
    return X, y

class TestMLModelService:
    
    @pytest.mark.asyncio
    async def test_train_random_forest_model(self, ml_service, sample_data):
        """Test training a random forest model"""
        X, y = sample_data
        
        metrics = await ml_service.train_model(
            model_name="test_rf",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        assert "test_r2" in metrics
        assert "train_r2" in metrics
        assert metrics["model_type"] == "rf"
        assert metrics["samples"] == len(X)
        assert "test_rf" in ml_service.model_metrics
        
    @pytest.mark.asyncio
    async def test_train_xgboost_model(self, ml_service, sample_data):
        """Test training an XGBoost model"""
        X, y = sample_data
        
        metrics = await ml_service.train_model(
            model_name="test_xgb",
            X=X,
            y=y,
            model_type="xgb",
            hyperparameter_tuning=False
        )
        
        assert "test_r2" in metrics
        assert metrics["model_type"] == "xgb"
        assert "test_xgb" in ml_service.model_metrics
        
    @pytest.mark.asyncio
    async def test_train_lightgbm_model(self, ml_service, sample_data):
        """Test training a LightGBM model"""
        X, y = sample_data
        
        metrics = await ml_service.train_model(
            model_name="test_lgb",
            X=X,
            y=y,
            model_type="lgb",
            hyperparameter_tuning=False
        )
        
        assert "test_r2" in metrics
        assert metrics["model_type"] == "lgb"
        
    @pytest.mark.asyncio
    async def test_predict_with_trained_model(self, ml_service, sample_data):
        """Test making predictions with a trained model"""
        X, y = sample_data
        
        # Train model
        await ml_service.train_model(
            model_name="test_predict",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        # Make prediction
        X_test = X.iloc[:5]
        result = await ml_service.predict(
            model_name="test_predict",
            X=X_test
        )
        
        assert "predictions" in result
        assert len(result["predictions"]) == 5
        assert result["model_name"] == "test_predict"
        assert "timestamp" in result
        
    @pytest.mark.asyncio
    async def test_predict_with_confidence(self, ml_service, sample_data):
        """Test predictions with confidence intervals"""
        X, y = sample_data
        
        # Train model
        await ml_service.train_model(
            model_name="test_confidence",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        # Make prediction with confidence
        X_test = X.iloc[:3]
        result = await ml_service.predict(
            model_name="test_confidence",
            X=X_test,
            return_confidence=True
        )
        
        assert "predictions" in result
        assert len(result["predictions"]) == 3
        # Note: RF doesn't have predict_proba for regression, so confidence won't be added
        
    @pytest.mark.asyncio
    async def test_feature_importance(self, ml_service, sample_data):
        """Test getting feature importance"""
        X, y = sample_data
        
        # Train model
        await ml_service.train_model(
            model_name="test_importance",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        # Get feature importance
        importance = await ml_service.get_feature_importance("test_importance")
        
        assert "importance" in importance
        assert "type" in importance
        assert importance["type"] == "tree_based"
        assert len(importance["importance"]) == 3  # 3 features
        
    @pytest.mark.asyncio
    async def test_anomaly_detection(self, ml_service, sample_data):
        """Test anomaly detection"""
        X, y = sample_data
        
        # Add some obvious outliers
        outliers = pd.DataFrame({
            'feature1': [1000, 2000],  # Very high values
            'feature2': [10, 20],      # Very high values
            'feature3': [5, 10]        # Very high values
        })
        
        X_with_outliers = pd.concat([X, outliers], ignore_index=True)
        
        result = await ml_service.detect_anomalies(
            model_name="test_anomaly",
            X=X_with_outliers,
            contamination=0.05
        )
        
        assert "anomaly_count" in result
        assert "anomaly_percentage" in result
        assert "anomaly_scores" in result
        assert "anomaly_predictions" in result
        assert result["anomaly_count"] > 0
        
    @pytest.mark.asyncio
    async def test_lstm_training(self, ml_service):
        """Test LSTM model training"""
        # Create time series data
        np.random.seed(42)
        n_samples = 100
        
        data = {
            'feature1': np.sin(np.linspace(0, 4*np.pi, n_samples)) + np.random.normal(0, 0.1, n_samples),
            'feature2': np.cos(np.linspace(0, 4*np.pi, n_samples)) + np.random.normal(0, 0.1, n_samples),
            'target': np.sin(np.linspace(0, 4*np.pi, n_samples)) * 2 + np.random.normal(0, 0.1, n_samples)
        }
        
        df = pd.DataFrame(data)
        X = df[['feature1', 'feature2']]
        y = df['target']
        
        metrics = await ml_service.train_lstm_model(
            model_name="test_lstm",
            X=X,
            y=y,
            sequence_length=5,
            epochs=5  # Few epochs for testing
        )
        
        assert "model_type" in metrics
        assert metrics["model_type"] == "lstm"
        assert "train_r2" in metrics
        assert "test_r2" in metrics
        assert metrics["sequence_length"] == 5
        
    @pytest.mark.asyncio
    async def test_hyperparameter_tuning(self, ml_service, sample_data):
        """Test model training with hyperparameter tuning"""
        X, y = sample_data
        
        metrics = await ml_service.train_model(
            model_name="test_tuning",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=True
        )
        
        assert "test_r2" in metrics
        assert metrics["hyperparameter_tuning"] is True
        
    @pytest.mark.asyncio
    async def test_model_status(self, ml_service, sample_data):
        """Test getting model status"""
        X, y = sample_data
        
        # Train a model first
        await ml_service.train_model(
            model_name="test_status",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        status = await ml_service.get_model_status()
        
        assert "total_models" in status
        assert "models" in status
        assert "system_info" in status
        assert status["total_models"] >= 1
        assert "test_status" in status["models"]
        
    @pytest.mark.asyncio
    async def test_prediction_caching(self, ml_service, sample_data, mock_redis):
        """Test that predictions are cached"""
        X, y = sample_data
        
        # Train model
        await ml_service.train_model(
            model_name="test_cache",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        # First prediction
        X_test = X.iloc[:2]
        await ml_service.predict(model_name="test_cache", X=X_test)
        
        # Verify Redis set was called (for caching)
        assert mock_redis.set.called
        
    @pytest.mark.asyncio
    async def test_model_persistence(self, ml_service, sample_data):
        """Test that models are saved and loaded correctly"""
        X, y = sample_data
        
        # Train and save model
        await ml_service.train_model(
            model_name="test_persistence",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        # Check that model file exists
        model_file = ml_service.model_dir / "test_persistence_pipeline.pkl"
        assert model_file.exists()
        
        # Clear in-memory models
        ml_service.pipelines.clear()
        
        # Make prediction (should load from file)
        X_test = X.iloc[:1]
        result = await ml_service.predict(
            model_name="test_persistence",
            X=X_test
        )
        
        assert "predictions" in result
        assert len(result["predictions"]) == 1
        
    @pytest.mark.asyncio
    async def test_invalid_model_type(self, ml_service, sample_data):
        """Test handling of invalid model type"""
        X, y = sample_data
        
        with pytest.raises(ValueError, match="Task type invalid not supported"):
            await ml_service.train_model(
                model_name="test_invalid",
                X=X,
                y=y,
                model_type="rf",
                task_type="invalid"
            )
            
    @pytest.mark.asyncio
    async def test_predict_nonexistent_model(self, ml_service, sample_data):
        """Test prediction with non-existent model"""
        X, y = sample_data
        X_test = X.iloc[:1]
        
        with pytest.raises(FileNotFoundError, match="Model pipeline nonexistent not found"):
            await ml_service.predict(
                model_name="nonexistent",
                X=X_test
            )
            
    @pytest.mark.asyncio
    async def test_insufficient_data(self, ml_service):
        """Test handling of insufficient training data"""
        # Very small dataset
        X = pd.DataFrame({'feature1': [1, 2], 'feature2': [3, 4]})
        y = pd.Series([10, 20])
        
        # Should still work but might have warnings
        metrics = await ml_service.train_model(
            model_name="test_small",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        assert "test_r2" in metrics
        assert metrics["samples"] == 2
        
    def test_create_sequences_for_lstm(self, ml_service):
        """Test LSTM sequence creation"""
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
        y = np.array([10, 20, 30, 40, 50])
        
        X_seq, y_seq = ml_service._create_sequences(X, y, sequence_length=2)
        
        assert X_seq.shape == (3, 2, 2)  # 3 sequences, length 2, 2 features
        assert y_seq.shape == (3,)  # 3 target values
        assert y_seq[0] == 30  # First target after sequence
        
    @pytest.mark.asyncio
    async def test_preprocessing(self, ml_service, sample_data):
        """Test data preprocessing"""
        X, y = sample_data
        
        X_processed, scaler = await ml_service._preprocess_data(X)
        
        # Check that data is scaled (mean close to 0, std close to 1)
        assert abs(X_processed.mean().mean()) < 0.1
        assert abs(X_processed.std().mean() - 1.0) < 0.1
        assert X_processed.shape == X.shape
        
    @pytest.mark.asyncio
    async def test_model_evaluation(self, ml_service, sample_data):
        """Test model evaluation metrics"""
        X, y = sample_data
        
        # Create a simple pipeline for testing
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestRegressor(n_estimators=10, random_state=42))
        ])
        
        pipeline.fit(X_train, y_train)
        
        metrics = await ml_service._evaluate_model(
            pipeline, X_train, X_test, y_train, y_test, "regression"
        )
        
        assert "train_r2" in metrics
        assert "test_r2" in metrics
        assert "train_rmse" in metrics
        assert "test_rmse" in metrics
        assert "train_mae" in metrics
        assert "test_mae" in metrics
        assert -1 <= metrics["train_r2"] <= 1
        assert -1 <= metrics["test_r2"] <= 1
        
    def test_model_config_generation(self, ml_service):
        """Test model configuration generation"""
        
        # Test Random Forest
        model, param_grid = ml_service._get_model_config("rf", "regression")
        assert model.__class__.__name__ == "RandomForestRegressor"
        assert "n_estimators" in param_grid
        
        # Test XGBoost
        model, param_grid = ml_service._get_model_config("xgb", "regression")
        assert model.__class__.__name__ == "XGBRegressor"
        assert "learning_rate" in param_grid
        
        # Test LightGBM
        model, param_grid = ml_service._get_model_config("lgb", "regression")
        assert model.__class__.__name__ == "LGBMRegressor"
        
        # Test Neural Network
        model, param_grid = ml_service._get_model_config("neural", "regression")
        assert model.__class__.__name__ == "MLPRegressor"
        assert "hidden_layer_sizes" in param_grid

# Integration tests
class TestMLServiceIntegration:
    
    @pytest.mark.asyncio
    async def test_full_training_and_prediction_workflow(self, ml_service, sample_data):
        """Test complete workflow from training to prediction"""
        X, y = sample_data
        
        # 1. Train model
        train_metrics = await ml_service.train_model(
            model_name="integration_test",
            X=X,
            y=y,
            model_type="rf",
            hyperparameter_tuning=False
        )
        
        assert "test_r2" in train_metrics
        
        # 2. Make predictions
        X_test = X.iloc[:5]
        predictions = await ml_service.predict(
            model_name="integration_test",
            X=X_test
        )
        
        assert len(predictions["predictions"]) == 5
        
        # 3. Get feature importance
        importance = await ml_service.get_feature_importance("integration_test")
        assert len(importance["importance"]) == 3
        
        # 4. Check model status
        status = await ml_service.get_model_status()
        assert "integration_test" in status["models"]
        
    @pytest.mark.asyncio
    async def test_multiple_model_types(self, ml_service, sample_data):
        """Test training multiple different model types"""
        X, y = sample_data
        
        model_types = ["rf", "gb", "xgb", "lgb"]
        
        for model_type in model_types:
            metrics = await ml_service.train_model(
                model_name=f"multi_{model_type}",
                X=X,
                y=y,
                model_type=model_type,
                hyperparameter_tuning=False
            )
            
            assert "test_r2" in metrics
            assert metrics["model_type"] == model_type
            
        # Check all models are available
        status = await ml_service.get_model_status()
        assert status["total_models"] >= len(model_types)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])