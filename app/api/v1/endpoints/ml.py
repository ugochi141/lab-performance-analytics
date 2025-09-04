from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import redis
from ....ml.model_service import MLModelService
from ....models.lab_models import LabOrder, TATAnalytics, Department, TestType
from ....database import get_db
from ....utils.monitoring import track_performance
from ....core.config import get_redis_client
from pydantic import BaseModel
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ml", tags=["Machine Learning"])

# Pydantic models for request/response
class ModelTrainingRequest(BaseModel):
    model_name: str
    features: List[str]
    target: str
    model_type: str = "rf"
    task_type: str = "regression"
    hyperparameter_tuning: bool = True
    filters: Optional[Dict] = None

class PredictionRequest(BaseModel):
    model_name: str
    features: Dict[str, Any]
    return_confidence: bool = False

class AnomalyDetectionRequest(BaseModel):
    model_name: str
    features: List[str]
    contamination: float = 0.1
    filters: Optional[Dict] = None

class LSTMTrainingRequest(BaseModel):
    model_name: str
    features: List[str]
    target: str
    sequence_length: int = 10
    epochs: int = 50
    filters: Optional[Dict] = None

def get_ml_service() -> MLModelService:
    """Get ML service instance"""
    redis_client = get_redis_client()
    return MLModelService(redis_client)

@router.post("/train", response_model=Dict)
@track_performance
async def train_model(
    request: ModelTrainingRequest,
    db: Session = Depends(get_db),
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Train a new machine learning model"""
    try:
        # Build query to get training data
        query = db.query(LabOrder).join(TATAnalytics)
        
        if request.filters:
            if "department_id" in request.filters:
                query = query.filter(LabOrder.department_id == request.filters["department_id"])
            if "date_from" in request.filters:
                query = query.filter(LabOrder.order_datetime >= request.filters["date_from"])
            if "date_to" in request.filters:
                query = query.filter(LabOrder.order_datetime <= request.filters["date_to"])
        
        # Get data for last 6 months by default
        if not request.filters or "date_from" not in request.filters:
            six_months_ago = datetime.utcnow() - timedelta(days=180)
            query = query.filter(LabOrder.order_datetime >= six_months_ago)
        
        results = query.all()
        
        if len(results) < 100:
            raise HTTPException(status_code=400, detail="Insufficient data for training (minimum 100 samples)")
        
        # Convert to DataFrame
        data_dict = {}
        for order in results:
            data_dict.setdefault('order_id', []).append(order.order_id)
            data_dict.setdefault('department_id', []).append(order.department_id)
            data_dict.setdefault('priority', []).append(order.priority.value)
            data_dict.setdefault('hour_of_day', []).append(order.order_datetime.hour)
            data_dict.setdefault('day_of_week', []).append(order.order_datetime.weekday())
            data_dict.setdefault('total_tat_minutes', []).append(order.total_tat_minutes or 0)
            
            # Add TAT analytics if available
            if order.tat_analytics:
                analytics = order.tat_analytics[0]  # Get first analytics record
                data_dict.setdefault('pre_analytical_minutes', []).append(analytics.pre_analytical_minutes or 0)
                data_dict.setdefault('analytical_minutes', []).append(analytics.analytical_minutes or 0)
                data_dict.setdefault('tat_percentage', []).append(analytics.tat_percentage or 100)
            else:
                data_dict.setdefault('pre_analytical_minutes', []).append(0)
                data_dict.setdefault('analytical_minutes', []).append(0)
                data_dict.setdefault('tat_percentage', []).append(100)
        
        df = pd.DataFrame(data_dict)
        
        # Prepare features and target
        available_features = [f for f in request.features if f in df.columns]
        if len(available_features) != len(request.features):
            missing = set(request.features) - set(available_features)
            logger.warning(f"Missing features: {missing}")
        
        if request.target not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{request.target}' not found")
        
        X = df[available_features]
        y = df[request.target]
        
        # Train model
        metrics = await ml_service.train_model(
            model_name=request.model_name,
            X=X,
            y=y,
            model_type=request.model_type,
            task_type=request.task_type,
            hyperparameter_tuning=request.hyperparameter_tuning
        )
        
        return {
            "success": True,
            "message": f"Model '{request.model_name}' trained successfully",
            "metrics": metrics,
            "training_samples": len(df),
            "features_used": available_features
        }
        
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict", response_model=Dict)
@track_performance
async def predict(
    request: PredictionRequest,
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Make predictions using a trained model"""
    try:
        # Convert features to DataFrame
        df = pd.DataFrame([request.features])
        
        # Make prediction
        result = await ml_service.predict(
            model_name=request.model_name,
            X=df,
            return_confidence=request.return_confidence
        )
        
        return {
            "success": True,
            "prediction": result
        }
        
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/batch-predict", response_model=Dict)
@track_performance
async def batch_predict(
    model_name: str,
    features_list: List[Dict[str, Any]],
    return_confidence: bool = False,
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Make batch predictions"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame(features_list)
        
        # Make predictions
        result = await ml_service.predict(
            model_name=model_name,
            X=df,
            return_confidence=return_confidence
        )
        
        return {
            "success": True,
            "predictions": result,
            "batch_size": len(features_list)
        }
        
    except Exception as e:
        logger.error(f"Error making batch predictions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train-lstm", response_model=Dict)
@track_performance
async def train_lstm_model(
    request: LSTMTrainingRequest,
    db: Session = Depends(get_db),
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Train LSTM model for time series prediction"""
    try:
        # Get time series data
        query = db.query(LabOrder).join(TATAnalytics).order_by(LabOrder.order_datetime)
        
        if request.filters:
            if "department_id" in request.filters:
                query = query.filter(LabOrder.department_id == request.filters["department_id"])
        
        # Get data for training
        results = query.limit(10000).all()  # Limit for LSTM training
        
        if len(results) < request.sequence_length * 10:
            raise HTTPException(
                status_code=400, 
                detail=f"Insufficient data for LSTM training (minimum {request.sequence_length * 10} samples)"
            )
        
        # Convert to time series DataFrame
        data_dict = {}
        for order in results:
            data_dict.setdefault('timestamp', []).append(order.order_datetime)
            data_dict.setdefault('total_tat_minutes', []).append(order.total_tat_minutes or 0)
            data_dict.setdefault('department_id', []).append(order.department_id)
            data_dict.setdefault('hour', []).append(order.order_datetime.hour)
            data_dict.setdefault('day_of_week', []).append(order.order_datetime.weekday())
        
        df = pd.DataFrame(data_dict)
        df = df.sort_values('timestamp')
        
        # Prepare features and target
        available_features = [f for f in request.features if f in df.columns]
        X = df[available_features]
        y = df[request.target]
        
        # Train LSTM model
        metrics = await ml_service.train_lstm_model(
            model_name=request.model_name,
            X=X,
            y=y,
            sequence_length=request.sequence_length,
            epochs=request.epochs
        )
        
        return {
            "success": True,
            "message": f"LSTM model '{request.model_name}' trained successfully",
            "metrics": metrics,
            "training_samples": len(df)
        }
        
    except Exception as e:
        logger.error(f"Error training LSTM model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/detect-anomalies", response_model=Dict)
@track_performance
async def detect_anomalies(
    request: AnomalyDetectionRequest,
    db: Session = Depends(get_db),
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Detect anomalies in lab data"""
    try:
        # Build query
        query = db.query(LabOrder).join(TATAnalytics)
        
        if request.filters:
            if "department_id" in request.filters:
                query = query.filter(LabOrder.department_id == request.filters["department_id"])
            if "date_from" in request.filters:
                query = query.filter(LabOrder.order_datetime >= request.filters["date_from"])
            if "date_to" in request.filters:
                query = query.filter(LabOrder.order_datetime <= request.filters["date_to"])
        
        results = query.limit(5000).all()  # Limit for anomaly detection
        
        # Convert to DataFrame
        data_dict = {}
        for order in results:
            data_dict.setdefault('order_id', []).append(order.order_id)
            data_dict.setdefault('total_tat_minutes', []).append(order.total_tat_minutes or 0)
            data_dict.setdefault('department_id', []).append(order.department_id)
            data_dict.setdefault('priority', []).append(order.priority.value)
            data_dict.setdefault('hour_of_day', []).append(order.order_datetime.hour)
        
        df = pd.DataFrame(data_dict)
        
        # Select features for anomaly detection
        available_features = [f for f in request.features if f in df.columns]
        X = df[available_features]
        
        # Detect anomalies
        result = await ml_service.detect_anomalies(
            model_name=request.model_name,
            X=X,
            contamination=request.contamination
        )
        
        # Add order IDs to result
        anomaly_indices = [i for i, pred in enumerate(result["anomaly_predictions"]) if pred == -1]
        anomaly_orders = df.iloc[anomaly_indices]['order_id'].tolist()
        
        result["anomaly_order_ids"] = anomaly_orders
        
        return {
            "success": True,
            "anomalies": result,
            "total_samples": len(df)
        }
        
    except Exception as e:
        logger.error(f"Error detecting anomalies: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models", response_model=Dict)
async def list_models(ml_service: MLModelService = Depends(get_ml_service)):
    """List all trained models"""
    try:
        status = await ml_service.get_model_status()
        return {
            "success": True,
            "models": status
        }
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models/{model_name}/importance", response_model=Dict)
async def get_feature_importance(
    model_name: str,
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Get feature importance for a model"""
    try:
        importance = await ml_service.get_feature_importance(model_name)
        return {
            "success": True,
            "feature_importance": importance
        }
    except Exception as e:
        logger.error(f"Error getting feature importance: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/analytics/tat-prediction", response_model=Dict)
@track_performance
async def predict_tat_for_orders(
    department_id: Optional[int] = None,
    hours_ahead: int = 24,
    db: Session = Depends(get_db),
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Predict TAT for upcoming orders"""
    try:
        # Get recent orders for context
        query = db.query(LabOrder).join(Department)
        
        if department_id:
            query = query.filter(LabOrder.department_id == department_id)
        
        # Get orders from the last hour for prediction context
        one_hour_ago = datetime.utcnow() - timedelta(hours=1)
        recent_orders = query.filter(LabOrder.order_datetime >= one_hour_ago).all()
        
        if not recent_orders:
            return {
                "success": True,
                "message": "No recent orders for prediction",
                "predictions": []
            }
        
        # Create features for prediction
        predictions = []
        for order in recent_orders[:10]:  # Limit to 10 most recent
            features = {
                "department_id": order.department_id,
                "priority": order.priority.value,
                "hour_of_day": order.order_datetime.hour,
                "day_of_week": order.order_datetime.weekday()
            }
            
            # Try to predict using available models
            try:
                pred_result = await ml_service.predict(
                    model_name="tat_predictor",  # Default model name
                    X=pd.DataFrame([features])
                )
                
                predictions.append({
                    "order_id": order.order_id,
                    "predicted_tat_minutes": pred_result["predictions"][0],
                    "confidence": pred_result.get("confidence", [])
                })
                
            except Exception as e:
                logger.warning(f"Could not predict for order {order.order_id}: {str(e)}")
        
        return {
            "success": True,
            "predictions": predictions,
            "hours_ahead": hours_ahead
        }
        
    except Exception as e:
        logger.error(f"Error predicting TAT: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/retrain/{model_name}", response_model=Dict)
@track_performance
async def retrain_model(
    model_name: str,
    background_tasks: BackgroundTasks,
    ml_service: MLModelService = Depends(get_ml_service)
):
    """Retrain an existing model with fresh data"""
    try:
        # Add background task for retraining
        background_tasks.add_task(_retrain_model_task, model_name, ml_service)
        
        return {
            "success": True,
            "message": f"Model '{model_name}' retraining started in background"
        }
        
    except Exception as e:
        logger.error(f"Error starting model retraining: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

async def _retrain_model_task(model_name: str, ml_service: MLModelService):
    """Background task for model retraining"""
    try:
        # This would implement the retraining logic
        # For now, just log the action
        logger.info(f"Background retraining started for model: {model_name}")
        
        # In a real implementation, you would:
        # 1. Fetch fresh data
        # 2. Retrain the model
        # 3. Evaluate performance
        # 4. Replace old model if performance is better
        # 5. Send notification about completion
        
    except Exception as e:
        logger.error(f"Error in background retraining task: {str(e)}")

@router.get("/health", response_model=Dict)
async def ml_health_check(ml_service: MLModelService = Depends(get_ml_service)):
    """Health check for ML service"""
    try:
        status = await ml_service.get_model_status()
        redis_connected = status["system_info"]["redis_connected"]
        
        return {
            "status": "healthy" if redis_connected else "unhealthy",
            "redis_connected": redis_connected,
            "total_models": status["total_models"],
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }