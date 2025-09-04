from prometheus_client import Counter, Histogram, Gauge, generate_latest, Info
from functools import wraps
import time
import logging
import asyncio
from typing import Callable, Dict
import psutil
import gc

# HTTP Metrics
request_count = Counter('app_requests_total', 'Total requests', ['method', 'endpoint', 'status'])
request_duration = Histogram('app_request_duration_seconds', 'Request duration', ['method', 'endpoint'])
active_connections = Gauge('app_active_connections', 'Active connections')
error_count = Counter('app_errors_total', 'Total errors', ['type'])

# ML Metrics
ml_model_training_duration = Histogram('ml_model_training_duration_seconds', 'ML model training duration', ['model_name', 'model_type'])
ml_prediction_count = Counter('ml_predictions_total', 'Total ML predictions', ['model_name'])
ml_prediction_duration = Histogram('ml_prediction_duration_seconds', 'ML prediction duration', ['model_name'])
ml_model_accuracy = Gauge('ml_model_accuracy', 'ML model accuracy score', ['model_name'])
ml_models_loaded = Gauge('ml_models_loaded_total', 'Number of loaded ML models')

# Database Metrics
db_connection_pool_size = Gauge('db_connection_pool_size', 'Database connection pool size')
db_query_duration = Histogram('db_query_duration_seconds', 'Database query duration', ['query_type'])
db_query_count = Counter('db_queries_total', 'Total database queries', ['query_type', 'status'])

# Cache Metrics
cache_hit_count = Counter('cache_hits_total', 'Cache hits', ['cache_type'])
cache_miss_count = Counter('cache_misses_total', 'Cache misses', ['cache_type'])
cache_operation_duration = Histogram('cache_operation_duration_seconds', 'Cache operation duration', ['operation'])

# System Metrics
system_cpu_usage = Gauge('system_cpu_usage_percent', 'System CPU usage percentage')
system_memory_usage = Gauge('system_memory_usage_bytes', 'System memory usage in bytes')
system_disk_usage = Gauge('system_disk_usage_percent', 'System disk usage percentage')

# Business Metrics
lab_orders_processed = Counter('lab_orders_processed_total', 'Total lab orders processed', ['department', 'status'])
tat_violations = Counter('tat_violations_total', 'TAT violations', ['department'])
critical_values_detected = Counter('critical_values_detected_total', 'Critical values detected', ['test_type'])
anomalies_detected = Counter('anomalies_detected_total', 'Anomalies detected', ['department'])

# Application Info
app_info = Info('app_info', 'Application information')
app_info.info({'version': '1.0.0', 'name': 'lab-performance-analytics'})

logger = logging.getLogger(__name__)

def track_performance(func: Callable) -> Callable:
    """Decorator to track function performance"""
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = await func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"{func.__name__} completed in {duration:.3f}s")
            return result
        except Exception as e:
            error_count.labels(type=type(e).__name__).inc()
            logger.error(f"{func.__name__} failed: {str(e)}")
            raise
    
    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"{func.__name__} completed in {duration:.3f}s")
            return result
        except Exception as e:
            error_count.labels(type=type(e).__name__).inc()
            logger.error(f"{func.__name__} failed: {str(e)}")
            raise
    
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper

class HealthCheck:
    def __init__(self):
        self.checks = {}
        
    def add_check(self, name: str, check_func: Callable):
        self.checks[name] = check_func
        
    async def run_checks(self) -> Dict:
        results = {}
        for name, check in self.checks.items():
            try:
                if asyncio.iscoroutinefunction(check):
                    results[name] = await check()
                else:
                    results[name] = check()
            except Exception as e:
                results[name] = {"status": "unhealthy", "error": str(e)}
        return results

class SystemMonitor:
    """Monitor system resources and update metrics"""
    
    @staticmethod
    def update_system_metrics():
        """Update system metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            system_cpu_usage.set(cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            system_memory_usage.set(memory.used)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            system_disk_usage.set(disk_percent)
            
        except Exception as e:
            logger.error(f"Error updating system metrics: {str(e)}")
    
    @staticmethod
    async def start_monitoring():
        """Start continuous system monitoring"""
        while True:
            try:
                SystemMonitor.update_system_metrics()
                await asyncio.sleep(30)  # Update every 30 seconds
            except Exception as e:
                logger.error(f"Error in system monitoring loop: {str(e)}")
                await asyncio.sleep(60)  # Wait longer on error

def track_ml_training(model_name: str, model_type: str):
    """Decorator to track ML model training"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start_time
                ml_model_training_duration.labels(model_name=model_name, model_type=model_type).observe(duration)
                
                # Update model accuracy if available in result
                if isinstance(result, dict) and 'test_r2' in result:
                    ml_model_accuracy.labels(model_name=model_name).set(result['test_r2'])
                
                return result
            except Exception as e:
                error_count.labels(type=type(e).__name__).inc()
                raise
        return async_wrapper
    return decorator

def track_ml_prediction(model_name: str):
    """Decorator to track ML predictions"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start_time
                ml_prediction_duration.labels(model_name=model_name).observe(duration)
                ml_prediction_count.labels(model_name=model_name).inc()
                return result
            except Exception as e:
                error_count.labels(type=type(e).__name__).inc()
                raise
        return async_wrapper
    return decorator

def track_db_query(query_type: str):
    """Decorator to track database queries"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start_time
                db_query_duration.labels(query_type=query_type).observe(duration)
                db_query_count.labels(query_type=query_type, status='success').inc()
                return result
            except Exception as e:
                db_query_count.labels(query_type=query_type, status='error').inc()
                error_count.labels(type=type(e).__name__).inc()
                raise
                
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                db_query_duration.labels(query_type=query_type).observe(duration)
                db_query_count.labels(query_type=query_type, status='success').inc()
                return result
            except Exception as e:
                db_query_count.labels(query_type=query_type, status='error').inc()
                error_count.labels(type=type(e).__name__).inc()
                raise
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    return decorator

def track_cache_operation(operation: str, cache_type: str = "default"):
    """Decorator to track cache operations"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start_time
                cache_operation_duration.labels(operation=operation).observe(duration)
                
                # Track hits/misses based on result
                if operation == "get":
                    if result is not None:
                        cache_hit_count.labels(cache_type=cache_type).inc()
                    else:
                        cache_miss_count.labels(cache_type=cache_type).inc()
                
                return result
            except Exception as e:
                error_count.labels(type=type(e).__name__).inc()
                raise
                
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                cache_operation_duration.labels(operation=operation).observe(duration)
                
                if operation == "get":
                    if result is not None:
                        cache_hit_count.labels(cache_type=cache_type).inc()
                    else:
                        cache_miss_count.labels(cache_type=cache_type).inc()
                
                return result
            except Exception as e:
                error_count.labels(type=type(e).__name__).inc()
                raise
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    return decorator

class BusinessMetricsCollector:
    """Collect business-specific metrics"""
    
    @staticmethod
    def track_lab_order_processed(department: str, status: str):
        """Track lab order processing"""
        lab_orders_processed.labels(department=department, status=status).inc()
    
    @staticmethod
    def track_tat_violation(department: str):
        """Track TAT violations"""
        tat_violations.labels(department=department).inc()
    
    @staticmethod
    def track_critical_value(test_type: str):
        """Track critical value detection"""
        critical_values_detected.labels(test_type=test_type).inc()
    
    @staticmethod
    def track_anomaly(department: str):
        """Track anomaly detection"""
        anomalies_detected.labels(department=department).inc()

class MetricsExporter:
    """Export metrics for monitoring systems"""
    
    @staticmethod
    def get_metrics() -> str:
        """Get all metrics in Prometheus format"""
        return generate_latest()
    
    @staticmethod
    def get_health_summary() -> Dict:
        """Get health summary"""
        return {
            "status": "healthy",
            "timestamp": time.time(),
            "system": {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').used / psutil.disk_usage('/').total * 100
            },
            "application": {
                "models_loaded": ml_models_loaded._value._value if hasattr(ml_models_loaded._value, '_value') else 0,
                "active_connections": active_connections._value._value if hasattr(active_connections._value, '_value') else 0
            }
        }
