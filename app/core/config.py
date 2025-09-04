from pydantic_settings import BaseSettings
from typing import Optional, List
import secrets

class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Healthcare IT System"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False
    
    # API
    API_V1_PREFIX: str = "/api/v1"
    SECRET_KEY: str = secrets.token_urlsafe(32)
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # Database
    DATABASE_URL: str = "postgresql://user:pass@localhost/db"
    MONGODB_URL: str = "mongodb://localhost:27017/db"
    
    # Redis
    REDIS_URL: str = "redis://localhost:6379"
    
    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    
    # ML Models
    MODEL_PATH: str = "./models"
    MODEL_CACHE_TTL: int = 3600
    
    # Monitoring
    SENTRY_DSN: Optional[str] = None
    PROMETHEUS_ENABLED: bool = True
    
    # Healthcare
    HL7_VERSION: str = "2.5.1"
    FHIR_BASE_URL: str = "http://hapi.fhir.org/baseR4"
    
    # Performance
    WORKER_CONNECTIONS: int = 1000
    POOL_SIZE: int = 20
    BATCH_SIZE: int = 100
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
