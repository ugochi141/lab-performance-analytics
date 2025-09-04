from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, Text, ForeignKey, Index, Enum
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from sqlalchemy.dialects.postgresql import UUID, ARRAY, JSONB
from datetime import datetime
from typing import Optional
import uuid
import enum
from .base import Base, TimeStampedModel, AuditMixin

class TestStatusEnum(enum.Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    RESULTED = "resulted"

class PriorityEnum(enum.Enum):
    ROUTINE = "routine"
    URGENT = "urgent"
    STAT = "stat"
    CRITICAL = "critical"

class SpecimenTypeEnum(enum.Enum):
    BLOOD = "blood"
    URINE = "urine"
    SERUM = "serum"
    PLASMA = "plasma"
    TISSUE = "tissue"
    OTHER = "other"

class Department(TimeStampedModel, AuditMixin):
    __tablename__ = "departments"
    
    department_code = Column(String(10), unique=True, nullable=False, index=True)
    department_name = Column(String(100), nullable=False)
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    lab_orders = relationship("LabOrder", back_populates="department")
    equipment = relationship("Equipment", back_populates="department")
    
    def __repr__(self):
        return f"<Department(code='{self.department_code}', name='{self.department_name}')>"

class Patient(TimeStampedModel, AuditMixin):
    __tablename__ = "patients"
    
    patient_id = Column(String(50), unique=True, nullable=False, index=True)
    mrn = Column(String(20), unique=True, nullable=False, index=True)  # Medical Record Number
    first_name = Column(String(50), nullable=False)
    last_name = Column(String(50), nullable=False)
    date_of_birth = Column(DateTime, nullable=False)
    gender = Column(String(10))
    is_active = Column(Boolean, default=True)
    
    # Relationships
    lab_orders = relationship("LabOrder", back_populates="patient")
    
    # Indexes
    __table_args__ = (
        Index('idx_patient_name', 'last_name', 'first_name'),
    )
    
    def __repr__(self):
        return f"<Patient(mrn='{self.mrn}', name='{self.last_name}, {self.first_name}')>"

class TestType(TimeStampedModel, AuditMixin):
    __tablename__ = "test_types"
    
    test_code = Column(String(20), unique=True, nullable=False, index=True)
    test_name = Column(String(200), nullable=False)
    description = Column(Text)
    specimen_type = Column(Enum(SpecimenTypeEnum), nullable=False)
    expected_tat_minutes = Column(Integer)  # Expected Turnaround Time
    reference_ranges = Column(JSONB)  # Store reference ranges as JSON
    units = Column(String(20))
    is_active = Column(Boolean, default=True)
    
    # Department association
    department_id = Column(Integer, ForeignKey('departments.id'), nullable=False)
    department = relationship("Department")
    
    # Relationships
    lab_orders = relationship("LabOrder", back_populates="test_type")
    
    def __repr__(self):
        return f"<TestType(code='{self.test_code}', name='{self.test_name}')>"

class Equipment(TimeStampedModel, AuditMixin):
    __tablename__ = "equipment"
    
    equipment_id = Column(String(50), unique=True, nullable=False, index=True)
    equipment_name = Column(String(100), nullable=False)
    model = Column(String(100))
    manufacturer = Column(String(100))
    serial_number = Column(String(100))
    installation_date = Column(DateTime)
    last_maintenance = Column(DateTime)
    next_maintenance = Column(DateTime)
    status = Column(String(20), default="operational")
    location = Column(String(100))
    
    # Department association
    department_id = Column(Integer, ForeignKey('departments.id'), nullable=False)
    department = relationship("Department", back_populates="equipment")
    
    # Relationships
    lab_orders = relationship("LabOrder", back_populates="equipment")
    maintenance_logs = relationship("MaintenanceLog", back_populates="equipment")
    
    def __repr__(self):
        return f"<Equipment(id='{self.equipment_id}', name='{self.equipment_name}')>"

class LabOrder(TimeStampedModel, AuditMixin):
    __tablename__ = "lab_orders"
    
    order_id = Column(String(50), unique=True, nullable=False, index=True)
    accession_number = Column(String(50), unique=True, nullable=False, index=True)
    
    # Patient information
    patient_id = Column(Integer, ForeignKey('patients.id'), nullable=False)
    patient = relationship("Patient", back_populates="lab_orders")
    
    # Test information
    test_type_id = Column(Integer, ForeignKey('test_types.id'), nullable=False)
    test_type = relationship("TestType", back_populates="lab_orders")
    
    # Department information
    department_id = Column(Integer, ForeignKey('departments.id'), nullable=False)
    department = relationship("Department", back_populates="lab_orders")
    
    # Order details
    order_datetime = Column(DateTime, nullable=False, default=func.now())
    collection_datetime = Column(DateTime)
    received_datetime = Column(DateTime)
    start_datetime = Column(DateTime)
    completed_datetime = Column(DateTime)
    resulted_datetime = Column(DateTime)
    verified_datetime = Column(DateTime)
    
    # Status and priority
    status = Column(Enum(TestStatusEnum), nullable=False, default=TestStatusEnum.PENDING)
    priority = Column(Enum(PriorityEnum), nullable=False, default=PriorityEnum.ROUTINE)
    
    # Equipment used
    equipment_id = Column(Integer, ForeignKey('equipment.id'))
    equipment = relationship("Equipment", back_populates="lab_orders")
    
    # Results
    result_value = Column(String(500))
    result_units = Column(String(20))
    reference_range = Column(String(100))
    abnormal_flag = Column(String(10))
    critical_flag = Column(Boolean, default=False)
    
    # TAT calculations (computed fields)
    collection_to_received_minutes = Column(Integer)
    received_to_completed_minutes = Column(Integer)
    total_tat_minutes = Column(Integer)
    
    # Additional metadata
    specimen_id = Column(String(50))
    comments = Column(Text)
    technologist_id = Column(String(50))
    pathologist_id = Column(String(50))
    
    # Relationships
    tat_analytics = relationship("TATAnalytics", back_populates="lab_order")
    quality_metrics = relationship("QualityMetrics", back_populates="lab_order")
    
    # Indexes for performance
    __table_args__ = (
        Index('idx_order_datetime', 'order_datetime'),
        Index('idx_status_priority', 'status', 'priority'),
        Index('idx_department_date', 'department_id', 'order_datetime'),
        Index('idx_equipment_date', 'equipment_id', 'order_datetime'),
    )
    
    def calculate_tat_metrics(self):
        """Calculate TAT metrics for the order"""
        if self.collection_datetime and self.received_datetime:
            self.collection_to_received_minutes = int(
                (self.received_datetime - self.collection_datetime).total_seconds() / 60
            )
        
        if self.received_datetime and self.completed_datetime:
            self.received_to_completed_minutes = int(
                (self.completed_datetime - self.received_datetime).total_seconds() / 60
            )
        
        if self.order_datetime and self.completed_datetime:
            self.total_tat_minutes = int(
                (self.completed_datetime - self.order_datetime).total_seconds() / 60
            )
    
    def is_overdue(self) -> bool:
        """Check if the order is overdue based on expected TAT"""
        if not self.test_type.expected_tat_minutes or not self.order_datetime:
            return False
        
        expected_completion = self.order_datetime + timedelta(
            minutes=self.test_type.expected_tat_minutes
        )
        
        if self.completed_datetime:
            return self.completed_datetime > expected_completion
        else:
            return datetime.utcnow() > expected_completion
    
    def __repr__(self):
        return f"<LabOrder(order_id='{self.order_id}', status='{self.status.value}')>"

class TATAnalytics(TimeStampedModel):
    __tablename__ = "tat_analytics"
    
    lab_order_id = Column(Integer, ForeignKey('lab_orders.id'), nullable=False)
    lab_order = relationship("LabOrder", back_populates="tat_analytics")
    
    # TAT breakdown
    pre_analytical_minutes = Column(Integer)  # Collection to receipt
    analytical_minutes = Column(Integer)      # Receipt to result
    post_analytical_minutes = Column(Integer) # Result to verified
    total_tat_minutes = Column(Integer)
    
    # Expected vs actual
    expected_tat_minutes = Column(Integer)
    tat_variance_minutes = Column(Integer)
    tat_percentage = Column(Float)  # Actual/Expected * 100
    
    # Performance metrics
    is_within_target = Column(Boolean)
    delay_category = Column(String(50))  # 'on_time', 'minor_delay', 'major_delay'
    
    # Timestamps for analysis
    analysis_date = Column(DateTime, default=func.now())
    shift = Column(String(20))  # 'day', 'evening', 'night'
    day_of_week = Column(Integer)  # 1-7
    month = Column(Integer)  # 1-12
    
    def __repr__(self):
        return f"<TATAnalytics(order_id='{self.lab_order.order_id}', tat={self.total_tat_minutes}min)>"

class QualityMetrics(TimeStampedModel):
    __tablename__ = "quality_metrics"
    
    lab_order_id = Column(Integer, ForeignKey('lab_orders.id'), nullable=False)
    lab_order = relationship("LabOrder", back_populates="quality_metrics")
    
    # Quality indicators
    repeat_testing = Column(Boolean, default=False)
    critical_value_notification = Column(Boolean, default=False)
    delta_check_flag = Column(Boolean, default=False)
    result_verification_time = Column(Integer)  # minutes
    
    # Error tracking
    pre_analytical_errors = Column(ARRAY(String))
    analytical_errors = Column(ARRAY(String))
    post_analytical_errors = Column(ARRAY(String))
    
    # Quality scores
    overall_quality_score = Column(Float)
    error_impact_score = Column(Float)
    
    def __repr__(self):
        return f"<QualityMetrics(order_id='{self.lab_order.order_id}', score={self.overall_quality_score})>"

class MaintenanceLog(TimeStampedModel, AuditMixin):
    __tablename__ = "maintenance_logs"
    
    equipment_id = Column(Integer, ForeignKey('equipment.id'), nullable=False)
    equipment = relationship("Equipment", back_populates="maintenance_logs")
    
    maintenance_type = Column(String(50), nullable=False)  # 'preventive', 'corrective', 'calibration'
    description = Column(Text)
    performed_by = Column(String(100))
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime)
    downtime_minutes = Column(Integer)
    
    # Cost tracking
    labor_cost = Column(Float)
    parts_cost = Column(Float)
    total_cost = Column(Float)
    
    # Impact assessment
    orders_affected = Column(Integer, default=0)
    impact_description = Column(Text)
    
    def __repr__(self):
        return f"<MaintenanceLog(equipment='{self.equipment.equipment_name}', type='{self.maintenance_type}')>"

class PerformanceTarget(TimeStampedModel, AuditMixin):
    __tablename__ = "performance_targets"
    
    department_id = Column(Integer, ForeignKey('departments.id'))
    test_type_id = Column(Integer, ForeignKey('test_types.id'))
    equipment_id = Column(Integer, ForeignKey('equipment.id'))
    
    # Target metrics
    target_tat_minutes = Column(Integer)
    target_accuracy_percentage = Column(Float)
    target_precision_cv = Column(Float)  # Coefficient of Variation
    target_uptime_percentage = Column(Float)
    
    # Time period
    effective_from = Column(DateTime, nullable=False)
    effective_to = Column(DateTime)
    
    # Performance tracking
    current_tat_minutes = Column(Integer)
    current_accuracy_percentage = Column(Float)
    current_precision_cv = Column(Float)
    current_uptime_percentage = Column(Float)
    
    def __repr__(self):
        return f"<PerformanceTarget(dept_id={self.department_id}, target_tat={self.target_tat_minutes}min)>"

# Create indexes for better query performance
Index('idx_lab_orders_complex', LabOrder.department_id, LabOrder.order_datetime, LabOrder.status)
Index('idx_tat_analytics_date', TATAnalytics.analysis_date, TATAnalytics.day_of_week)
Index('idx_quality_metrics_score', QualityMetrics.overall_quality_score)