from typing import List, Dict, Optional, Set, Callable, Any
from fastapi import WebSocket, WebSocketDisconnect
import json
import asyncio
from datetime import datetime, timedelta
import logging
import redis
from dataclasses import dataclass, asdict
import uuid
from enum import Enum
import weakref

logger = logging.getLogger(__name__)

class MessageType(Enum):
    """WebSocket message types"""
    CONNECT = "connect"
    DISCONNECT = "disconnect"
    SUBSCRIBE = "subscribe"
    UNSUBSCRIBE = "unsubscribe"
    DATA_UPDATE = "data_update"
    ALERT = "alert"
    HEARTBEAT = "heartbeat"
    ERROR = "error"
    ACK = "ack"

class SubscriptionType(Enum):
    """Subscription types for real-time updates"""
    TAT_ANALYTICS = "tat_analytics"
    CRITICAL_VALUES = "critical_values"
    ML_PREDICTIONS = "ml_predictions"
    ANOMALIES = "anomalies"
    SYSTEM_METRICS = "system_metrics"
    DEPARTMENT_STATS = "department_stats"
    EQUIPMENT_STATUS = "equipment_status"

@dataclass
class WebSocketMessage:
    """Structured WebSocket message"""
    type: MessageType
    data: Dict[str, Any]
    timestamp: str = None
    message_id: str = None
    subscription_type: Optional[SubscriptionType] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow().isoformat()
        if self.message_id is None:
            self.message_id = str(uuid.uuid4())

@dataclass
class ClientConnection:
    """Client connection information"""
    websocket: WebSocket
    client_id: str
    connected_at: datetime
    last_heartbeat: datetime
    subscriptions: Set[SubscriptionType]
    metadata: Dict[str, Any]
    message_count: int = 0
    
    def __post_init__(self):
        if not self.subscriptions:
            self.subscriptions = set()

class ConnectionManager:
    """Enhanced WebSocket connection manager"""
    
    def __init__(self, redis_client: Optional[redis.Redis] = None):
        self.active_connections: Dict[str, ClientConnection] = {}
        self.subscriptions: Dict[SubscriptionType, Set[str]] = {
            sub_type: set() for sub_type in SubscriptionType
        }
        self.redis = redis_client
        self.message_handlers: Dict[MessageType, Callable] = {}
        self.heartbeat_interval = 30  # seconds
        self.heartbeat_task = None
        self._setup_message_handlers()
        
    def _setup_message_handlers(self):
        """Setup message handlers"""
        self.message_handlers = {
            MessageType.SUBSCRIBE: self._handle_subscribe,
            MessageType.UNSUBSCRIBE: self._handle_unsubscribe,
            MessageType.HEARTBEAT: self._handle_heartbeat,
        }
    
    async def connect(self, websocket: WebSocket, client_id: str, metadata: Dict[str, Any] = None):
        """Connect a new WebSocket client"""
        try:
            await websocket.accept()
            
            connection = ClientConnection(
                websocket=websocket,
                client_id=client_id,
                connected_at=datetime.utcnow(),
                last_heartbeat=datetime.utcnow(),
                subscriptions=set(),
                metadata=metadata or {}
            )
            
            self.active_connections[client_id] = connection
            
            # Send welcome message
            welcome_msg = WebSocketMessage(
                type=MessageType.CONNECT,
                data={
                    "client_id": client_id,
                    "connected_at": connection.connected_at.isoformat(),
                    "available_subscriptions": [sub.value for sub in SubscriptionType]
                }
            )
            
            await self._send_to_client(client_id, welcome_msg)
            
            # Start heartbeat if this is the first connection
            if len(self.active_connections) == 1:
                self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            
            logger.info(f"Client {client_id} connected. Active connections: {len(self.active_connections)}")
            
        except Exception as e:
            logger.error(f"Error connecting client {client_id}: {str(e)}")
            raise
    
    async def disconnect(self, client_id: str):
        """Disconnect a WebSocket client"""
        if client_id not in self.active_connections:
            return
        
        connection = self.active_connections[client_id]
        
        # Remove from all subscriptions
        for subscription in connection.subscriptions.copy():
            await self._unsubscribe_client(client_id, subscription)
        
        # Remove connection
        del self.active_connections[client_id]
        
        # Stop heartbeat if no connections left
        if len(self.active_connections) == 0 and self.heartbeat_task:
            self.heartbeat_task.cancel()
            self.heartbeat_task = None
        
        logger.info(f"Client {client_id} disconnected. Active connections: {len(self.active_connections)}")
    
    async def handle_message(self, client_id: str, message_data: dict):
        """Handle incoming WebSocket message"""
        try:
            message = WebSocketMessage(
                type=MessageType(message_data.get('type')),
                data=message_data.get('data', {}),
                subscription_type=SubscriptionType(message_data.get('subscription_type')) if message_data.get('subscription_type') else None
            )
            
            if message.type in self.message_handlers:
                await self.message_handlers[message.type](client_id, message)
            else:
                logger.warning(f"Unknown message type: {message.type}")
                
        except Exception as e:
            logger.error(f"Error handling message from {client_id}: {str(e)}")
            error_msg = WebSocketMessage(
                type=MessageType.ERROR,
                data={"error": str(e)}
            )
            await self._send_to_client(client_id, error_msg)
    
    async def _handle_subscribe(self, client_id: str, message: WebSocketMessage):
        """Handle subscription request"""
        if not message.subscription_type:
            return
        
        await self._subscribe_client(client_id, message.subscription_type)
        
        # Send acknowledgment
        ack_msg = WebSocketMessage(
            type=MessageType.ACK,
            data={
                "action": "subscribe",
                "subscription_type": message.subscription_type.value,
                "status": "success"
            }
        )
        await self._send_to_client(client_id, ack_msg)
    
    async def _handle_unsubscribe(self, client_id: str, message: WebSocketMessage):
        """Handle unsubscription request"""
        if not message.subscription_type:
            return
        
        await self._unsubscribe_client(client_id, message.subscription_type)
        
        # Send acknowledgment
        ack_msg = WebSocketMessage(
            type=MessageType.ACK,
            data={
                "action": "unsubscribe",
                "subscription_type": message.subscription_type.value,
                "status": "success"
            }
        )
        await self._send_to_client(client_id, ack_msg)
    
    async def _handle_heartbeat(self, client_id: str, message: WebSocketMessage):
        """Handle heartbeat message"""
        if client_id in self.active_connections:
            self.active_connections[client_id].last_heartbeat = datetime.utcnow()
    
    async def _subscribe_client(self, client_id: str, subscription_type: SubscriptionType):
        """Subscribe client to a data stream"""
        if client_id not in self.active_connections:
            return
        
        self.active_connections[client_id].subscriptions.add(subscription_type)
        self.subscriptions[subscription_type].add(client_id)
        
        logger.info(f"Client {client_id} subscribed to {subscription_type.value}")
    
    async def _unsubscribe_client(self, client_id: str, subscription_type: SubscriptionType):
        """Unsubscribe client from a data stream"""
        if client_id not in self.active_connections:
            return
        
        self.active_connections[client_id].subscriptions.discard(subscription_type)
        self.subscriptions[subscription_type].discard(client_id)
        
        logger.info(f"Client {client_id} unsubscribed from {subscription_type.value}")
    
    async def _send_to_client(self, client_id: str, message: WebSocketMessage):
        """Send message to specific client"""
        if client_id not in self.active_connections:
            return
        
        connection = self.active_connections[client_id]
        try:
            await connection.websocket.send_text(json.dumps(asdict(message)))
            connection.message_count += 1
        except WebSocketDisconnect:
            await self.disconnect(client_id)
        except Exception as e:
            logger.error(f"Error sending message to {client_id}: {str(e)}")
            await self.disconnect(client_id)
    
    async def broadcast_to_subscription(self, subscription_type: SubscriptionType, data: Dict[str, Any]):
        """Broadcast data to all subscribers of a specific type"""
        if subscription_type not in self.subscriptions:
            return
        
        message = WebSocketMessage(
            type=MessageType.DATA_UPDATE,
            data=data,
            subscription_type=subscription_type
        )
        
        # Get copy of client IDs to avoid modification during iteration
        client_ids = list(self.subscriptions[subscription_type])
        
        for client_id in client_ids:
            await self._send_to_client(client_id, message)
        
        logger.debug(f"Broadcasted {subscription_type.value} update to {len(client_ids)} clients")
    
    async def broadcast_alert(self, alert_type: str, alert_data: Dict[str, Any], target_subscriptions: List[SubscriptionType] = None):
        """Broadcast alert to relevant subscribers"""
        if target_subscriptions is None:
            target_subscriptions = list(SubscriptionType)
        
        alert_message = WebSocketMessage(
            type=MessageType.ALERT,
            data={
                "alert_type": alert_type,
                "data": alert_data,
                "severity": alert_data.get("severity", "info")
            }
        )
        
        # Collect all relevant clients
        target_clients = set()
        for sub_type in target_subscriptions:
            target_clients.update(self.subscriptions.get(sub_type, set()))
        
        for client_id in target_clients:
            await self._send_to_client(client_id, alert_message)
    
    async def _heartbeat_loop(self):
        """Periodic heartbeat to check connection health"""
        while len(self.active_connections) > 0:
            try:
                current_time = datetime.utcnow()
                
                # Check for stale connections
                stale_clients = []
                for client_id, connection in self.active_connections.items():
                    time_since_heartbeat = current_time - connection.last_heartbeat
                    if time_since_heartbeat > timedelta(seconds=self.heartbeat_interval * 2):
                        stale_clients.append(client_id)
                
                # Disconnect stale clients
                for client_id in stale_clients:
                    logger.warning(f"Disconnecting stale client: {client_id}")
                    await self.disconnect(client_id)
                
                # Send heartbeat to active clients
                heartbeat_msg = WebSocketMessage(
                    type=MessageType.HEARTBEAT,
                    data={"timestamp": current_time.isoformat()}
                )
                
                for client_id in list(self.active_connections.keys()):
                    await self._send_to_client(client_id, heartbeat_msg)
                
                await asyncio.sleep(self.heartbeat_interval)
                
            except Exception as e:
                logger.error(f"Error in heartbeat loop: {str(e)}")
                await asyncio.sleep(self.heartbeat_interval)
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """Get connection statistics"""
        subscription_counts = {}
        for sub_type, clients in self.subscriptions.items():
            subscription_counts[sub_type.value] = len(clients)
        
        total_messages = sum(conn.message_count for conn in self.active_connections.values())
        
        return {
            "active_connections": len(self.active_connections),
            "subscription_counts": subscription_counts,
            "total_messages_sent": total_messages,
            "uptime": (datetime.utcnow() - min([conn.connected_at for conn in self.active_connections.values()], default=datetime.utcnow())).total_seconds() if self.active_connections else 0
        }

class StreamProcessor:
    """Enhanced stream processor with multiple data sources"""
    
    def __init__(self, connection_manager: ConnectionManager, redis_client: Optional[redis.Redis] = None):
        self.manager = connection_manager
        self.redis = redis_client
        self.processing_tasks: Dict[SubscriptionType, asyncio.Task] = {}
        self.data_sources: Dict[SubscriptionType, Callable] = {}
        self.processing = False
        
    def register_data_source(self, subscription_type: SubscriptionType, data_source: Callable):
        """Register a data source for a subscription type"""
        self.data_sources[subscription_type] = data_source
    
    async def start_processing(self):
        """Start processing all registered data sources"""
        if self.processing:
            return
        
        self.processing = True
        
        for sub_type, data_source in self.data_sources.items():
            task = asyncio.create_task(self._process_stream(sub_type, data_source))
            self.processing_tasks[sub_type] = task
        
        logger.info(f"Started processing {len(self.processing_tasks)} data streams")
    
    async def stop_processing(self):
        """Stop all stream processing"""
        self.processing = False
        
        for task in self.processing_tasks.values():
            task.cancel()
        
        await asyncio.gather(*self.processing_tasks.values(), return_exceptions=True)
        self.processing_tasks.clear()
        
        logger.info("Stopped all stream processing")
    
    async def _process_stream(self, subscription_type: SubscriptionType, data_source: Callable):
        """Process individual stream"""
        logger.info(f"Started processing stream: {subscription_type.value}")
        
        while self.processing:
            try:
                # Check if there are subscribers
                if not self.manager.subscriptions[subscription_type]:
                    await asyncio.sleep(5)
                    continue
                
                # Get data from source
                if asyncio.iscoroutinefunction(data_source):
                    data = await data_source()
                else:
                    data = data_source()
                
                if data:
                    # Process and enrich data
                    processed_data = await self._process_data(subscription_type, data)
                    
                    # Broadcast to subscribers
                    await self.manager.broadcast_to_subscription(subscription_type, processed_data)
                    
                    # Cache data in Redis if available
                    if self.redis:
                        cache_key = f"stream:{subscription_type.value}:latest"
                        self.redis.setex(cache_key, 300, json.dumps(processed_data))  # 5 minute expiry
                
                await asyncio.sleep(1)  # Rate limiting
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error processing stream {subscription_type.value}: {str(e)}")
                await asyncio.sleep(5)
        
        logger.info(f"Stopped processing stream: {subscription_type.value}")
    
    async def _process_data(self, subscription_type: SubscriptionType, raw_data: Any) -> Dict[str, Any]:
        """Process and enrich raw data"""
        processed = {
            "subscription_type": subscription_type.value,
            "timestamp": datetime.utcnow().isoformat(),
            "data": raw_data
        }
        
        # Add subscription-specific processing
        if subscription_type == SubscriptionType.TAT_ANALYTICS:
            processed["data"] = await self._process_tat_data(raw_data)
        elif subscription_type == SubscriptionType.CRITICAL_VALUES:
            processed["data"] = await self._process_critical_values(raw_data)
        elif subscription_type == SubscriptionType.ANOMALIES:
            processed["data"] = await self._process_anomaly_data(raw_data)
        elif subscription_type == SubscriptionType.SYSTEM_METRICS:
            processed["data"] = await self._process_system_metrics(raw_data)
        
        return processed
    
    async def _process_tat_data(self, data: Any) -> Dict[str, Any]:
        """Process TAT analytics data"""
        # Add TAT-specific processing logic
        return {
            "type": "tat_analytics",
            "metrics": data,
            "trends": {},  # Add trend analysis
            "alerts": []   # Add threshold alerts
        }
    
    async def _process_critical_values(self, data: Any) -> Dict[str, Any]:
        """Process critical values data"""
        return {
            "type": "critical_values",
            "values": data,
            "notifications_sent": [],
            "escalations": []
        }
    
    async def _process_anomaly_data(self, data: Any) -> Dict[str, Any]:
        """Process anomaly detection data"""
        return {
            "type": "anomalies",
            "detected": data,
            "confidence": 0.95,
            "recommended_actions": []
        }
    
    async def _process_system_metrics(self, data: Any) -> Dict[str, Any]:
        """Process system metrics data"""
        return {
            "type": "system_metrics",
            "metrics": data,
            "health_status": "healthy",
            "alerts": []
        }
    
    async def publish_alert(self, alert_type: str, alert_data: Dict[str, Any], severity: str = "info"):
        """Publish an alert to relevant subscribers"""
        # Determine which subscriptions should receive this alert
        target_subscriptions = []
        
        if alert_type in ["critical_value", "result_verification"]:
            target_subscriptions.append(SubscriptionType.CRITICAL_VALUES)
        elif alert_type in ["tat_violation", "performance_issue"]:
            target_subscriptions.append(SubscriptionType.TAT_ANALYTICS)
        elif alert_type in ["anomaly_detected", "unusual_pattern"]:
            target_subscriptions.append(SubscriptionType.ANOMALIES)
        elif alert_type in ["system_error", "resource_usage"]:
            target_subscriptions.append(SubscriptionType.SYSTEM_METRICS)
        
        alert_data["severity"] = severity
        await self.manager.broadcast_alert(alert_type, alert_data, target_subscriptions)

# Global instances (will be initialized in app startup)
connection_manager: Optional[ConnectionManager] = None
stream_processor: Optional[StreamProcessor] = None

def get_connection_manager() -> ConnectionManager:
    """Get global connection manager instance"""
    global connection_manager
    if connection_manager is None:
        connection_manager = ConnectionManager()
    return connection_manager

def get_stream_processor() -> StreamProcessor:
    """Get global stream processor instance"""
    global stream_processor
    if stream_processor is None:
        stream_processor = StreamProcessor(get_connection_manager())
    return stream_processor