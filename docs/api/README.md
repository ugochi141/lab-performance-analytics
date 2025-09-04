# Lab Performance Analytics API Documentation

## Base URL
```
https://api.labanalytics.com/v1
```

## Authentication
All API requests require authentication using JWT tokens.

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" https://api.labanalytics.com/v1/metrics
```

## Endpoints

### Get TAT Metrics
```
GET /api/v1/metrics/tat
```

Parameters:
- `start_date` (required): ISO 8601 date
- `end_date` (required): ISO 8601 date
- `department` (optional): Filter by department
- `priority` (optional): Filter by priority

Response:
```json
{
  "average_tat": 45.2,
  "median_tat": 42.0,
  "p90_tat": 68.5,
  "compliance_rate": 82.3,
  "total_tests": 1234
}
```

### Get Real-time Dashboard Data
```
GET /api/v1/dashboard/realtime
```

WebSocket endpoint for real-time updates:
```
ws://api.labanalytics.com/ws/dashboard
```

### Submit TAT Alert
```
POST /api/v1/alerts
```

Body:
```json
{
  "order_id": "ORD123",
  "tat_minutes": 85,
  "threshold": 60,
  "priority": "routine"
}
```
