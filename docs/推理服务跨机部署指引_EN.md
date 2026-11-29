# Cross-Machine Deployment Guide for the Inference Service

Loopback deployment on a single machine is secure by default: the service binds
127.0.0.1 and credentials never leave the host. Exposing the service across
machines requires four additions at production grade: reverse proxy with TLS
termination, model path whitelist, credential governance, and monitoring.
This guide gives copy-ready nginx examples.

## 1. Deployment Topologies

| Topology | Path | Use case |
|---|---|---|
| Loopback | Client and service on one host via 127.0.0.1 | Default, zero config |
| Direct cross-machine | Client → service port | Isolated LAN only; credentials and images travel in cleartext, not recommended |
| Production cross-machine | Client → nginx + TLS → service | Recommended, main line of this guide |

## 2. Service Configuration

Reference `platform_data/service/config.json` for production:

```json
{
  "host": "127.0.0.1",
  "port": 8600,
  "model_dirs": ["D:/models"],
  "allow_any_path": false,
  "health_detail": "minimal",
  "health_require_key": false,
  "ws_max_frame_mb": 64,
  "ws_rate_limit": 60
}
```

- Setting host to 0.0.0.0 or a NIC address enables external listening and the
  service tightens itself: the path whitelist becomes mandatory, allow_any_path
  is forced off, and query-string keys stay loopback-only;
- In the recommended topology keep host at 127.0.0.1 and let the local nginx
  terminate TLS;
- model_dirs lists model and flow directories; cross-machine requests may only
  load paths inside the whitelist;
- health_detail=auto tiers by client origin: loopback gets full GPU detail,
  remote gets a liveness signal and version only; prefer explicit minimal for
  production;
- Restart the service after config changes.

Security rule: cross-machine deployments must terminate TLS at a proxy; never
send credentials or images in cleartext over untrusted networks.

## 3. Reverse Proxy and TLS Termination

Example nginx server block; TLS terminates at the proxy while the service only
accepts loopback connections:

```nginx
server {
    listen 443 ssl;
    server_name svc.example.local;

    ssl_certificate     certs/svc.crt;
    ssl_certificate_key certs/svc.key;

    # Inference bodies can reach hundreds of MB; raise client size and timeouts
    client_max_body_size 200m;
    proxy_read_timeout  300s;
    proxy_send_timeout  300s;

    location / {
        proxy_pass http://127.0.0.1:8600;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        # WebSocket upgrade trio, required by /v1/ws/infer
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

- X-Forwarded-For preserves the client IP for service logs and audits;
- The service tiers loopback/remote by TCP origin; behind the proxy the origin
  is the local proxy, so health tiering and error sanitization follow the
  health_detail setting above;
- Self-signed certificate in one command for trusted intranets; use a CA-issued
  certificate for anything exposed:

```
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout svc.key -out svc.crt -subj "/CN=svc.example.local"
```

- Query-string check: `?api_key=` is loopback-only; cross-machine callers must
  use the request header.

## 4. Credential Governance

- On first start config.json auto-generates api_key and metrics_key; the file
  ACL is tightened automatically to the current user, SYSTEM and Administrators;
- The C# demo reads the key from the `XCCV_API_KEY` environment variable or
  standard input; the deploy platform injects it via the environment so the key
  never appears in the process command line;
- Rotate keys with the deploy platform "Regenerate" button or by editing
  config.json and restarting;
- metrics_key is read-only; handing it to a monitoring system grants no
  inference or management rights.

## 5. Probes and Metrics

Probe: `GET /v1/health` needs no credentials by default and returns 200 when
alive; NSSM and similar supervisors work as-is. Set `health_require_key=true`
to lock the endpoint; probes then carry the read-only key.

Metrics: `GET /metrics` emits Prometheus text format. Credentials are accepted
as `X-XCcv-Key: <metrics_key>` or `Authorization: Bearer <metrics_key>`.

```yaml
scrape_configs:
  - job_name: xccv-infer
    scheme: https
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials: "<metrics_key>"
    static_configs:
      - targets: ["svc.example.local:443"]
```

Metric reference:

| Metric | Meaning |
|---|---|
| xccv_requests_total | HTTP request count by endpoint/method/status |
| xccv_rejected_total | Admission rejections: queue_full, ws_1009, ws_1013 |
| xccv_infer_seconds | Inference latency histogram by endpoint |
| xccv_model_load_seconds | Model load duration histogram |
| xccv_models_loaded / xccv_models_max_loaded | Model pool residency and cap |
| xccv_gpu_memory_used_mb / total_mb | GPU memory used and total |
| xccv_uptime_seconds | Service uptime |

## 6. Two-Machine Drill Checklist

1. Configure the whitelist on the service host; configure proxy address and key
   header on the client host;
2. Call `/v1/infer/image` over `https://` and confirm the unified detection JSON;
3. Plain `http://` direct access to the service port must fail; only the proxy
   443 is exposed;
4. Prometheus targets show the job UP and `xccv_infer_seconds` has samples;
5. The WS channel works through the proxy; verify the 1009 close on an oversize
   frame;
6. health returns the minimal field set cross-machine and full on loopback;
7. Confirm the key appears in no command line, URL, or proxy log.
