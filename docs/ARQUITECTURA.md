# Pregunta 2: Arquitectura para producción

Objetivo: que clientes (la app de Fintual, asesores, otros servicios internos) usen el optimizador de forma confiable, escalable y auditable.

## Diagrama

```
 Clientes (app web/móvil, backoffice, servicios internos)
        │  HTTPS + OAuth2/JWT
        ▼
 ┌──────────────────────────┐
 │ API Gateway / ALB + WAF  │  rate limiting, auth, TLS
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐        ┌──────────────────────┐
 │ API de optimización      │──────▶│ Redis (caché)        │  hash(CSV, parámetros) → resultado
 │ FastAPI en contenedores  │        └──────────────────────┘
 │ (ECS Fargate o K8s, HPA) │
 └──────┬───────────┬───────┘
        │ síncrono  │ asíncrono (universos grandes, backtests)
        │           ▼
        │   ┌───────────────┐    ┌──────────────────────────┐
        │   │ Cola (SQS)    │──▶│ Workers de optimización   │ autoescalan por largo de cola
        │   └───────────────┘    └────────────┬─────────────┘
        ▼                                     ▼
 ┌─────────────────────────────────────────────────────────┐
 │ PostgreSQL: solicitudes, parámetros, resultados, versión │
 │ del modelo (auditoría)  ·  S3: CSV subidos y retornos    │
 └─────────────────────────────────────────────────────────┘
        ▲
 ┌──────┴────────────────┐
 │ Pipeline de datos     │  job programado que trae precios, calcula retornos
 │ (Airflow / cron)      │  y los deja versionados en S3 / DB
 └───────────────────────┘

 Transversal: CI/CD (GitHub Actions), IaC (Terraform), observabilidad
 (OpenTelemetry → Datadog o Grafana/Prometheus), secretos (Secrets Manager).
```

## Componentes

| Componente | Herramienta sugerida | Por qué |
|---|---|---|
| Contenedor | Docker (imagen slim con numpy/scipy) | Mismo artefacto en local, CI y producción. |
| Cómputo de la API | AWS ECS Fargate (o EKS si ya hay Kubernetes) con autoescalado por CPU y latencia | La optimización es CPU-bound; escalar horizontalmente es simple porque el servicio no guarda estado. Fargate evita operar el clúster; Kubernetes conviene si la empresa ya lo usa. |
| Entrada | API Gateway o ALB + WAF | TLS, autenticación (OAuth2/JWT), *rate limiting* por cliente y protección contra abuso. |
| Procesamiento asíncrono | SQS + workers con el mismo código | Universos de cientos de activos, backtests o muchas combinaciones de parámetros no deben bloquear la API: `POST` devuelve un `job_id` y el cliente consulta o recibe un webhook. |
| Caché | Redis (ElastiCache) | La misma entrada da la misma salida; se guarda por hash del archivo + parámetros + versión del modelo. |
| Persistencia | PostgreSQL (RDS) + S3 | Auditoría: qué portafolio se recomendó, con qué datos y qué versión del modelo. Es clave en un contexto regulado (CMF en Chile, CNBV en México). |
| Datos de mercado | Job programado (Airflow, o cron en ECS) | En producción el cliente no debería subir un CSV: el servicio lee retornos limpios y versionados del universo de inversión. El endpoint con archivo queda para análisis. |
| Frontend (opcional) | Next.js | Pantalla para asesores: elegir universo y riesgo, ver la frontera eficiente y el portafolio. |

## CI/CD

1. *Pull request*: `ruff`, `pytest`, chequeo de tipos (`mypy`), escaneo de dependencias e imagen (Dependabot, Trivy).
2. *Merge a main*: construir imagen, publicarla en ECR, desplegar a *staging* con Terraform y correr pruebas de humo (un portafolio conocido debe dar los mismos pesos).
3. Producción con despliegue *blue/green* o *canary* y *rollback* automático si suben los errores 5xx o la latencia.
4. Versionado del modelo: cada cambio en el método de optimización sube la versión, que se guarda con cada resultado.

## Monitoreo

- **Técnico:** latencia p50/p95/p99, tasa de 4xx/5xx, tiempo del solver, largo de la cola, uso de CPU y memoria (OpenTelemetry + Datadog o Prometheus/Grafana), logs estructurados en JSON con `request_id`.
- **De negocio / modelo:** porcentaje de solicitudes infactibles, concentración de los portafolios, cambios bruscos de pesos entre días con datos parecidos (señal de inestabilidad numérica o de datos malos).
- Alertas a Slack/PagerDuty con SLO definidos (por ejemplo, 99,9 % de disponibilidad y p95 < 2 s en la ruta síncrona).

## Seguridad

Autenticación por cliente, validación estricta de archivos (tamaño, tipo, contenido), secretos fuera del código, cifrado en tránsito y en reposo, y principio de mínimo privilegio en IAM.

## Por qué este diseño

- **Simple primero:** el servicio actual ya es *stateless* y está separado en capas, así que pasar de Vercel a contenedores es empaquetarlo, no reescribirlo.
- **Escala donde hace falta:** la API escala horizontalmente y lo pesado se va a la cola, así una optimización grande no degrada a los demás clientes.
- **Auditable:** en finanzas importa poder explicar por qué se recomendó un portafolio; guardar entrada, parámetros, versión y salida lo permite.
- **Costo controlado:** Fargate y SQS cobran por uso y la caché evita recalcular.

### Hoy (este ejercicio)

Para la prueba se desplegó en Vercel como función serverless: cero infraestructura que operar y una URL pública en minutos. Su límite (tiempo máximo por solicitud y arranque en frío con numpy/scipy) es justamente lo que resuelve la arquitectura anterior.
