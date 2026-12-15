# Portfolio Optimizer API

Servicio REST en Python que recibe retornos diarios de un universo de activos y devuelve el portafolio óptimo según un nivel máximo de riesgo y un peso máximo por activo.

- **URL pública:** `https://portfolio-optimizer-api-alpha.vercel.app`
- **Documentación interactiva (Swagger):** `https://portfolio-optimizer-api-alpha.vercel.app/docs`

## Uso

```bash
curl -X POST https://portfolio-optimizer-api-alpha.vercel.app/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/sample_returns.csv" \
  -F "risk_level=0.15" \
  -F "max_weight=0.15"
```

```json
{ "optimal_portfolio": { "SPY US Equity": 0.1, "FTEC US Equity": 0.0, "KOMP US Equity": 0.0,
  "QQQM US Equity": 0.15, "SOXX US Equity": 0.0, "FLCH US Equity": 0.0, "VUG US Equity": 0.15,
  "IAUM US Equity": 0.15, "FLIN US Equity": 0.15, "XLY US Equity": 0.0, "BIL US Equity": 0.15,
  "CEMB US Equity": 0.15 } }
```

| Parámetro | Tipo | Significado |
|---|---|---|
| `file` | CSV | Retornos diarios simples. Encabezado = tickers, una fila por fecha. La primera columna puede ser la fecha (como en el archivo de ejemplo). |
| `risk_level` | float > 0 | **Volatilidad anualizada máxima** del portafolio. `0.15` = 15 % anual. |
| `max_weight` | float en (0, 1] | Peso máximo por activo. |

Los pesos devueltos son ≥ 0 (sin ventas cortas), ≤ `max_weight` y suman 1.

### Errores

| Código | Cuándo |
|---|---|
| `400` | El CSV no se puede usar: no es UTF-8, valores no numéricos, tickers repetidos, más de 500 activos, un retorno menor a -100 %, valores que parecen precios en vez de retornos, o menos de 30 fechas con datos completos. |
| `413` | Archivo mayor a 5 MB. |
| `422` | Parámetros inválidos (`risk_level ≤ 0`, `max_weight` fuera de (0, 1], NaN o infinito), o restricciones imposibles: `max_weight × n_activos < 1`, o `risk_level` menor que la volatilidad mínima alcanzable (el mensaje dice cuál es). |

## Método de optimización y por qué

**Markowitz media-varianza, versión "máximo retorno con tope de volatilidad":**

```
maximizar    μᵀw
sujeto a     √(wᵀΣw) ≤ risk_level
             Σ wᵢ = 1
             0 ≤ wᵢ ≤ max_weight
```

- **Métrica de riesgo: volatilidad anualizada.** Es la medida que un cliente entiende ("este portafolio se mueve ±15 % al año"), es la que se usa para describir perfiles conservador / moderado / arriesgado, y hace que `risk_level` tenga una unidad clara.
- **Criterio de optimalidad: máximo retorno esperado dado ese riesgo.** Responde directo a la pregunta del enunciado: "dado el riesgo máximo que acepto, ¿qué portafolio me da más?". El resultado está sobre la frontera eficiente.
- **Por qué Markowitz y no Black-Litterman o CVaR:** Black-Litterman necesita *views* y pesos de mercado que el endpoint no recibe. CVaR (Uryasev) es mejor para colas gruesas, pero con ~2 años de datos diarios estima peor la cola que la varianza. Markowitz es transparente, rápido y el problema es convexo (objetivo lineal, restricción cuadrática convexa, cotas), así que el óptimo que encuentra el solver es el global.

### Decisiones para que sea robusto

1. **Covarianza con *shrinkage* de Ledoit-Wolf** en vez de la muestral. Con pocas fechas por activo la covarianza muestral es ruidosa y produce pesos inestables; Ledoit-Wolf la acerca a una matriz bien condicionada.
2. **Tres pasos, del más barato al más caro:** (a) si el portafolio de máximo retorno sin tope de riesgo (ordenar por retorno y llenar hasta `max_weight`, solución exacta del problema lineal) ya cumple `risk_level`, se devuelve tal cual, sin optimizador numérico. (b) Si no, se calcula el portafolio de mínima varianza con SLSQP; si su volatilidad supera `risk_level`, la solicitud es imposible y se responde `422` con la volatilidad mínima. (c) Si es posible, SLSQP maximiza el retorno con el tope de riesgo, partiendo del de mínima varianza (un punto factible), lo que hace la convergencia estable.
3. **Pesos limpios:** se eliminan restos numéricos del solver (< 1e-8) y, al redondear a 6 decimales, el residuo se asigna al peso mayor para que la suma sea exactamente 1.
4. **Fechas incompletas:** se descartan las filas con algún valor vacío (por ejemplo la primera fila del archivo de ejemplo), así todos los activos se miden en las mismas fechas.
5. **Anualización** con 252 días hábiles (configurable por variable de entorno).

### Limitaciones conocidas

- El retorno esperado es la media histórica, que es el insumo más ruidoso de Markowitz. Con más tiempo agregaría *shrinkage* del retorno (James-Stein) o Black-Litterman con el portafolio de mercado como *prior*.
- No hay costos de transacción ni restricciones por clase de activo.

## Arquitectura del código

```
app/
├── main.py                       # Entrypoint ASGI (create_app). Vercel y uvicorn cargan `app`.
├── config.py                     # Settings inmutables desde variables de entorno
├── api/                          # Capa HTTP: rutas, schemas, wiring de dependencias, mapeo de errores
├── services/portfolio_service.py # Caso de uso: CSV + restricciones → portafolio
├── domain/                       # Lógica pura, sin HTTP ni formatos de archivo
│   ├── models.py                 #   Value objects con sus invariantes
│   ├── estimators.py             #   Media y covarianza (Ledoit-Wolf) anualizadas
│   ├── optimizer.py              #   PortfolioOptimizer (Protocol) + MeanVarianceOptimizer
│   └── exceptions.py             #   Errores de dominio
└── infrastructure/csv_returns_parser.py  # Adaptador CSV → ReturnsMatrix
```

- Las dependencias apuntan hacia el dominio: `api → services → domain`, e `infrastructure → domain`. El dominio no conoce FastAPI ni el formato CSV.
- El servicio depende de dos puertos (`Protocol`): `ReturnsParser` y `PortfolioOptimizer`. Las implementaciones concretas se conectan en un solo lugar, `api/dependencies.py` (composition root), y las pruebas del servicio usan dobles falsos sin tocar archivos ni scipy.
- Los value objects validan sus invariantes al construirse (pesos, restricciones, matriz de retornos), así ningún dato inválido llega al optimizador.
- El optimizador está detrás del `Protocol PortfolioOptimizer`: agregar CVaR o Black-Litterman es otra clase, sin tocar la API.
- Los errores de dominio se traducen a HTTP en un solo lugar (`api/errors.py`).
- El cálculo (CPU) corre fuera del event loop con `run_in_threadpool`.

## Correr local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload       # http://127.0.0.1:8000/docs
pytest                              # 43 pruebas: parser, optimizador, servicio y API
ruff check . && ruff format --check . && mypy app
```

`data/sample_returns.csv` es **sintético** (mismo formato y tickers que el ejemplo del enunciado), generado con `scripts/generate_sample_returns.py`. No son datos reales de mercado.

## Despliegue

Vercel, como función Python (FastAPI detectado automáticamente, entrypoint `app/main.py`, configuración en `vercel.json`). Dependencias de runtime mínimas: FastAPI, numpy, scipy y python-multipart.

## Pregunta 2

La arquitectura propuesta para producción está en [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md).
