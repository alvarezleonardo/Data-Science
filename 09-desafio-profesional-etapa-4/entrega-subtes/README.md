# Desafío Profesional — Subtes de Buenos Aires

**Entrega final del Desafío Profesional de Data Science (Digital House) · ✅ Aprobado**

> **¿Dónde y cuándo se concentra la demanda del subte de Buenos Aires, qué problemas genera y qué se
> puede mejorar?**

Hoy el subte lleva un tercio menos de gente que antes de 2020, pero a ciertas horas va igual de lleno.
Este trabajo explica por qué, con **140 millones de registros de molinetes** de 2014 a junio de 2026,
y lo resuelve en las cuatro etapas del desafío: exploración, limpieza, machine learning y redes
neuronales.

## Hallazgos principales

| | Hallazgo |
|---|---|
| La hora pico se mudó | Pasó de las **8 de la mañana** (2019) a las **5 de la tarde** (2026). La demanda cayó, pero está más concentrada: el factor de punta subió de 2,15 a 2,44. |
| La semana dejó de ser plana | Los días hábiles perdieron un **42 %** de pasajeros y el fin de semana un 28 %. Lunes y viernes son los que más se vaciaron: se perdió el viaje a la oficina. |
| Faltan 311 millones de viajes | Un Random Forest entrenado con 2014-2019 estima el subte "sin pandemia": la brecha es de **311 M de viajes (29,4 %)**. |
| Tres tipos de estación | El clustering de perfiles horarios separa estaciones **receptoras, emisoras y mixtas**. 14 de las 15 estaciones de oficinas caen en las receptoras. |
| El cuello de botella | **Constitución**: 8.960 pasajeros en una sola hora, a las 8 de la mañana. Es de las pocas estaciones donde la mañana sigue mandando. |
| La tarifa casi no mueve la demanda | Elasticidad de **−0,14**: si el pasaje sube un 10 %, los viajes bajan algo más del 1 %. |
| El subte de hoy es otro | El autoencoder muestra que el subte de 2026 se parece **menos** al de 2019 que el de la cuarentena. |
| Clásicos contra redes | En las cuatro comparaciones, el modelo clásico **gana o empata**: Gradient Boosting (MAE 810) le gana al MLP (929), y en el resto hay empate. |
| Predicción | **116 millones** de pasajeros para julio a diciembre de 2026. |

> **Conclusión:** la red no necesita más servicio. Necesita el mismo servicio, en otro momento.

## Contenido

| Carpeta | Qué hay |
|---|---|
| [`consigna/`](consigna/) | El enunciado del caso de negocio. |
| [`notebooks/`](notebooks/) | Las cuatro notebooks, una por etapa, con sus resultados. |
| [`scripts/`](scripts/) | Seis scripts de Python que acompañan a las notebooks. |
| [`sql/`](sql/) | El esquema estrella de la base SQLite y las consultas de análisis. |
| [`presentacion/`](presentacion/) | La presentación final (19 diapositivas). |

### Notebooks

| # | Notebook | Etapa | Qué hace |
|---|---|---|---|
| 1 | [Exploración visual](notebooks/01-exploracion-visual-de-los-datos.ipynb) | Etapa 1 | Hipótesis H1 a H6, curvas horarias y semanales, y la detección de tres años con día y mes cruzados en las fechas. |
| 2 | [Limpieza y transformación](notebooks/02-limpieza-y-transformacion.ipynb) | Etapa 2 | Unifica seis formatos de archivo, normaliza las 86 estaciones y carga la base SQLite sin perder un solo pasajero. |
| 3 | [Modelado con machine learning](notebooks/03-modelado-machine-learning.ipynb) | Etapa 3 | Random Forest y Gradient Boosting, contrafactual sin pandemia, clustering de estaciones, cuellos de botella, regresión tarifa-demanda y PCA. |
| 4 | [Redes neuronales](notebooks/04-redes-neuronales.ipynb) | Etapa 4 | MLP con embeddings y autoencoder, comparados tarea por tarea contra los modelos clásicos. Corre en CPU con semillas fijas, así que es reproducible. |

### Scripts

| Script | Para qué sirve |
|---|---|
| `etl_agregado_horario.py` | Lee los ~14 GB de CSV crudos y los resume por estación y hora. |
| `construir_base_sqlite.py` | Arma `datasets/subtes.db` con el esquema estrella. |
| `analisis_picos_y_cuellos.py` | Calcula horas pico, factor de punta y cuellos de botella. |
| `regresion_tarifa_demanda.py` | Estima la elasticidad de la demanda frente a la tarifa. |
| `optimizacion_hiperparametros.py` | Busca los hiperparámetros de los modelos de la Etapa 3. |
| `prediccion_jul_dic_2026.py` | Genera la predicción diaria por estación del segundo semestre de 2026. |

### Base de datos: esquema estrella

```
                 dim_calendario
                       │
   dim_estacion ── hecho_flujo_horario ── dim_tarifa
                  hecho_flujo_diario
                  hecho_modo_transporte
```

Los **hechos** son lo que crece todos los días: pasajeros por hora (6,7 millones de filas) y por día.
Las **dimensiones** los describen: 86 estaciones, el calendario con feriados y las tarifas. SQLite se
eligió porque viene con Python y no necesita servidor.

## Cómo reproducirlo

Los datos no están en el repo: la base pesa 509 MB y los CSV crudos unos 17 GB, muy por encima del
límite de GitHub. Las notebooks se pueden leer con todos sus resultados; para volver a correrlas:

1. Descargar los datos de molinetes del portal de datos abiertos de la Ciudad de Buenos Aires en
   `entrega-subtes/datasets/`.
2. Crear el entorno: `pip install -r requirements.txt`.
3. Correr `scripts/etl_agregado_horario.py` y después `scripts/construir_base_sqlite.py`.
4. Abrir las notebooks en orden.

**Stack:** Python · pandas · scikit-learn · statsmodels · PyTorch · SQLite · matplotlib/seaborn

[← Volver al módulo 09](../README.md) · [← Volver al índice](../../README.md)
