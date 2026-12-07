# Data Science

![Progreso](https://img.shields.io/badge/completados-9%2F9%20m%C3%B3dulos-brightgreen)
![Cursada](https://img.shields.io/badge/cursada-completa-brightgreen)
![Desafío](https://img.shields.io/badge/desaf%C3%ADo%20profesional-aprobado-brightgreen)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

Código, proyectos y apuntes de mi **Certificación en Data Science** (Digital House).
Especialización en Machine Learning, Aprendizaje no supervisado, Deep Learning (CNNs, RNNs) y desarrollo end-to-end de Inteligencia Artificial.

> Espacio abierto para conectar y compartir conocimiento.

## Apuntes consolidados

Apuntes teóricos de todo el programa, sintetizados y corregidos, en un solo documento:
**[manual/](manual/README.md)** — manual del programa, ordenado de lo más básico a lo más complejo: **67 capítulos en 10 partes**, con 45 diagramas y una referencia técnica de consulta. Partido en un archivo por parte; `APUNTES-DATA-SCIENCE.md` en la raíz queda como puntero al índice.

## Programa y avance

| # | Módulo | Unidades | Clases | Apuntes | Estado |
|---|--------|:--------:|:------:|:-------:|--------|
| 01 | [Introducción a Machine Learning](01-introduccion-a-machine-learning/) | 7 | 21 | [caps. 1-8, 10, 13-14](manual/01-fundamentos.md#parte-i--fundamentos) | ✅ Aprobado (7/7) |
| 02 | [Desafío Profesional DS — Etapas 1 y 2](02-desafio-profesional-etapas-1-y-2/) | 1 | 3 | [notebooks 1 y 2](09-desafio-profesional-etapa-4/entrega-subtes/notebooks/) | ✅ Aprobado (1/1) |
| 03 | [Modelado avanzado en Machine Learning](03-modelado-avanzado-en-machine-learning/) | 7 | 28 | [caps. 9, 11-12](manual/03-modelos-lineales.md#parte-iii--modelos-lineales) | ✅ Aprobado (7/7) |
| 04 | [Aprendizaje no supervisado](04-aprendizaje-no-supervisado/) | 6 | 31 | [caps. 15-23](manual/06-aprendizaje-no-supervisado.md#parte-vi--aprendizaje-no-supervisado) | ✅ Aprobado (6/6) |
| 05 | [Desafío Profesional DS — Etapa 3](05-desafio-profesional-etapa-3/) | 1 | 1 | [notebook 3](09-desafio-profesional-etapa-4/entrega-subtes/notebooks/03-modelado-machine-learning.ipynb) | ✅ Aprobado (1/1) |
| 06 | [Fundamentos de redes neuronales](06-fundamentos-de-redes-neuronales/) | 8 | 28 | [caps. 24-38](manual/07-redes-neuronales.md#parte-vii--redes-neuronales) | ✅ Completado (8/8) — teoría completa · 5 notebooks propios · evaluación final resuelta |
| 07 | [Fundamentos de Deep Learning](07-fundamentos-de-deep-learning/) | 7 | 33 | [caps. 39-45, 48-57](manual/08-deep-learning-con-frameworks.md#parte-ix--deep-learning-con-frameworks) | ✅ Aprobado (7/7) — teoría completa hasta autoencoders y GANs |
| 08 | [Gestión de proyectos de IA](08-gestion-de-proyectos-de-ia/) | 7 | 18 | [caps. 59-67](manual/10-gestion-de-proyectos-de-ia.md#parte-x--gestión-de-proyectos-de-ia-y-mlops) | ✅ Aprobado (7/7) — teoría completa · 7 notebooks documentados |
| 09 | [Desafío Profesional DS — Etapa 4](09-desafio-profesional-etapa-4/) | 1 | 1 | [notebook 4](09-desafio-profesional-etapa-4/entrega-subtes/notebooks/04-redes-neuronales.ipynb) | ✅ Aprobado (1/1) — [entrega final](09-desafio-profesional-etapa-4/entrega-subtes/) |
| | **Total** | **45** | **164** | | **9 de 9 aprobados** |

**El programa está completo: los nueve módulos están aprobados**, incluido el Desafío Profesional.

## Desafío Profesional: Subtes de Buenos Aires

El proyecto integrador analiza **140 millones de registros de molinetes** del subte de Buenos Aires
(2014 a 2026) para responder una pregunta: **dónde y cuándo se concentra la demanda, qué problemas
genera y qué se puede mejorar.** Recorre las cuatro etapas del programa, de la exploración a las redes
neuronales, sobre una base SQLite con esquema estrella.

- **La hora pico se mudó** de las 8 de la mañana a las 5 de la tarde, y la demanda está más concentrada que antes.
- **Faltan 311 millones de viajes** frente a un subte "sin pandemia", sobre todo en las estaciones de oficinas.
- **La tarifa casi no mueve la demanda**: si el pasaje sube un 10 %, los viajes bajan algo más del 1 %.
- **Los modelos clásicos ganan o empatan** contra las redes neuronales en las cuatro comparaciones.

> *La red no necesita más servicio. Necesita el mismo servicio, en otro momento.*

**[Ver la entrega completa →](09-desafio-profesional-etapa-4/entrega-subtes/)** notebooks, scripts, SQL y presentación.

> Este repositorio reúne **la cursada completa**: teoría, apuntes, notebooks de práctica, el manual del programa y la entrega final del Desafío Profesional.

## Estructura del repositorio

```
.
├── README.md                     ← este índice
├── APUNTES-DATA-SCIENCE.md       ← puntero al manual (ver manual/)
├── manual/                       ← manual del programa (67 capítulos, 10 partes)
├── requirements.txt              ← dependencias para reproducir el entorno
├── 01-introduccion-a-machine-learning/
│   ├── teoria/                   ← conversión a Markdown de las slides
│   │   └── material/             ← los PDF originales del curso
│   ├── notebooks/                ← ejercicios, prácticas y TP
│   └── datasets/                 ← datasets del módulo
├── 02-desafio-profesional-etapas-1-y-2/
│   ├── introduccion/  consigna/
├── 03-modelado-avanzado-en-machine-learning/
│   ├── teoria/  notebooks/  datasets/
├── 04-aprendizaje-no-supervisado/
│   ├── teoria/  notebooks/  datasets/
├── 05-desafio-profesional-etapa-3/   ← PDF de la consigna (notebook 3 en entrega-subtes/)
├── 06-fundamentos-de-redes-neuronales/
│   ├── teoria/  notebooks/
│   └── practica/evaluacion-final/    ← enunciado + notebook resuelta
├── 07-fundamentos-de-deep-learning/
│   ├── teoria/  notebooks/  datasets/
├── 08-gestion-de-proyectos-de-ia/
│   ├── teoria/  notebooks/            ← teoria de las unidades 2 a 6 y 7 notebooks
└── 09-desafio-profesional-etapa-4/   ← PDF de la consigna
    └── entrega-subtes/               ← entrega final: notebooks, scripts, SQL y presentación
```

Cada módulo con contenido tiene su propio `README.md` con el detalle de clases y materiales.

## Entorno

Los entornos virtuales (`.venv/`) y los datasets pesados (`*.zip`) **no se versionan**. Para reproducir el entorno:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Recomendado: **un único `.venv` en la raíz** del repo para todos los módulos (en vez de uno por ejercicio). La versión de Python sugerida está en [`.python-version`](.python-version).

Los datos del proyecto final no se versionan por su tamaño; cómo obtenerlos y reproducir el análisis está explicado en la sección [Cómo reproducirlo](09-desafio-profesional-etapa-4/entrega-subtes/README.md#cómo-reproducirlo) del README del proyecto.

## Convenciones

- Carpetas y archivos nuevos en `kebab-case`, sin acentos ni espacios.
- Cada slide del curso conserva su PDF original y una conversión `.md` al lado.
- Notebooks: un ejercicio = una carpeta con su notebook, dataset y `README.md`.

## Cierre

Nueve módulos, 164 clases, un manual de 67 capítulos y un proyecto integrador con datos reales.
Empezó con una regresión lineal y terminó con un autoencoder que mide cuánto cambió una ciudad.
Lo que más me llevo es una pregunta antes de cada modelo: **qué decisión va a ayudar a tomar**.

Si te sirve algo de este material, usalo. Y si querés charlar sobre datos, escribime por [LinkedIn](https://www.linkedin.com/in/licleonardo).

## Autoría y licencia

El manual (`manual/`), las resoluciones de los ejercicios y el proyecto final son trabajo propio y están bajo la licencia MIT de este repositorio. Las diapositivas, consignas, PDF y notebooks de "recurso descargable" son material del curso de Digital House: pertenecen a sus autores y no están cubiertos por esa licencia.
