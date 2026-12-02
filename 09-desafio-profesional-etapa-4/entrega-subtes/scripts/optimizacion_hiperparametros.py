#!/usr/bin/env python
"""Validacion cruzada temporal y busqueda de hiperparametros (GridSearchCV) para el caso subtes.

Cubre dos requisitos de la Etapa 3 de la consigna:
  - "Utiliza validacion cruzada para asegurar que el modelo no este sobreajustado"
  - "Realiza ajustes utilizando tecnicas como GridSearchCV para mejorar el rendimiento"

DECISION METODOLOGICA (no es un detalle de implementacion): la validacion cruzada es
TimeSeriesSplit, NUNCA KFold ni el cv=5 por defecto de GridSearchCV. Los datos son una serie
temporal: una validacion aleatoria entrenaria con dias posteriores para predecir dias
anteriores (fuga temporal), inflaria las metricas y contradiria la particion del trabajo
(entrenar con el pasado, evaluar sobre el futuro). Con TimeSeriesSplit cada fold entrena
con un tramo inicial y valida sobre el tramo inmediatamente posterior. Los cortes se hacen por
DIA (todas las estaciones de un mismo dia caen del mismo lado), ver TimeSeriesSplitPorDia.

ESCALA DEL SCORING: los modelos se entrenan sobre log1p(pax). Si GridSearchCV puntuara el
modelo "crudo", el neg_mean_absolute_error estaria en escala logaritmica y elegiria
hiperparametros que minimizan el error relativo, no el de pasajeros reales. Para que la
busqueda optimice la misma metrica que se publica (MAE en pasajeros) cada modelo se envuelve en
TransformedTargetRegressor(func=log1p, inverse_func=expm1): se entrena sobre log1p(pax) igual
que en el trabajo, pero predict() devuelve pasajeros, asi que scoring="neg_mean_absolute_error"
es MAE en pasajeros reales tanto en la CV como en 2026.

REGLA: el script reporta lo que da. Los hiperparametros actuales (elegidos a mano) estan
incluidos en cada grilla para que la comparacion sea justa; la grilla no se ajusta para que
"gane" la busqueda. No toca ninguna cifra publicada.

Particion: entrenamiento 2023-2025 (CV y busqueda), evaluacion final sobre ene-jun 2026.
Preprocesamiento reusado de scripts/reproducir_metricas.py (CAT, NUM, SEMILLA=42).

Uso:
  python scripts/optimizacion_hiperparametros.py                 # los tres modelos
  python scripts/optimizacion_hiperparametros.py --modelo gb     # ridge | rf | gb
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datasets"
SEMILLA = 42
N_SPLITS = 5

CAT = ["estacion", "linea", "grupo"]
NUM = ["dia_semana", "mes", "dia_del_anio", "semana", "feriado", "es_finde"]

# Hiperparametros actuales, elegidos a mano (los de reproducir_metricas.py)
ACTUALES = {
    "ridge": {"alpha": 1.0},
    "rf": {"n_estimators": 80, "max_depth": 20, "min_samples_leaf": 3},
    "gb": {"max_iter": 400, "learning_rate": 0.08, "max_leaf_nodes": 31},  # 31 = default de sklearn
}

# Grillas chicas; cada una contiene el valor actual.
GRILLAS = {
    "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    "rf": {"n_estimators": [80, 200], "max_depth": [10, 20, None], "min_samples_leaf": [1, 3, 10]},
    "gb": {"max_iter": [200, 400, 800], "learning_rate": [0.03, 0.08, 0.15],
           "max_leaf_nodes": [15, 31, 63]},
}
NOMBRES = {"ridge": "Ridge", "rf": "Random Forest", "gb": "Gradient Boosting"}
# Valores de referencia (MAE sobre 2026) obtenidos en la notebook 3, solo para comparar en la salida
PUBLICADO = {"ridge": 1344, "rf": 995, "gb": 906}


class TimeSeriesSplitPorDia(TimeSeriesSplit):
    """TimeSeriesSplit que corta por DIA y no por fila.

    El dataset tiene ~94 estaciones por dia. Un TimeSeriesSplit sobre filas podria dejar un
    mismo dia partido entre entrenamiento y validacion. Se aplica TimeSeriesSplit sobre los dias
    unicos (ordenados) y se traducen los cortes a indices de fila. Requiere que X este ordenado
    por fecha y que se pase el vector de fechas al construir el objeto.
    """

    def __init__(self, fechas, n_splits=N_SPLITS):
        super().__init__(n_splits=n_splits)
        self.fechas = np.asarray(fechas)

    def split(self, X, y=None, groups=None):
        dias, inverso = np.unique(self.fechas, return_inverse=True)  # dias ordenados
        for dtr, dte in TimeSeriesSplit(n_splits=self.n_splits).split(dias):
            yield np.where(np.isin(inverso, dtr))[0], np.where(np.isin(inverso, dte))[0]


# ----------------------------------------------------------------------------- utilidades
def ar(x, dec=0):
    """Formato regional: miles con punto, decimales con coma."""
    return f"{x:,.{dec}f}".replace(",", "@").replace(".", ",").replace("@", ".")


def cargar():
    d = pd.read_csv(DATOS / "modelado-dia-estacion.csv", parse_dates=["fecha"])
    d = d.sort_values(["fecha", "estacion"]).reset_index(drop=True)
    return d[d.anio.between(2023, 2025)].reset_index(drop=True), d[d.anio == 2026].reset_index(drop=True)


def armar_modelo(clave):
    """Pipeline de preprocesamiento + modelo, envuelto para entrenar en log1p y predecir pax."""
    if clave == "gb":
        # Igual que el trabajo: categoricas nativas en el GB. OrdinalEncoder da los mismos codigos
        # que category.cat.codes (orden alfabetico); categorias no vistas -> NaN (faltante).
        cod = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CAT)],
            remainder="passthrough")
        m = HistGradientBoostingRegressor(random_state=SEMILLA, categorical_features=[0, 1, 2])
    else:
        cod = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)],
            remainder="passthrough")
        m = (Ridge() if clave == "ridge"
             else RandomForestRegressor(n_jobs=1, random_state=SEMILLA))
    pipe = Pipeline([("cod", cod), ("m", m)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def con_params(clave, params):
    return armar_modelo(clave).set_params(**{f"regressor__m__{k}": v for k, v in params.items()})


def mae_cv(modelo, X, y, cv):
    """MAE por fold en pasajeros reales (cross_val_score devuelve el negativo)."""
    return -cross_val_score(modelo, X, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)


def mae_2026(modelo, Xtr, ytr, Xva, yva):
    modelo.fit(Xtr, ytr)
    return mean_absolute_error(yva, modelo.predict(Xva))


# ----------------------------------------------------------------------------- por modelo
def correr(clave, train, valid):
    nombre = NOMBRES[clave]
    X, y = train[CAT + NUM], train.pax
    Xv, yv = valid[CAT + NUM], valid.pax
    cv = TimeSeriesSplitPorDia(train.fecha.values)  # explicito: NO KFold ni cv=5

    print(f"\n{'#' * 8} {nombre} {'#' * 8}")
    print("Folds de la validacion cruzada temporal (por dia):")
    for i, (a, b) in enumerate(cv.split(X), 1):
        print(f"  fold {i}: entrena {train.fecha[a].min().date()} a {train.fecha[a].max().date()} "
              f"({len(a)} filas) | valida {train.fecha[b].min().date()} a {train.fecha[b].max().date()} "
              f"({len(b)} filas)")

    # 1) CV temporal de los hiperparametros actuales
    t0 = time.time()
    actual = con_params(clave, ACTUALES[clave])
    cv_act = mae_cv(actual, X, y, cv)
    t_cv = time.time() - t0
    print(f"\nCV temporal, hiperparametros actuales {ACTUALES[clave]}:")
    print("  MAE por fold (pax): " + " | ".join(ar(v) for v in cv_act))
    print(f"  media {ar(cv_act.mean())} | desvio {ar(cv_act.std())}   [{t_cv:.1f} s]")
    mae26_act = mae_2026(actual, X, y, Xv, yv)

    # 2) GridSearchCV con TimeSeriesSplit
    grilla = GRILLAS[clave]
    n_comb = int(np.prod([len(v) for v in grilla.values()]))
    print(f"\nGridSearchCV: {n_comb} combinaciones x {N_SPLITS} folds = {n_comb * N_SPLITS} ajustes")
    print(f"  grilla: {grilla}")
    gs = GridSearchCV(armar_modelo(clave),
                      {f"regressor__m__{k}": v for k, v in grilla.items()},
                      cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1, refit=True)
    t0 = time.time()
    gs.fit(X, y)
    t_gs = time.time() - t0
    mejores = {k.replace("regressor__m__", ""): v for k, v in gs.best_params_.items()}
    i = gs.best_index_
    cv_best = np.array([-gs.cv_results_[f"split{j}_test_score"][i] for j in range(N_SPLITS)])
    print(f"  tardo {t_gs:.1f} s")
    print(f"  mejores hiperparametros: {mejores}")
    print("  MAE por fold (pax): " + " | ".join(ar(v) for v in cv_best))
    print(f"  media {ar(cv_best.mean())} | desvio {ar(cv_best.std())}")

    # 3) MAE sobre 2026 del mejor (refit sobre todo 2023-2025)
    mae26_best = mean_absolute_error(yv, gs.predict(Xv))
    return {"clave": clave, "nombre": nombre, "actual": ACTUALES[clave], "mejor": mejores,
            "cv_act": cv_act, "cv_best": cv_best, "m26_act": mae26_act, "m26_best": mae26_best,
            "t_gs": t_gs, "t_cv": t_cv, "n_comb": n_comb}


def veredicto(a, b, tol=0.01):
    """Mejora / empata / empeora segun la variacion relativa (tolerancia 1 %)."""
    r = (b - a) / a
    if abs(r) <= tol:
        return "EMPATA"
    return "MEJORA" if r < 0 else "EMPEORA"


def comparacion(res):
    print("\n" + "=" * 100)
    print("COMPARACION FINAL: hiperparametros actuales vs mejores de la busqueda")
    print("MAE en pasajeros reales. CV = TimeSeriesSplit(5) sobre 2023-2025; 2026 = ene-jun 2026.")
    print("=" * 100)
    for r in res:
        print(f"\n{r['nombre']}")
        print(f"  actual : {r['actual']}")
        print(f"  mejor  : {r['mejor']}")
        print(f"  {'':<10}{'CV media':>12}{'CV desvio':>12}{'MAE 2026':>12}")
        print(f"  {'actual':<10}{ar(r['cv_act'].mean()):>12}{ar(r['cv_act'].std()):>12}{ar(r['m26_act']):>12}")
        print(f"  {'mejor':<10}{ar(r['cv_best'].mean()):>12}{ar(r['cv_best'].std()):>12}{ar(r['m26_best']):>12}")
        dcv = (r["cv_best"].mean() - r["cv_act"].mean()) / r["cv_act"].mean() * 100
        d26 = (r["m26_best"] - r["m26_act"]) / r["m26_act"] * 100
        print(f"  variacion CV: {dcv:+.1f} % ({veredicto(r['cv_act'].mean(), r['cv_best'].mean())}) | "
              f"variacion 2026: {d26:+.1f} % ({veredicto(r['m26_act'], r['m26_best'])})"
              .replace(".", ","))
        print(f"  MAE 2026 publicado (referencia): {ar(PUBLICADO[r['clave']])}")

    print("\nTabla resumen (MAE en pax)")
    print(f"{'modelo':<20}{'CV actual':>11}{'CV mejor':>10}{'2026 actual':>13}{'2026 mejor':>12}"
          f"{'veredicto 2026':>16}")
    for r in res:
        print(f"{r['nombre']:<20}{ar(r['cv_act'].mean()):>11}{ar(r['cv_best'].mean()):>10}"
              f"{ar(r['m26_act']):>13}{ar(r['m26_best']):>12}{veredicto(r['m26_act'], r['m26_best']):>16}")
    print("\nSobreajuste: compara 'CV actual' (tramos sucesivos de 2023-2025) con '2026 actual'.")
    print(f"Tiempos de busqueda: " + " | ".join(f"{r['nombre']} {r['t_gs']:.1f} s" for r in res))


def main():
    ap = argparse.ArgumentParser(description="CV temporal y GridSearchCV para el caso subtes.")
    ap.add_argument("--modelo", choices=["ridge", "rf", "gb"], help="correr un solo modelo")
    args = ap.parse_args()

    t_ini = time.time()
    train, valid = cargar()
    print(f"train 2023-2025: {len(train)} obs | valid 2026: {len(valid)} obs "
          f"({valid.fecha.min().date()} a {valid.fecha.max().date()})")
    print(f"Validacion cruzada: TimeSeriesSplit por dia, {N_SPLITS} folds (nunca KFold aleatorio).")
    claves = [args.modelo] if args.modelo else ["ridge", "rf", "gb"]
    res = [correr(c, train, valid) for c in claves]
    comparacion(res)
    print(f"\nTiempo total: {time.time() - t_ini:.1f} s")


if __name__ == "__main__":
    main()
