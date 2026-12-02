#!/usr/bin/env python
"""Regenera datasets/prediccion-jul-dic-2026.csv: la prediccion diaria por estacion de julio a
diciembre de 2026.

Metodo (el mismo modelo de la notebook 3):
  - Modelo: Gradient Boosting (HistGradientBoostingRegressor) con categoricas nativas, mismos
    hiperparametros y variables que la notebook 3 (max_iter=400, learning_rate=0.08, SEMILLA=42).
  - Entrenamiento: todo el regimen actual, de enero de 2023 a junio de 2026, sobre log1p(pax).
  - Proyeccion: cada combinacion estacion-linea-grupo presente en 2026, para cada dia del 1 de julio al
    31 de diciembre de 2026, con las variables de calendario (feriados nacionales con `holidays`).
  - La salida es expm1 de la prediccion.

Entrada: datasets/modelado-dia-estacion.csv (lo genera la notebook 3 desde la base analitica
datasets/subtes.db, con las 86 claves de estacion normalizadas).
Salida: datasets/prediccion-jul-dic-2026.csv con las columnas fecha, estacion, linea, grupo, pred.

Es el mismo calculo que la tarea 2 de scripts/reproducir_metricas.py, que ademas compara el
resultado contra las cifras publicadas.

Uso:
  python scripts/prediccion_jul_dic_2026.py
"""
import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datasets"
SEMILLA = 42

CAT = ["estacion", "linea", "grupo"]
NUM = ["dia_semana", "mes", "dia_del_anio", "semana", "feriado", "es_finde"]


def como_categoria(X, referencia=None):
    X = X.copy()
    for c in CAT:
        X[c] = X[c].astype("category")
        if referencia is not None:
            X[c] = X[c].cat.set_categories(referencia[c].cat.categories)
    return X


def main():
    d = pd.read_csv(DATOS / "modelado-dia-estacion.csv", parse_dates=["fecha"])
    d["log_pax"] = np.log1p(d.pax)
    train = d[(d.fecha <= "2026-06-30") & (d.anio >= 2023)]

    ultimas = d[d.anio == 2026].drop_duplicates(["estacion", "linea", "grupo"])[CAT]
    fechas = pd.date_range("2026-07-01", "2026-12-31")
    fut = ultimas.merge(pd.DataFrame({"fecha": fechas}), how="cross")
    fer = holidays.Argentina(years=2026)
    fut["dia_semana"] = fut.fecha.dt.dayofweek
    fut["mes"] = fut.fecha.dt.month
    fut["dia_del_anio"] = fut.fecha.dt.dayofyear
    fut["semana"] = fut.fecha.dt.isocalendar().week.astype(int)
    fut["feriado"] = fut.fecha.dt.date.map(lambda x: 1 if x in fer else 0)
    fut["es_finde"] = (fut.dia_semana >= 5).astype(int)
    print(f"entrena con {len(train)} obs; proyecta {len(fut)} filas "
          f"({ultimas.estacion.nunique()} estaciones x {len(fechas)} dias)")

    tr_cat = como_categoria(train[CAT + NUM])
    fu_cat = como_categoria(fut[CAT + NUM], tr_cat)
    gb = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.08, random_state=SEMILLA,
        categorical_features=[tr_cat.columns.get_loc(c) for c in CAT])
    gb.fit(tr_cat, train.log_pax)
    fut["pred"] = np.expm1(gb.predict(fu_cat))

    salida = DATOS / "prediccion-jul-dic-2026.csv"
    fut[["fecha", "estacion", "linea", "grupo", "pred"]].to_csv(salida, index=False)
    meses = (fut.groupby("mes").pred.sum() / 1e6).round(2).to_dict()
    print(f"guardado {salida.name}: {len(fut):,} filas".replace(",", "."))
    print(f"total jul-dic 2026: {fut.pred.sum() / 1e6:.2f} millones | por mes (M): {meses}")


if __name__ == "__main__":
    main()
