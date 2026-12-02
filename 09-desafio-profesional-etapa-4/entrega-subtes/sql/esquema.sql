-- =====================================================================
-- esquema.sql: DDL de la base analitica del caso subtes (SQLite)
--
-- Base: datasets/subtes.db (512 MB, no se versiona, esta en .gitignore).
-- Este archivo se obtiene con:
--     sqlite3 datasets/subtes.db .schema
-- y la base se reconstruye con:
--     python3 scripts/construir_base_sqlite.py
--
-- Esquema estrella: 3 tablas de hechos, 3 de dimension, 6 indices.
-- Cobertura: 2014-01-02 a 2026-06-30 (4.556 fechas distintas).
-- Hechos: flujo horario, flujo diario y modo de transporte. Dimensiones: estacion, calendario y tarifa.
-- =====================================================================


-- =====================================================================
-- TABLAS DE HECHOS
-- =====================================================================

-- Pasajeros por estacion, hora y dia. Grano fino. 6.740.008 filas.
CREATE TABLE "hecho_flujo_horario" (
"fecha" TEXT,
  "hora" INTEGER,
  "clave" TEXT,
  "linea" TEXT,
  "pax" INTEGER
);

-- Agregado diario de hecho_flujo_horario (por estacion y dia). 377.847 filas.
CREATE TABLE "hecho_flujo_diario" (
"fecha" TEXT,
  "clave" TEXT,
  "linea" TEXT,
  "pax" INTEGER
);

-- Serie SUBE mensual de colectivo, subte y tren (control de sustitucion modal). 164 filas.
CREATE TABLE "hecho_modo_transporte" (
"anio" INTEGER,
  "mes" INTEGER,
  "colectivo" REAL,
  "subte" REAL,
  "tren" REAL,
  "fuente" TEXT
);


-- =====================================================================
-- TABLAS DE DIMENSION
-- =====================================================================

-- Una fila por estacion normalizada: ubicacion, comuna y barrio (el donde de la demanda),
-- y perfil funcional. 86 filas.
CREATE TABLE "dim_estacion" (
"clave" TEXT,
  "nombre_oficial" TEXT,
  "lineas" TEXT,
  "lon" REAL,
  "lat" REAL,
  "comuna" TEXT,
  "comuna_exacta" INTEGER,
  "barrio" TEXT,
  "grupo_funcional" TEXT,
  "comuna_bocas" TEXT,
  "en_frontera" INTEGER,
  "perfil_pre" TEXT,
  "perfil_post" TEXT
);

-- Una fila por fecha: componentes de calendario, feriado, fin de semana y regimen. 4.556 filas.
CREATE TABLE "dim_calendario" (
"fecha" TEXT,
  "anio" INTEGER,
  "mes" INTEGER,
  "dia" INTEGER,
  "dia_semana" INTEGER,
  "dia_del_anio" INTEGER,
  "semana" INTEGER,
  "es_feriado" INTEGER,
  "es_finde" INTEGER,
  "regimen" TEXT
);

-- Tarifa nominal del boleto por anio y mes. 64 filas.
CREATE TABLE "dim_tarifa" (
"anio" INTEGER,
  "mes" INTEGER,
  "tarifa_nominal" REAL
);


-- =====================================================================
-- INDICES
-- =====================================================================

CREATE INDEX ix_fh_fecha ON hecho_flujo_horario(fecha);
CREATE INDEX ix_fh_clave ON hecho_flujo_horario(clave);
CREATE INDEX ix_fd_fecha ON hecho_flujo_diario(fecha);
CREATE INDEX ix_fd_clave ON hecho_flujo_diario(clave);
CREATE INDEX ix_cal_fecha ON dim_calendario(fecha);
CREATE UNIQUE INDEX ix_est_clave ON dim_estacion(clave);
