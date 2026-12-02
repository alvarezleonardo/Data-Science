-- ============================================================================
-- Caso Subtes — consultas analiticas sobre subtes.db
--
-- La base la construye scripts/construir_base_sqlite.py, con esquema en estrella:
--
--   hecho_flujo_horario (fecha, hora, clave, linea, pax)   6,7 millones de filas
--   hecho_flujo_diario  (fecha, clave, linea, pax)           378 mil filas
--   dim_estacion        (clave, comuna, barrio, grupo_funcional, lon, lat, ...)
--   dim_calendario      (fecha, anio, mes, dia_semana, es_feriado, regimen, ...)
--   dim_tarifa          (anio, mes, tarifa_nominal)
--   hecho_modo_transporte (anio, mes, colectivo, subte, tren)
--
-- Las consultas estan agrupadas en tres bloques:
--   A. Transformaciones y documentacion del dato
--   B. Los hallazgos del trabajo, reproducidos en SQL
--   C. Controles de calidad
--
-- Los resultados del bloque B se comparan contra los de pandas en la notebook
-- 02-limpieza-y-transformacion.ipynb: si difieren, hay un error en alguno de los dos.
-- ============================================================================


-- ============================================================================
-- BLOQUE A — Transformaciones y documentacion del dato
-- ============================================================================

-- A1. Padron de estaciones: como quedo cada una despues de normalizar
--     Incluye la validacion cruzada de comuna: punto-en-poligono contra la
--     mayoria de las bocas de acceso.
SELECT clave,
       nombre_oficial,
       lineas,
       grupo_funcional,
       comuna,
       barrio,
       CASE WHEN comuna_exacta = 0 THEN 'cae en borde'  END AS nota_geo,
       CASE WHEN comuna_bocas IS NULL THEN 'bocas sin dato'
            WHEN comuna <> comuna_bocas THEN 'DIFIERE de las bocas: ' || comuna_bocas
            WHEN en_frontera = 1 THEN 'frontera, coincide'
       END AS validacion_comuna
FROM dim_estacion
ORDER BY comuna, clave;


-- A2. Cuantas estaciones por comuna, y cuanto flujo concentra cada una
--     Responde el donde de la pregunta central: la Comuna 1 (el microcentro)
--     concentra el mayor numero de estaciones y una parte desproporcionada del flujo.
SELECT e.comuna,
       COUNT(DISTINCT e.clave)                                    AS estaciones,
       SUM(f.pax)                                                 AS pax_total,
       ROUND(100.0 * SUM(f.pax) / SUM(SUM(f.pax)) OVER (), 1)     AS porcentaje
FROM hecho_flujo_diario f
JOIN dim_estacion e USING (clave)
JOIN dim_calendario c USING (fecha)
WHERE c.anio = 2019
GROUP BY e.comuna
ORDER BY pax_total DESC;


-- A3. Clasificacion de regimen por fecha, con el volumen de cada periodo
--     Los cortes salen de los quiebres de la serie, no del calendario administrativo.
SELECT c.regimen,
       MIN(c.fecha) AS desde,
       MAX(c.fecha) AS hasta,
       COUNT(DISTINCT c.fecha) AS dias,
       SUM(f.pax)   AS pax,
       ROUND(SUM(f.pax) * 1.0 / COUNT(DISTINCT c.fecha), 0) AS pax_por_dia
FROM hecho_flujo_diario f
JOIN dim_calendario c USING (fecha)
GROUP BY c.regimen
ORDER BY desde;


-- ============================================================================
-- BLOQUE B — Los hallazgos, reproducidos en SQL
-- ============================================================================

-- B1. EL HALLAZGO CENTRAL: el indice de los bordes de la semana.
--     Compara lunes y viernes contra el promedio de martes a jueves, dentro del
--     mismo anio y el mismo grupo de estaciones. Al normalizar contra el propio
--     anio, la medida es inmune a la caida general de pasajeros.
--
--     Si el indice baja, la semana dejo de ser plana: es la firma del trabajo hibrido.
WITH promedio_por_dia AS (
    SELECT c.anio,
           e.grupo_funcional,
           c.dia_semana,
           AVG(pax_dia) AS pax_promedio
    FROM (
        SELECT f.fecha, f.clave, SUM(f.pax) AS pax_dia
        FROM hecho_flujo_diario f
        GROUP BY f.fecha, f.clave
    ) d
    JOIN dim_calendario c ON c.fecha = d.fecha
    JOIN dim_estacion   e ON e.clave = d.clave
    WHERE c.dia_semana <= 4            -- solo dias habiles
      AND c.es_feriado = 0             -- los feriados distorsionan el patron semanal
      AND c.mes <= 6                   -- ene-jun: 2026 esta publicado solo hasta junio
      AND c.anio <> 2020               -- anio de restricciones, no de comportamiento
    GROUP BY c.anio, e.grupo_funcional, c.dia_semana
)
SELECT anio,
       grupo_funcional,
       ROUND(AVG(CASE WHEN dia_semana IN (0, 4) THEN pax_promedio END) /
             AVG(CASE WHEN dia_semana IN (1, 2, 3) THEN pax_promedio END), 4) AS indice_bordes
FROM promedio_por_dia
WHERE grupo_funcional IN ('oficinas', 'residencial')
GROUP BY anio, grupo_funcional
ORDER BY grupo_funcional, anio;


-- B2. Asimetria territorial: variacion por grupo entre 2019 y 2026.
--     Se promedia por dia habil en lugar de sumar, porque enero-junio de 2019
--     tiene 126 dias habiles y el de 2026 tiene 129: comparar totales le daria
--     a 2026 una ventaja de mas del 2% que no tiene que ver con el fenomeno.
WITH por_dia AS (
    SELECT c.anio, e.grupo_funcional, f.fecha, SUM(f.pax) AS pax
    FROM hecho_flujo_diario f
    JOIN dim_calendario c USING (fecha)
    JOIN dim_estacion   e USING (clave)
    WHERE c.anio IN (2019, 2026) AND c.mes <= 6
      AND c.dia_semana <= 4 AND c.es_feriado = 0
    GROUP BY c.anio, e.grupo_funcional, f.fecha
),
promedios AS (
    SELECT grupo_funcional,
           AVG(CASE WHEN anio = 2019 THEN pax END) AS pax_2019,
           AVG(CASE WHEN anio = 2026 THEN pax END) AS pax_2026
    FROM por_dia
    GROUP BY grupo_funcional
)
SELECT grupo_funcional,
       ROUND(pax_2019, 0) AS promedio_2019,
       ROUND(pax_2026, 0) AS promedio_2026,
       ROUND(100.0 * (pax_2026 / pax_2019 - 1), 1) AS variacion_pct
FROM promedios
ORDER BY variacion_pct;


-- B3. Participacion de cada franja horaria, por grupo y regimen.
--     Mide la FORMA del perfil, no el nivel: cada franja se expresa como
--     porcentaje del total diario de su propio grupo y periodo.
WITH franjas AS (
    SELECT c.regimen,
           e.grupo_funcional,
           CASE WHEN h.hora BETWEEN  7 AND  9 THEN '2 pico manana'
                WHEN h.hora BETWEEN 10 AND 11 THEN '3 media manana'
                WHEN h.hora BETWEEN 12 AND 14 THEN '4 mediodia'
                WHEN h.hora BETWEEN 15 AND 16 THEN '5 media tarde'
                WHEN h.hora BETWEEN 17 AND 19 THEN '6 pico tarde'
                WHEN h.hora BETWEEN 20 AND 22 THEN '7 noche'
                ELSE '1 otra' END AS franja,
           SUM(h.pax) AS pax
    FROM hecho_flujo_horario h
    JOIN dim_calendario c USING (fecha)
    JOIN dim_estacion   e USING (clave)
    WHERE c.dia_semana <= 4 AND c.es_feriado = 0 AND c.regimen <> 'pandemia'
    GROUP BY c.regimen, e.grupo_funcional, franja
)
SELECT grupo_funcional,
       franja,
       ROUND(100.0 * SUM(CASE WHEN regimen = 'pre-pandemia' THEN pax END) /
             SUM(SUM(CASE WHEN regimen = 'pre-pandemia' THEN pax END))
                 OVER (PARTITION BY grupo_funcional), 2) AS pct_pre,
       ROUND(100.0 * SUM(CASE WHEN regimen = 'nuevo regimen' THEN pax END) /
             SUM(SUM(CASE WHEN regimen = 'nuevo regimen' THEN pax END))
                 OVER (PARTITION BY grupo_funcional), 2) AS pct_post
FROM franjas
GROUP BY grupo_funcional, franja
ORDER BY grupo_funcional, franja;


-- B4. Ranking de estaciones por caida, con el puesto que ocupaban antes.
--     Usa RANK() para ver si las estaciones de mayor flujo son las que mas cayeron.
WITH por_estacion AS (
    SELECT e.clave, e.grupo_funcional, e.comuna,
           AVG(CASE WHEN c.anio = 2019 THEN d.pax END) AS pax_2019,
           AVG(CASE WHEN c.anio = 2026 THEN d.pax END) AS pax_2026
    FROM (SELECT fecha, clave, SUM(pax) AS pax FROM hecho_flujo_diario GROUP BY fecha, clave) d
    JOIN dim_calendario c USING (fecha)
    JOIN dim_estacion   e USING (clave)
    WHERE c.anio IN (2019, 2026) AND c.mes <= 6
      AND c.dia_semana <= 4 AND c.es_feriado = 0
    GROUP BY e.clave, e.grupo_funcional, e.comuna
)
SELECT clave, grupo_funcional, comuna,
       ROUND(pax_2019, 0) AS pax_2019,
       ROUND(pax_2026, 0) AS pax_2026,
       ROUND(100.0 * (pax_2026 / pax_2019 - 1), 1) AS variacion_pct,
       RANK() OVER (ORDER BY pax_2019 DESC) AS puesto_por_volumen_2019,
       RANK() OVER (ORDER BY (pax_2026 / pax_2019)) AS puesto_por_caida
FROM por_estacion
WHERE pax_2019 IS NOT NULL AND pax_2026 IS NOT NULL
ORDER BY variacion_pct
LIMIT 20;


-- B5. Serie mensual con variacion interanual y media movil de tres meses.
--     LAG() sobre la misma serie evita tener que auto-unir la tabla.
WITH mensual AS (
    SELECT c.anio, c.mes, SUM(f.pax) AS pax
    FROM hecho_flujo_diario f
    JOIN dim_calendario c USING (fecha)
    GROUP BY c.anio, c.mes
)
SELECT anio, mes, pax,
       LAG(pax, 12) OVER (ORDER BY anio, mes) AS pax_hace_un_anio,
       ROUND(100.0 * (pax * 1.0 / LAG(pax, 12) OVER (ORDER BY anio, mes) - 1), 1)
           AS variacion_interanual_pct,
       ROUND(AVG(pax) OVER (ORDER BY anio, mes ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 0)
           AS media_movil_3m
FROM mensual
ORDER BY anio, mes;


-- B6. Tarifa contra demanda, con la advertencia incorporada.
--     La correlacion que surge de aca NO es una elasticidad: la tarifa nominal
--     crece de forma monotona por inflacion, asi que captura la tendencia
--     temporal y no el efecto del precio. Para medir elasticidad hay que
--     deflactar por IPC, que no esta disponible en el material del caso.
WITH mensual AS (
    SELECT c.anio, c.mes, SUM(f.pax) AS pax
    FROM hecho_flujo_diario f
    JOIN dim_calendario c USING (fecha)
    WHERE c.anio BETWEEN 2014 AND 2019
    GROUP BY c.anio, c.mes
)
SELECT m.anio, m.mes, m.pax, t.tarifa_nominal,
       ROUND(100.0 * (t.tarifa_nominal / LAG(t.tarifa_nominal) OVER (ORDER BY m.anio, m.mes) - 1), 1)
           AS aumento_tarifa_pct,
       ROUND(m.pax * 1.0 / t.tarifa_nominal, 0) AS pax_por_peso_de_tarifa
FROM mensual m
JOIN dim_tarifa t ON t.anio = m.anio AND t.mes = m.mes
ORDER BY m.anio, m.mes;


-- B7. El subte contra el colectivo: control de sustitucion modal.
--     Si la gente se hubiera pasado al colectivo, el indice del colectivo
--     estaria por encima de 100 en los anios recientes. Esta por debajo.
WITH base AS (
    SELECT colectivo, subte, tren
    FROM hecho_modo_transporte
    WHERE anio = 2019 AND mes BETWEEN 3 AND 9
),
totales AS (
    SELECT anio,
           SUM(colectivo) AS colectivo, SUM(subte) AS subte, SUM(tren) AS tren
    FROM hecho_modo_transporte
    WHERE mes BETWEEN 3 AND 9
    GROUP BY anio
)
SELECT t.anio,
       ROUND(100.0 * t.colectivo / (SELECT SUM(colectivo) FROM base), 1) AS indice_colectivo,
       ROUND(100.0 * t.subte     / (SELECT SUM(subte)     FROM base), 1) AS indice_subte,
       ROUND(100.0 * t.tren      / (SELECT SUM(tren)      FROM base), 1) AS indice_tren,
       ROUND(100.0 * t.subte / (t.colectivo + t.subte + t.tren), 2)      AS participacion_subte
FROM totales t
WHERE t.anio IN (2019, 2023, 2024, 2025, 2026)
ORDER BY t.anio;


-- ============================================================================
-- BLOQUE C — Controles de calidad
-- ============================================================================

-- C1. Dias faltantes en la serie.
--     Compara contra un calendario generado con una CTE recursiva, de modo que
--     el control no depende de que el dia falte tambien en dim_calendario.
WITH RECURSIVE calendario(dia) AS (
    SELECT '2014-01-01'
    UNION ALL
    SELECT date(dia, '+1 day') FROM calendario WHERE dia < '2026-06-30'
)
SELECT cal.dia AS fecha_faltante,
       CASE CAST(strftime('%w', cal.dia) AS INTEGER)
            WHEN 0 THEN 'domingo' WHEN 1 THEN 'lunes'   WHEN 2 THEN 'martes'
            WHEN 3 THEN 'miercoles' WHEN 4 THEN 'jueves' WHEN 5 THEN 'viernes'
            ELSE 'sabado' END AS dia_de_semana
FROM calendario cal
LEFT JOIN (SELECT DISTINCT fecha FROM hecho_flujo_diario) f ON f.fecha = cal.dia
WHERE f.fecha IS NULL
ORDER BY cal.dia;


-- C2. Integridad referencial: filas de hechos sin su dimension.
--     Deberia devolver cero en las tres columnas.
SELECT (SELECT COUNT(*) FROM hecho_flujo_diario f
         LEFT JOIN dim_estacion e USING (clave) WHERE e.clave IS NULL)   AS diario_sin_estacion,
       (SELECT COUNT(*) FROM hecho_flujo_diario f
         LEFT JOIN dim_calendario c USING (fecha) WHERE c.fecha IS NULL)  AS diario_sin_fecha,
       (SELECT COUNT(*) FROM hecho_flujo_horario h
         LEFT JOIN dim_estacion e USING (clave) WHERE e.clave IS NULL)   AS horario_sin_estacion;


-- C3. Coherencia entre los dos hechos: el diario tiene que ser la suma del horario.
SELECT COUNT(*) AS fechas_con_diferencia
FROM (
    SELECT d.fecha,
           SUM(d.pax) AS total_diario,
           (SELECT SUM(h.pax) FROM hecho_flujo_horario h WHERE h.fecha = d.fecha) AS total_horario
    FROM hecho_flujo_diario d
    GROUP BY d.fecha
)
WHERE total_diario <> total_horario;


-- C4. Dias con flujo anormalmente bajo: candidatos a paro, obra o cierre parcial.
--     Compara cada dia contra la mediana de su propio dia de la semana y anio,
--     usando NTILE para ubicarlo en la distribucion.
WITH diario AS (
    SELECT c.fecha, c.anio, c.dia_semana, c.es_feriado, SUM(f.pax) AS pax
    FROM hecho_flujo_diario f
    JOIN dim_calendario c USING (fecha)
    GROUP BY c.fecha, c.anio, c.dia_semana, c.es_feriado
),
con_referencia AS (
    SELECT *,
           AVG(pax) OVER (PARTITION BY anio, dia_semana) AS pax_tipico,
           NTILE(100) OVER (PARTITION BY anio ORDER BY pax) AS percentil
    FROM diario
)
SELECT fecha, anio, dia_semana, es_feriado, pax,
       ROUND(pax_tipico, 0) AS pax_tipico_del_dia,
       ROUND(100.0 * (pax / pax_tipico - 1), 1) AS desvio_pct
FROM con_referencia
WHERE pax < 0.55 * pax_tipico
  AND es_feriado = 0
  AND anio NOT IN (2020, 2021)        -- en pandemia esto seria la regla, no la excepcion
ORDER BY desvio_pct
LIMIT 25;


-- C5. Estaciones con serie incompleta: las que no cubren todo el periodo.
--     Detecta aperturas y cierres, que hay que tratar aparte porque un cero
--     por estacion inexistente no es lo mismo que una caida de demanda.
SELECT e.clave,
       e.grupo_funcional,
       MIN(f.fecha) AS primer_dia,
       MAX(f.fecha) AS ultimo_dia,
       COUNT(DISTINCT f.fecha) AS dias_con_dato,
       (SELECT COUNT(DISTINCT fecha) FROM hecho_flujo_diario) AS dias_de_la_serie,
       ROUND(100.0 * COUNT(DISTINCT f.fecha) /
             (SELECT COUNT(DISTINCT fecha) FROM hecho_flujo_diario), 1) AS cobertura_pct
FROM hecho_flujo_diario f
JOIN dim_estacion e USING (clave)
GROUP BY e.clave, e.grupo_funcional
HAVING cobertura_pct < 95
ORDER BY cobertura_pct;
