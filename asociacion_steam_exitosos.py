"""
==========================================================================
 REGLAS DE ASOCIACIÓN — Steam Games (juegos exitosos)
 Modelo: FP-Growth  |  Librería: mlxtend
==========================================================================

FLUJO COMPLETO:
  Transacciones → Matriz binaria → Itemsets frecuentes
  → Generación de reglas → Evaluación de métricas → Interpretación
"""

# ─────────────────────────────────────────────────────────────────────────
# 0. INSTALACIÓN (ejecutar una sola vez si no tienes mlxtend)
# ─────────────────────────────────────────────────────────────────────────
# pip install mlxtend pandas


import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules


# =========================================================================
# PASO 1 — TRANSACCIONES
# =========================================================================
# Cada fila del dataset representa un juego (= una "transacción").
# Los tags binarios (0/1) indican qué "ítems" tiene ese juego.
# Filtramos solo los juegos marcados como exitosos.
# =========================================================================

df = pd.read_csv("SteamGames_prepared.csv")

exitosos = df[df["Exitoso"] == 1].copy()

print("=" * 60)
print("PASO 1 — TRANSACCIONES")
print("=" * 60)
print(f"  Total de juegos en el dataset : {len(df):,}")
print(f"  Juegos exitosos (Exitoso == 1): {len(exitosos):,}")
print(f"  Porcentaje exitosos           : {len(exitosos)/len(df)*100:.1f}%")
print()


# =========================================================================
# PASO 2 — MATRIZ BINARIA
# =========================================================================
# Seleccionamos solo las columnas de tags (prefijo 'tag_').
# Convertimos a bool: True si el juego tiene ese tag, False si no.
#
# Además filtramos los tags que aparecen en al menos el 5% de los
# juegos exitosos. Esto elimina tags muy raros que no generarían
# reglas útiles y reduce el tiempo de cómputo.
#
# Umbral 5% = mínimo ~775 juegos deben tener ese tag.
# =========================================================================

tag_cols = [c for c in df.columns if c.startswith("tag_")]
matrix_all = exitosos[tag_cols].astype(bool)

MIN_SUPPORT_FILTER = 0.05   # tags que aparecen en ≥5% de los juegos exitosos

tag_freq = matrix_all.sum() / len(matrix_all)
tags_utiles = tag_freq[tag_freq >= MIN_SUPPORT_FILTER].index.tolist()

matrix = matrix_all[tags_utiles]

print("=" * 60)
print("PASO 2 — MATRIZ BINARIA")
print("=" * 60)
print(f"  Tags totales en el dataset    : {len(tag_cols)}")
print(f"  Tags con soporte ≥ {MIN_SUPPORT_FILTER*100:.0f}%         : {len(tags_utiles)}")
print(f"  Dimensión de la matriz final  : {matrix.shape[0]:,} filas × {matrix.shape[1]} columnas")
print()
print("  Top 10 tags más frecuentes (en juegos exitosos):")
top_tags = (matrix.sum() / len(matrix)).sort_values(ascending=False).head(10)
for tag, freq in top_tags.items():
    nombre = tag.replace("tag_", "").replace("_", " ")
    barra = "█" * int(freq * 30)
    print(f"    {nombre:<25} {freq*100:5.1f}%  {barra}")
print()


# =========================================================================
# PASO 3 — BÚSQUEDA DE ITEMSETS FRECUENTES (FP-Growth)
# =========================================================================
# FP-Growth construye un árbol comprimido del dataset para encontrar
# todas las combinaciones de tags que aparecen juntas con frecuencia.
#
# min_support: soporte mínimo para que un conjunto sea "frecuente".
#   - Valor bajo  → más itemsets, más reglas, pero más ruido
#   - Valor alto  → menos itemsets, reglas más robustas
#
# Aquí usamos 0.05 (5%): un conjunto de tags debe aparecer en al
# menos el 5% de los juegos exitosos para ser considerado frecuente.
# =========================================================================

MIN_SUPPORT = 0.05

print("=" * 60)
print("PASO 3 — ITEMSETS FRECUENTES (FP-Growth)")
print("=" * 60)
print(f"  Soporte mínimo: {MIN_SUPPORT*100:.0f}%")
print("  Ejecutando FP-Growth... ", end="", flush=True)

frequent_itemsets = fpgrowth(matrix, min_support=MIN_SUPPORT, use_colnames=True)
frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)

print("listo.")
print(f"  Itemsets frecuentes encontrados: {len(frequent_itemsets)}")
print()
print("  Distribución por tamaño del itemset:")
for size, count in frequent_itemsets["length"].value_counts().sort_index().items():
    print(f"    {size} tag(s): {count:>4} itemsets")
print()
print("  Top 5 itemsets de 2 tags más frecuentes:")
dobles = (
    frequent_itemsets[frequent_itemsets["length"] == 2]
    .sort_values("support", ascending=False)
    .head(5)
)
for _, row in dobles.iterrows():
    tags = " + ".join(i.replace("tag_", "") for i in row["itemsets"])
    print(f"    [{row['support']*100:.1f}%]  {tags}")
print()


# =========================================================================
# PASO 4 — GENERACIÓN DE REGLAS
# =========================================================================
# A partir de los itemsets frecuentes, se generan reglas del tipo:
#
#   antecedente → consecuente
#   {tag_A, tag_B} → {tag_C}
#
# Parámetro clave: min_threshold sobre la métrica 'lift'
#   - Lift > 1  → los tags aparecen juntos más de lo esperado por azar
#   - Lift = 1  → independientes (la regla no aporta información)
#   - Lift < 1  → se evitan mutuamente
#
# Usamos lift ≥ 1.2 como umbral mínimo para quedarnos con
# reglas que muestren una asociación real.
# =========================================================================

MIN_CONFIDENCE = 0.3   # la regla debe acertar al menos 30% de las veces
MIN_LIFT       = 1.2   # el lift mínimo para que la regla sea relevante

print("=" * 60)
print("PASO 4 — GENERACIÓN DE REGLAS")
print("=" * 60)

rules = association_rules(
    frequent_itemsets,
    metric="lift",
    min_threshold=MIN_LIFT
)

# Filtro adicional por confianza mínima
rules = rules[rules["confidence"] >= MIN_CONFIDENCE].copy()

# Limpieza: convertir frozensets a strings legibles
rules["antecedents_str"] = rules["antecedents"].apply(
    lambda x: " + ".join(i.replace("tag_", "").replace("_", " ") for i in sorted(x))
)
rules["consequents_str"] = rules["consequents"].apply(
    lambda x: " + ".join(i.replace("tag_", "").replace("_", " ") for i in sorted(x))
)

print(f"  Confianza mínima : {MIN_CONFIDENCE*100:.0f}%")
print(f"  Lift mínimo      : {MIN_LIFT}")
print(f"  Reglas generadas : {len(rules)}")
print()


# =========================================================================
# PASO 5 — EVALUACIÓN CON MÉTRICAS
# =========================================================================
# Las tres métricas principales para evaluar reglas de asociación:
#
#  • SUPPORT (soporte): % de transacciones que contienen A y C juntos.
#      Mide qué tan frecuente es la regla en el dataset.
#      Fórmula: P(A ∪ C)
#
#  • CONFIDENCE (confianza): de los juegos con A, ¿cuántos tienen C?
#      Mide la precisión de la regla (probabilidad condicional).
#      Fórmula: P(C | A) = P(A ∪ C) / P(A)
#
#  • LIFT: ¿La regla mejora sobre predecir C por azar?
#      Lift > 1 → A y C aparecen juntos MÁS de lo esperado por azar.
#      Fórmula: confidence / P(C)
# =========================================================================

print("=" * 60)
print("PASO 5 — EVALUACIÓN CON MÉTRICAS")
print("=" * 60)
print()

# ── 5a. Reglas con mayor LIFT (asociación más fuerte) ──────────────────
print("  [TOP 10 por LIFT — asociación más fuerte respecto al azar]")
print(f"  {'Antecedente':<30} {'→'} {'Consecuente':<25} {'Sup':>6} {'Conf':>6} {'Lift':>6}")
print("  " + "─" * 80)
top_lift = rules.sort_values("lift", ascending=False).head(10)
for _, r in top_lift.iterrows():
    print(f"  {r['antecedents_str']:<30} → {r['consequents_str']:<25} "
          f"{r['support']*100:5.1f}% {r['confidence']*100:5.1f}% {r['lift']:5.2f}x")
print()

# ── 5b. Reglas con mayor CONFIDENCE (más confiables) ───────────────────
print("  [TOP 10 por CONFIDENCE — reglas más precisas]")
print(f"  {'Antecedente':<30} {'→'} {'Consecuente':<25} {'Sup':>6} {'Conf':>6} {'Lift':>6}")
print("  " + "─" * 80)
top_conf = rules.sort_values("confidence", ascending=False).head(10)
for _, r in top_conf.iterrows():
    print(f"  {r['antecedents_str']:<30} → {r['consequents_str']:<25} "
          f"{r['support']*100:5.1f}% {r['confidence']*100:5.1f}% {r['lift']:5.2f}x")
print()

# ── 5c. Reglas con mayor SUPPORT (más frecuentes) ──────────────────────
print("  [TOP 10 por SUPPORT — reglas más frecuentes en el dataset]")
print(f"  {'Antecedente':<30} {'→'} {'Consecuente':<25} {'Sup':>6} {'Conf':>6} {'Lift':>6}")
print("  " + "─" * 80)
top_sup = rules.sort_values("support", ascending=False).head(10)
for _, r in top_sup.iterrows():
    print(f"  {r['antecedents_str']:<30} → {r['consequents_str']:<25} "
          f"{r['support']*100:5.1f}% {r['confidence']*100:5.1f}% {r['lift']:5.2f}x")
print()


# =========================================================================
# PASO 6 — INTERPRETACIÓN
# =========================================================================
# Análisis de las reglas más relevantes por categoría.
# =========================================================================

print("=" * 60)
print("PASO 6 — INTERPRETACIÓN")
print("=" * 60)
print()

# Resumen estadístico de las métricas
print("  Resumen estadístico de las reglas generadas:")
resumen = rules[["support", "confidence", "lift"]].describe()
resumen.index = ["count", "media", "std", "min", "25%", "50%", "75%", "max"]
print(resumen.round(3).to_string())
print()

# Regla estrella: mejor balance entre confianza y lift
rules["score"] = rules["confidence"] * rules["lift"]
mejor_regla = rules.sort_values("score", ascending=False).iloc[0]
print("  ★ Regla más balanceada (conf × lift):")
print(f"    {mejor_regla['antecedents_str']} → {mejor_regla['consequents_str']}")
print(f"    Soporte: {mejor_regla['support']*100:.1f}% | "
      f"Confianza: {mejor_regla['confidence']*100:.1f}% | "
      f"Lift: {mejor_regla['lift']:.2f}x")
print()
print("    Interpretación: Un juego exitoso que tenga los tags")
print(f"    [{mejor_regla['antecedents_str']}]")
print(f"    tiene un {mejor_regla['confidence']*100:.0f}% de probabilidad de también")
print(f"    tener [{mejor_regla['consequents_str']}],")
print(f"    lo cual es {mejor_regla['lift']:.1f}x más probable que por azar.")
print()

# Tags que más aparecen como consecuentes (los más "predichos")
print("  Tags que más aparecen como CONSECUENTES (los más implicados):")
todos_cons = [item for fset in rules["consequents"] for item in fset]
from collections import Counter
cons_count = Counter(todos_cons).most_common(8)
for tag, cnt in cons_count:
    nombre = tag.replace("tag_", "").replace("_", " ")
    print(f"    {nombre:<25} aparece en {cnt:>3} reglas como consecuente")
print()

# Tags que más aparecen como antecedentes (los más "predictores")
print("  Tags que más aparecen como ANTECEDENTES (los mejores predictores):")
todos_ant = [item for fset in rules["antecedents"] for item in fset]
ant_count = Counter(todos_ant).most_common(8)
for tag, cnt in ant_count:
    nombre = tag.replace("tag_", "").replace("_", " ")
    print(f"    {nombre:<25} aparece en {cnt:>3} reglas como antecedente")
print()


# =========================================================================
# EXPORTAR RESULTADOS
# =========================================================================
output_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
rules_export = rules[output_cols].sort_values("lift", ascending=False).copy()
rules_export.columns = ["antecedente", "consecuente", "soporte", "confianza", "lift"]
rules_export["soporte"]   = rules_export["soporte"].round(4)
rules_export["confianza"] = rules_export["confianza"].round(4)
rules_export["lift"]      = rules_export["lift"].round(4)

rules_export.to_csv("reglas_asociacion_exitosos.csv", index=False)
print("=" * 60)
print("  Resultados exportados → reglas_asociacion_exitosos.csv")
print(f"  Total de reglas en el archivo: {len(rules_export)}")
print("=" * 60)
