# Data Cleaning — From raw data to trustworthy decisions

**ML-5.4-01 | Data Preparation & EDA | Milton Valle Lora**

> ¿Cómo podemos confiar en una predicción si todavía no sabemos si los datos representan correctamente la realidad?

## 01 — Introduction & Context

Imagina que trabajas en una empresa que ofrece cursos en línea. El equipo de atención quiere identificar estudiantes que podrían necesitar apoyo antes de abandonar un curso. Disponemos de registros semanales de actividad: minutos de estudio, sesiones y estado de participación. Un modelo podría aprender que quienes estudian poco necesitan ayuda. Pero ¿qué ocurre si la plataforma deja de registrar minutos cuando falla la conexión? ¿Y si una importación repite los registros de algunos estudiantes? El modelo podría aprender patrones del sistema de registro, no del comportamiento humano.

Data Cleaning es el conjunto de decisiones y transformaciones que permiten detectar, investigar y tratar defectos de calidad en los datos, preservando su significado. No es una operación estética ni una garantía de verdad: una tabla sin celdas vacías puede estar completamente equivocada. La calidad depende del uso previsto.

En una empresa, los errores pueden traducirse en intervenciones innecesarias, personas que no reciben apoyo, estimaciones sesgadas y retrabajo. Un ingeniero aporta valor al detectar estas causas, cuantificar su impacto y comunicar qué incertidumbre permanece. A veces la mejor solución es reparar la fuente, no modificar la tabla.

El flujo que seguiremos es **Inspect → Diagnose → Decide → Transform → Validate**. Conservaremos los datos originales para poder comparar y reproducir decisiones. EDA (Exploratory Data Analysis) y limpieza se retroalimentan: una distribución extraña puede revelar un error; una limpieza puede cambiar la distribución y exigir una nueva inspección.

## 02 — Learning Objectives

Al terminar podrás explicar la utilidad de limpiar datos, inspeccionar una tabla sin modificarla, distinguir ausencia de cero, comparar eliminación e imputación, identificar duplicados según la unidad de observación, normalizar categorías con reglas justificadas, validar cambios y explicar por qué el aprendizaje de parámetros de limpieza debe respetar la separación entrenamiento/prueba. Objetivo final: nivel 4; leer este capítulo no demuestra todavía ese nivel.

## 03 — Prerequisites: aprender las herramientas en contexto

Una **observación** es aquello que representa una fila; una **variable** es una característica registrada en una columna. En nuestro caso una fila debería representar un estudiante en una semana. El identificador del estudiante por sí solo no es único: una persona puede aparecer varias semanas. Una clave compuesta (`student_id`, `week`) identifica la unidad esperada.

Python permite almacenar valores en listas (`[30, 45, 0]`) y asociar nombres a valores con diccionarios (`{"minutes": [30, 45, 0]}`). Pandas convierte un diccionario de listas de igual longitud en una tabla, llamada `DataFrame`. Una `Series` es una secuencia unidimensional con etiquetas (por ejemplo una columna). NumPy proporciona operaciones numéricas y `np.nan`, un marcador especial de ausencia en datos numéricos. `None` es un objeto de Python que representa ausencia; `pd.NA` es otro marcador de Pandas. No son idénticos, pero `isna()` permite detectar los tres en contextos apropiados. Una cadena vacía o un código como `-999` no se considera automáticamente ausente: necesita una regla de dominio.

```python
import pandas as pd
import numpy as np
```

`import` carga una biblioteca; `as` define un alias. En Jupyter, ejecuta una celda con Shift+Enter. Las variables permanecen en memoria mientras el kernel está activo. Ejecutar las celdas fuera de orden puede generar resultados engañosos; reiniciar y ejecutar todo es una buena comprobación.

## 04 — Conceptual Foundations: un caso que acompañará toda la lección

### Dataset de ejemplo (18 filas, sintético)

Todos los registros son ficticios. `row_id` identifica una fila importada, no un evento de negocio. La fuente declara una fila por estudiante y semana, minutos y sesiones no negativos, y estados `active`, `inactive`, `paused`. Un cero puede ser legítimo. Los estados se refieren a la inscripción, no a un diagnóstico personal. No existe un target de abandono en este ejemplo.

| row_id | student_id | week | minutes | sessions | status |
|---:|---|---:|---:|---:|---|
| 1 | S01 | 1 | 30 | 2 | Active |
| 2 | S02 | 1 | 45 | 3 | active |
| 3 | S03 | 1 | NA | 2 | ACTIVE |
| 4 | S04 | 1 | 0 | 0 | Inactive |
| 5 | S05 | 1 | 60 | 4 |  Active  |
| 6 | S06 | 1 | 90 | 5 | active |
| 7 | S07 | 1 | 20 | 1 | paused |
| 8 | S08 | 1 | 40 | 2 | active |
| 9 | S09 | 1 | 300 | 6 | active |
| 10 | S10 | 1 | NA | 1 | active |
| 11 | S11 | 1 | 25 | 2 | inactive |
| 12 | S12 | 1 | 35 | 2 | paused |
| 13 | S01 | 2 | 50 | 3 | active |
| 14 | S02 | 2 | 55 | 3 | active |
| 15 | S05 | 1 | 60 | 4 |  Active  |
| 16 | S08 | 1 | 70 | 2 | active |
| 17 | S13 | 1 | -10 | 1 | active |
| 18 | S14 | 1 | 15 | 1 | unknown |

```python
records = [('S01', 1, 30, 2, 'Active'), ('S02', 1, 45, 3, 'active'),
           ('S03', 1, None, 2, 'ACTIVE'), ('S04', 1, 0, 0, 'Inactive'),
           ('S05', 1, 60, 4, ' Active '), ('S06', 1, 90, 5, 'active'),
           ('S07', 1, 20, 1, 'paused'), ('S08', 1, 40, 2, 'active'),
           ('S09', 1, 300, 6, 'active'), ('S10', 1, None, 1, 'active'),
           ('S11', 1, 25, 2, 'inactive'), ('S12', 1, 35, 2, 'paused'),
           ('S01', 2, 50, 3, 'active'), ('S02', 2, 55, 3, 'active'),
           ('S05', 1, 60, 4, ' Active '), ('S08', 1, 70, 2, 'active'),
           ('S13', 1, -10, 1, 'active'), ('S14', 1, 15, 1, 'unknown')]

df = pd.DataFrame(records, columns=["student_id", "week", "minutes", "sessions", "status"])

df.insert(0, "row_id", range(1, len(df) + 1))

raw = df.copy(deep=True)
```

### 4.1 — Inspección antes de actuar

Antes de tocar una celda, pregunta: ¿qué representa una fila?, ¿qué unidades usamos?, ¿qué valores permite la fuente?, ¿qué identificadores deberían ser únicos?, ¿qué datos necesito para el objetivo? Sin estas respuestas, una regla aparentemente correcta puede destruir información.

```python
print(df.shape)             # (18, 6): rows, columns
print(df.head())            # First five rows
print(df.tail())            # Last five rows
print(df.sample(5, random_state=42))
df.info()                   # Types and non-null counts
print(df.describe())        # Numeric summaries
print(df['status'].value_counts(dropna=False))
```

`shape` es un atributo, no una función. `head()` y `tail()` muestran extremos de la tabla; `sample()` ofrece otra perspectiva reproducible mediante una semilla. Ninguna muestra garantiza detectar todos los defectos. `info()` revela tipos y conteos no nulos; `describe()` resume cantidad, media, desviación estándar, cuartiles y extremos de variables numéricas. No interpreta si un valor es válido: un identificador numérico también puede tener media, pero esta carece de sentido. En este ejemplo el mínimo de minutos es -10: la regla del dominio lo invalida. El máximo 300 merece investigación, pero no es automáticamente erróneo.

### 4.2 — Missing Values: ausencia no es cero

Un dato faltante significa que no disponemos de una observación para esa variable. Puede faltar porque un sensor o servicio falló, porque alguien decidió no responder, porque el dato no aplica o porque una unión de tablas no encontró coincidencia. El mecanismo importa: si la ausencia se concentra en un grupo, eliminarlo puede alterar la población representada.

En la tabla S03 y S10 tienen minutos ausentes; S04 tiene cero registrado. Sustituir los ausentes por cero convertiría incertidumbre en una afirmación de inactividad. En una empresa eso puede producir alertas injustificadas.

```python
missing = df.isna()
counts = missing.sum()
rates = counts / len(df) * 100

print(pd.DataFrame({'count': counts, 'percent': rates}))
print(df.loc[df['minutes'].isna()])
```

`isna()` genera una máscara booleana (True/False) del mismo tamaño. `sum()` cuenta los True por columna; `len(df)` es el número de filas. `.loc[mask]` selecciona filas que cumplen una condición. La tasa de ausencia de minutos es 2/18 × 100 = 11.11% en los datos originales. El denominador debe declararse: después de retirar duplicados o excluir registros inválidos cambiará.

### 4.3 — Duplicate Records: igualdad no equivale a redundancia

Un duplicado exacto repite todos los campos relevantes de una observación. Un duplicado de clave repite el identificador esperado, aunque los demás valores difieran. En nuestro ejemplo las filas 5 y 15 son iguales salvo `row_id`; las filas 8 y 16 comparten clave pero discrepan en minutos. S01 aparece en semanas distintas y ambas observaciones son válidas.

```python
key = ['student_id', 'week']
fields = ['student_id', 'week', 'minutes', 'sessions', 'status']

print(df.loc[df.duplicated(subset=fields, keep=False)])
print(df.loc[df.duplicated(subset=key, keep=False)])
```

`subset` indica las columnas que definen igualdad; `keep=False` marca todos los miembros de cada grupo. Con `keep='first'` se marca solo lo posterior a la primera aparición. La posición de una fila no demuestra que sea la versión más reciente o correcta. La duplicación puede sobrerrepresentar a un estudiante, inflar conteos y permitir que copias de una misma observación aparezcan en entrenamiento y prueba.

### 4.4 — Data Inconsistencies: formato, dominio y significado

`Active`, `ACTIVE` y ` Active ` son variantes de una categoría según el contrato de la fuente. Una inconsistencia de formato puede fragmentar una categoría en varias, afectar agregaciones y generar variables artificiales en un modelo. Un valor fuera del dominio (`unknown`) exige investigación; no podemos convertirlo en `inactive` por conveniencia. Una temperatura negativa podría ser válida en otro contexto; minutos de estudio negativos no lo son aquí. Un tipo de dato correcto tampoco garantiza un significado correcto.

```python
normalized = df['status'].astype('string').str.strip().str.lower()
allowed = ['active', 'inactive', 'paused']

invalid_status = normalized.notna() & ~normalized.isin(allowed)
invalid_minutes = df['minutes'].lt(0)
print(df.loc[invalid_status | invalid_minutes])
```

`str.strip()` elimina espacios en extremos; `str.lower()` convierte a minúsculas. `astype('string')` usa el tipo de texto nullable de Pandas. `isin()` comprueba pertenencia; `~` niega, `&` combina condiciones con AND y `|` con OR. Para condiciones de Series se usan estos operadores, no `and`/`or`. La normalización solo es correcta si el dominio confirma equivalencia; no debe aplicarse indiscriminadamente a identificadores sensibles a mayúsculas.

## 05 — Why & When: elegir una estrategia de tratamiento

| Estrategia | Cuándo considerar | Riesgo / validación |
|---|---|---|
| Recuperar de la fuente | Existe un registro confiable | Verificar clave, fecha y procedencia |
| Eliminar fila (`dropna`) | Ausencia impide el uso y pérdida aceptable | Medir pérdida total y por grupos |
| Imputar media | Variable aproximadamente simétrica, sin extremos dominantes | Reduce variabilidad; comprobar distribución |
| Imputar mediana | Variable asimétrica o con extremos | No recupera el valor real; comprobar subgrupos |
| Categoría explícita de ausencia | Ausencia tiene significado operativo | No confundir con categoría real |
| Conservar ausencia | El método posterior la admite y tiene sentido | Comprobar compatibilidad y documentar |
| Retirar duplicado exacto | Contrato y procedencia confirman redundancia | Conservar trazabilidad y contar removidos |
| Aislar conflicto de clave | No existe evidencia para elegir una versión | Solicitar resolución a la fuente |

La media de n observaciones válidas es su suma dividida por n. La mediana es el valor central después de ordenar (promedio de los dos centrales si n es par). En una distribución con cola derecha, la media suele desplazarse hacia los valores grandes. La mediana es más robusta, no universalmente mejor. Imputar por una constante reduce la variación observada y puede alterar correlaciones; un indicador de ausencia puede ser útil si el patrón estará disponible en producción. Nunca imputes un target desconocido como si fuera una etiqueta real.

## 06 — Worked Example: de la inspección a una decisión defendible

En el caso sintético asumimos que el contrato de la fuente confirma que la fila 15 es una repetición de importación. No existe información para resolver las filas 8 y 16. Separamos ambas del conjunto analítico, conservándolas para investigación. También aislamos la fila 17 por minutos negativos y la 18 por estado no permitido. No son datos destruidos: quedan en un conjunto de revisión. Es una decisión ilustrativa, no una política universal.

```python
work = raw.copy(deep=True)
work['status'] = work['status'].astype('string').str.strip().str.lower()
repeat = work.duplicated(subset=fields, keep='first')
repeated = work.loc[repeat].copy()
work = work.loc[~repeat].copy()
conflict = work.duplicated(subset=key, keep=False)
invalid = work['minutes'].lt(0) | ~work['status'].isin(allowed)
quarantine = work.loc[conflict | invalid].copy()
work = work.loc[~(conflict | invalid)].copy()
print(len(raw), len(repeated), len(quarantine), len(work))
```

Resultado esperado: 18 originales, 1 repetido, 4 en revisión y 13 disponibles. La reconciliación de filas es 18 = 1 + 4 + 13. Todavía hay dos valores ausentes; no los hemos resuelto por accidente. Los 11 minutos válidos son 30, 45, 0, 60, 90, 20, 300, 25, 35, 50 y 55. Su suma es 710, media 64.55 y mediana 45. El valor 300 explica parte de la diferencia; no se elimina sin evidencia.

```python
print(work['minutes'].mean(), work['minutes'].median())
print(work['minutes'].isna().sum())
comparison = work.assign(
    minutes_mean=work['minutes'].fillna(work['minutes'].mean()),
    minutes_median=work['minutes'].fillna(work['minutes'].median())
)
print(comparison.loc[work['minutes'].isna(), ['student_id', 'minutes', 'minutes_mean', 'minutes_median']])
```

`fillna()` devuelve una Series con los ausentes reemplazados; `assign()` crea columnas en una nueva tabla. Comparar estrategias sin sobrescribir los originales permite observar sus efectos. En este ejemplo, eliminar las dos filas reduciría el conjunto disponible de 13 a 11 (15.38%). Imputar conserva las filas pero introduce estimaciones. Si los registros faltan por una caída del servicio, el análisis de ausencia por semana o grupo es importante antes de elegir. No podemos inferir el mecanismo solo mirando dos celdas.

## 07 — Python Implementation: validar y evitar leakage

Para un análisis descriptivo ilustrativo, podríamos usar la mediana y conservar un indicador de ausencia. No confundas esta demostración con el preprocesamiento de un modelo.

```python
clean = work.copy()
clean['minutes_was_missing'] = clean['minutes'].isna()
clean['minutes'] = clean['minutes'].fillna(clean['minutes'].median())
assert len(raw) == len(repeated) + len(quarantine) + len(clean)
assert not clean.duplicated(subset=key).any()
assert clean['minutes'].notna().all()
assert clean['minutes'].ge(0).all()
assert clean['status'].isin(allowed).all()
assert clean.loc[clean['student_id'].eq('S04'), 'minutes'].eq(0).all()
```

`assert` detiene la ejecución si una condición no se cumple. `any()` pregunta si al menos un elemento es True; `all()` si todos lo son. Estas pruebas verifican reglas explícitas, no demuestran que las imputaciones sean verdaderas. También debemos comparar distribuciones y tasas por grupos antes y después.

**Data leakage:** si queremos evaluar un modelo con datos no vistos, calcular la mediana usando también el conjunto de prueba introduce información de ese conjunto en el entrenamiento. La separación debe preceder al ajuste de parámetros aprendidos. Si varias filas pertenecen a la misma persona, el split debe respetar el objetivo: por estudiante para generalizar a personas nuevas, o cronológico para predecir el futuro. Resolver duplicados y conflictos de procedencia antes de dividir ayuda a evitar contaminación entre conjuntos. Las reglas fijas de formato pueden aplicarse de forma consistente sin aprender estadísticas de prueba.

```python
# Illustrative split by student; not a model evaluation.
train = work.loc[~work['student_id'].isin(['S02', 'S10'])].copy()
test = work.loc[work['student_id'].isin(['S02', 'S10'])].copy()
train_median = train['minutes'].median()
assert pd.notna(train_median)
train['minutes'] = train['minutes'].fillna(train_median)
test['minutes'] = test['minutes'].fillna(train_median)
```

En proyectos reales, `SimpleImputer` y `Pipeline` de scikit-learn permiten formalizar el ajuste (`fit`) y la aplicación (`transform`). Los estudiaremos en sus competencias correspondientes; aquí importa entender el principio.

## 08 — Practical Applications

En salud, un resultado de laboratorio ausente no es un resultado negativo; en comercio, una transacción repetida puede ser una compra real o una duplicación de ingestión; en encuestas, una respuesta omitida puede concentrarse en un grupo; en mantenimiento, una lectura extrema puede ser precisamente la señal de una avería. En todos los casos, la unidad de observación, la procedencia y el objetivo determinan la decisión. El profesional debe poder explicar el impacto sobre métricas, población y decisiones, no solo entregar una tabla sin nulos.

## 09 — Common Mistakes

| Error | Alternativa profesional |
|---|---|
| Empezar con `dropna()` | Inspeccionar y cuantificar primero |
| Considerar cero como ausencia | Consultar significado y reglas de fuente |
| Eliminar por ID de persona | Definir la clave de la observación |
| Elegir arbitrariamente un conflicto | Aislar y resolver con evidencia |
| Tratar todo extremo como error | Investigar límites y contexto |
| Imputar antes del split | Ajustar solo con entrenamiento |
| Sobrescribir datos originales | Preservar raw y reconciliar cambios |
| Validar solo que el código corre | Comprobar reglas y efectos estadísticos |

## 10 — Key Takeaways

Data Cleaning es una disciplina de razonamiento sobre la calidad y el significado de datos. Inspecciona antes de modificar; distingue ausencia, redundancia e inconsistencia; cuantifica el impacto; conserva trazabilidad; valida las decisiones y evita leakage. En L01 practicarás la inspección sobre más de 600 filas sin limpiar todavía: detectar y diagnosticar son habilidades distintas de transformar. Los tratamientos se profundizarán en los siguientes laboratorios.

## 11 — References & further reading

- Pandas, [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html): estructuras e inspección.
- Pandas, [Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html): marcadores y operaciones de ausencia.
- Pandas, [DataFrame.duplicated](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html): semántica de subset y keep.
- Scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html): preprocesamiento y leakage.
- James et al., *An Introduction to Statistical Learning with Applications in Python*: fundamentos estadísticos y evaluación de modelos.

Material original; ejemplos sintéticos. Referencias para ampliar, no texto reproducido. Alcance: no incluye imputación multivariante, teoría formal de mecanismos de ausencia ni pipelines completos.
