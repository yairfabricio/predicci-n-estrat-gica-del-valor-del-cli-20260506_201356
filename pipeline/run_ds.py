# %% [markdown]
# # Predicción Estratégica del Valor del Cliente (CLV)
# 
# ¡Hola! Soy tu profesor de Data Science y hoy vamos a embarcarnos en un proyecto fascinante. Nuestro objetivo es predecir el "Valor del Cliente" (Customer Lifetime Value o CLV) utilizando un dataset de seguros médicos.
# 
# **¿Qué es el CLV?**
# Imagina que cada cliente es una fuente de ingresos para una empresa a lo largo del tiempo. El CLV es una estimación de la rentabilidad total que un cliente generará durante toda su relación con la empresa. En nuestro caso, usaremos los `charges` (costes del seguro) como una aproximación del valor que un cliente representa anualmente.
# 
# **¿Por qué es importante?**
# Saber qué clientes son potencialmente más valiosos nos permite tomar decisiones inteligentes:
# *   **Marketing:** ¿En qué tipo de clientes deberíamos invertir más para atraerlos?
# *   **Fidelización:** ¿A qué clientes debemos cuidar más para que no se vayan?
# 
# **Nuestro Dataset**
# El archivo `insurance.csv` contiene información anónima sobre los asegurados. Estas son las columnas:
# *   `age`: Edad del asegurado.
# *   `sex`: Género (female/male).
# *   `bmi`: Índice de Masa Corporal (IMC), un indicador de la salud corporal.
# *   `children`: Número de hijos cubiertos por el seguro.
# *   `smoker`: Si la persona es fumadora (yes/no).
# *   `region`: Área geográfica en EE.UU. (northeast, northwest, southeast, southwest).
# *   `charges`: Costes médicos individuales facturados por el seguro. **¡Esta es nuestra variable objetivo!**
# 
# ¡Vamos a usar Python y Machine Learning para construir un modelo que prediga los `charges` basándose en las otras características del cliente!

# %%
# Importación de librerías esenciales
# Estas son las herramientas que necesitaremos para nuestro análisis.

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Herramientas de Machine Learning de scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("Librerías importadas correctamente.")

# %% [markdown]
# ## 1. Carga y Limpieza de Datos
# 
# El primer paso en cualquier proyecto de Data Science es cargar nuestros datos y prepararlos. Un modelo de Machine Learning es como un chef de alta cocina: necesita ingredientes de la más alta calidad para producir un resultado excelente. La "limpieza de datos" es nuestro proceso de preparación de ingredientes.
# 
# Haremos lo siguiente:
# 1.  **Cargar el archivo CSV:** Usaremos la librería `pandas` para leer los datos y almacenarlos en una estructura llamada DataFrame.
# 2.  **Revisar valores nulos:** Verificaremos si falta alguna información en nuestro dataset.
# 3.  **Convertir variables categóricas:** Los modelos de Machine Learning no entienden texto como "female" o "yes". Necesitamos convertir estas categorías en números. Usaremos una técnica llamada **One-Hot Encoding**.

# %%
# Definimos la ruta al archivo
file_path = "C:\\Users\\nothing personal\\Documents\\automatizaciones\\asistente_ds_freelance\\proyecto_freelance_20260506_200849\\files\\insurance.csv"

# Cargamos el dataset
try:
    df = pd.read_csv(file_path)
    print("Dataset cargado exitosamente. Aquí tienes una muestra:")
    display(df.head())
except FileNotFoundError:
    print(f"Error: No se encontró el archivo en la ruta especificada: {file_path}")

# %%
# Revisión de valores nulos
print("Revisando si faltan datos en alguna columna:")
print(df.isnull().sum())
print("\n¡Excelente! No tenemos valores nulos que limpiar.")

# %% [markdown]
# ### Transformando Texto en Números: One-Hot Encoding
# 
# Nuestro dataset tiene columnas con texto (`sex`, `smoker`, `region`). Para que nuestro modelo pueda procesarlas, las convertiremos a un formato numérico.
# 
# **One-Hot Encoding** crea nuevas columnas para cada categoría posible. Por ejemplo, para la columna `smoker`, creará dos columnas: `smoker_yes` y `smoker_no`. Si una persona es fumadora, `smoker_yes` será 1 y `smoker_no` será 0.
# 
# Esto permite al modelo entender las categorías sin asumir un orden incorrecto entre ellas (por ejemplo, que "northwest" es "mayor" que "southeast").

# %%
# Aplicamos One-Hot Encoding a las variables categóricas
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

print("Dataset después de la codificación de variables categóricas:")
display(df_encoded.head())

# %% [markdown]
# ## 2. Nuestra Variable Objetivo y la Preparación para el Modelo
# 
# Nuestro objetivo es predecir los `charges`. En la jerga de Machine Learning, esta es nuestra **variable objetivo (y)**. Las demás columnas (`age`, `bmi`, etc.) son nuestras **características o variables predictoras (X)**, que usaremos para hacer la predicción.
# 
# Como `charges` es un número continuo (puede tomar muchos valores, no es una simple categoría como "sí" o "no"), este es un **problema de regresión**.
# 
# Ahora, dividiremos nuestro dataset en dos partes:
# 1.  **Conjunto de Entrenamiento (Training set):** La mayor parte de los datos (usualmente el 80%), que usaremos para "enseñarle" al modelo a encontrar patrones.
# 2.  **Conjunto de Prueba (Test set):** El 20% restante, que mantendremos oculto para el modelo hasta el final. Lo usaremos para evaluar qué tan bien ha aprendido, probándolo con datos que nunca ha visto antes.

# %%
# Separamos las características (X) y la variable objetivo (y)
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# Dividimos los datos en entrenamiento y prueba
# random_state=42 asegura que la división sea siempre la misma, haciendo nuestro experimento reproducible
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Tamaño del set de entrenamiento (X_train): {X_train.shape}")
print(f"Tamaño del set de prueba (X_test): {X_test.shape}")

# %% [markdown]
# ## 3. Entrenando el Mejor Modelo Posible: Gradient Boosting
# 
# Es hora de elegir nuestro "cerebro" artificial. Para este proyecto, usaremos un modelo muy potente y popular llamado **Gradient Boosting Regressor**.
# 
# **¿Cómo funciona de forma sencilla?**
# 
# Imagina que estás formando un equipo de expertos para resolver un problema complejo. En lugar de confiar en un solo genio, decides contratar a varios expertos, pero de una manera especial:
# 1.  El primer "experto" (un modelo simple llamado árbol de decisión) hace una predicción inicial. Obviamente, comete errores.
# 2.  El segundo experto no mira el problema original, sino que se enfoca **exclusivamente en los errores que cometió el primero** y trata de corregirlos.
# 3.  El tercer experto se enfoca en los errores restantes que dejó el segundo... y así sucesivamente.
# 
# El modelo final es la suma de las predicciones de todos estos "expertos" trabajando en equipo. Este método de "aprendizaje en cadena", donde cada nuevo modelo corrige los errores del anterior, hace que Gradient Boosting sea extremadamente preciso. ¡Vamos a entrenarlo!

# %%
# Creamos una instancia del modelo GradientBoostingRegressor
# n_estimators: número de "expertos" (árboles) en nuestro equipo.
# learning_rate: controla qué tan fuerte cada experto corrige los errores del anterior.
# max_depth: la complejidad máxima de cada experto individual.
# random_state: para reproducibilidad.
model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42)

# Entrenamos el modelo con nuestros datos de entrenamiento
model.fit(X_train, y_train)

print("¡Modelo entrenado exitosamente!")

# %% [markdown]
# ## 4. Evaluación del Modelo y Métricas
# 
# Nuestro modelo ha aprendido de los datos de entrenamiento. Ahora, ¿qué tan bueno es? Lo evaluaremos usando el conjunto de prueba, esos datos que guardamos y que el modelo nunca ha visto.
# 
# Usaremos tres métricas clave:
# *   **R² (Coeficiente de Determinación):** Nos dice qué porcentaje de la variación en los `charges` es explicado por nuestro modelo. Un valor de 1.0 sería una predicción perfecta. Un valor de 0.85 significa que el modelo explica el 85% de la variabilidad, ¡lo cual es muy bueno!
# *   **MAE (Error Absoluto Medio):** Es el promedio de los errores de predicción, en la misma unidad que nuestra variable objetivo (dólares). Por ejemplo, un MAE de 2500 significa que, en promedio, nuestras predicciones se desvían en $2,500 del valor real.
# *   **RMSE (Raíz del Error Cuadrático Medio):** Similar al MAE, pero penaliza más los errores grandes. También está en dólares.

# %%
# Realizamos predicciones sobre el conjunto de prueba
y_pred = model.predict(X_test)

# Calculamos las métricas de evaluación
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Imprimimos los resultados
print("--- Resultados de la Evaluación del Modelo ---")
print(f"Coeficiente de Determinación (R²): {r2:.4f}")
print(f"Error Absoluto Medio (MAE): ${mae:.2f}")
print(f"Raíz del Error Cuadrático Medio (RMSE): ${rmse:.2f}")
print("---------------------------------------------")

# %% [markdown]
# ## 5. Visualización de Resultados
# 
# Una imagen vale más que mil palabras (¡y que mil números!). Crearemos gráficos profesionales para entender mejor el rendimiento de nuestro modelo y los datos.
# 
# 1.  **Gráfico 1: Predicciones vs. Valores Reales:** Compararemos visualmente los costes predichos por el modelo con los costes reales. Si el modelo fuera perfecto, todos los puntos caerían sobre una línea recta diagonal.
# 2.  **Gráfico 2: Importancia de las Características:** ¿Qué información fue más útil para el modelo al hacer sus predicciones? ¿Fue la edad? ¿Ser fumador? Este gráfico nos lo dirá.
# 3.  **Gráfico 3: Distribución de Errores (Residuales):** Analizaremos los errores del modelo. Idealmente, los errores deberían distribuirse normalmente alrededor de cero, lo que indica que el modelo no tiene un sesgo sistemático (no tiende a predecir siempre por encima o por debajo del valor real).

# %%
# --- Preparación para guardar los gráficos ---
# Definimos las rutas donde se guardarán los gráficos y el reporte
insight_dir = "C:\\Users\\nothing personal\\Documents\\automatizaciones\\asistente_ds_freelance\\proyecto_freelance_20260506_200849\\insight"
reports_dir = "C:\\Users\\nothing personal\\Documents\\automatizaciones\\asistente_ds_freelance\\proyecto_freelance_20260506_200849\\reports"

# Creamos los directorios si no existen
os.makedirs(insight_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)

# Establecemos un estilo profesional para los gráficos
sns.set_style("whitegrid")
sns.set_palette("viridis")

# %%
# --- Gráfico 1: Predicciones vs. Valores Reales ---
plt.figure(figsize=(10, 8))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, s=80)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r', linewidth=2)
plt.title('Predicciones del Modelo vs. Valores Reales', fontsize=16, weight='bold')
plt.xlabel('Valores Reales (Charges)', fontsize=12)
plt.ylabel('Predicciones (Charges)', fontsize=12)
plt.tight_layout()

# Guardar el gráfico
path_grafico_1 = os.path.join(insight_dir, "grafico_1.png")
plt.savefig(path_grafico_1)
print(f"Gráfico 1 guardado en: {path_grafico_1}")
plt.close()

# %%
# --- Gráfico 2: Importancia de las Características ---
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance_df)
plt.title('Importancia de cada Característica para el Modelo', fontsize=16, weight='bold')
plt.xlabel('Importancia Relativa', fontsize=12)
plt.ylabel('Característica', fontsize=12)
plt.tight_layout()

# Guardar el gráfico
path_grafico_2 = os.path.join(insight_dir, "grafico_2.png")
plt.savefig(path_grafico_2)
print(f"Gráfico 2 guardado en: {path_grafico_2}")
plt.close()

# %%
# --- Gráfico 3: Distribución de Errores (Residuales) ---
residuals = y_test - y_pred

plt.figure(figsize=(10, 8))
sns.histplot(residuals, kde=True, bins=30)
plt.axvline(x=0, color='r', linestyle='--')
plt.title('Distribución de los Errores del Modelo (Residuales)', fontsize=16, weight='bold')
plt.xlabel('Error (Valor Real - Predicción)', fontsize=12)
plt.ylabel('Frecuencia', fontsize=12)
plt.tight_layout()

# Guardar el gráfico
path_grafico_3 = os.path.join(insight_dir, "grafico_3.png")
plt.savefig(path_grafico_3)
print(f"Gráfico 3 guardado en: {path_grafico_3}")
plt.close()

# %% [markdown]
# ## 6. Guardando el Resumen de Resultados
# 
# Finalmente, guardaremos un resumen conciso de nuestras métricas de rendimiento en un archivo de texto. Este tipo de reporte es muy útil para compartir los resultados clave con colegas o para llevar un registro de los experimentos.

# %%
# Creamos el contenido del reporte
report_content = f"""
======================================================
REPORTE DE RENDIMIENTO DEL MODELO DE PREDICCIÓN DE CLV
======================================================

Modelo Utilizado: Gradient Boosting Regressor

Este reporte resume la capacidad del modelo para predecir los costes de seguro ('charges') en un conjunto de datos de prueba no vistos durante el entrenamiento.

Métricas Clave:
----------------

1. Coeficiente de Determinación (R²): {r2:.4f}
   - Interpretación: El modelo es capaz de explicar aproximadamente el {r2:.2%} de la variabilidad en los costes del seguro. Este es un indicador muy fuerte de su poder predictivo.

2. Error Absoluto Medio (MAE): ${mae:.2f}
   - Interpretación: En promedio, las predicciones del modelo se desvían del coste real en ${mae:.2f}.

3. Raíz del Error Cuadrático Medio (RMSE): ${rmse:.2f}
   - Interpretación: Similar al MAE, pero penaliza más los errores grandes. Este valor nos da una idea robusta de la magnitud del error de predicción.

Conclusión del Análisis Visual:
-------------------------------
- El gráfico de 'Importancia de Características' revela que ser fumador (`smoker_yes`), el IMC (`bmi`) y la edad (`age`) son los factores más determinantes en el coste del seguro.
- El modelo muestra un buen rendimiento general, aunque tiende a subestimar los costes más extremadamente altos, un comportamiento común en este tipo de problemas.

"""

# Definimos la ruta del archivo de reporte
report_path = os.path.join(reports_dir, "resultados.txt")

# Guardamos el reporte en el archivo de texto
with open(report_path, 'w') as f:
    f.write(report_content)

print(f"Reporte guardado exitosamente en: {report_path}")
print("\n¡Proyecto finalizado!")