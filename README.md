Este proyecto implementa un modelo de Machine Learning multiclase para predecir el nivel de obesidad (NObeyesdad) de una persona a partir de variables relacionadas con su estilo de vida, hábitos alimenticios y factores demográficos.

El flujo completo abarca desde la extracción de datos directamente desde una base de datos SQL Server, el análisis exploratorio (EDA), el preprocesamiento de datos, hasta el entrenamiento y evaluación del modelo Random Forest.

# ***Objetivo***

***Desarrollar un modelo capaz de clasificar a las personas en diferentes categorías de obesidad, tales como:***

Insufficient Weight

Normal Weight

Overweight Levels I & II

Obesity Types I, II & III

# ***Proceso General***

***Conexión y Extracción de Datos:***

Los datos se obtienen directamente desde SQL Server utilizando pyodbc, con autenticación de Windows.

***Análisis Exploratorio (EDA):***

Dimensiones, tipos de datos y valores nulos

Distribuciones numéricas y categóricas

Matriz de correlación

Detección de valores atípicos y duplicados

***Preprocesamiento:***

Conversión de variables categóricas a numéricas mediante diccionarios.

Estandarización de los valores numéricos con StandardScaler.

División en conjuntos de entrenamiento (80%) y prueba (20%).

***Entrenamiento del Modelo***

Se utilizó un Random Forest Classifier optimizado con los siguientes parámetros:

model = RandomForestClassifier(n_estimators=600, random_state=10, max_depth=300)
model.fit(X_train, y_train)

***Evaluación del Modelo***

Métricas utilizadas:

Accuracy (precisión global)

Recall (sensibilidad por clase)

Precision

F1-Score

Matriz de Confusión

# ***Resultados***

Accuracy en Entrenamiento: ~100%

Accuracy en Prueba: ~97–99% (dependiendo del dataset)

El modelo presenta una excelente capacidad de generalización, indicando que las variables seleccionadas explican correctamente la variabilidad en los niveles de obesidad.

