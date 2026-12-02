# Semana 6 · Evaluación del desempeño de modelos de IA

**Curso** · Fundamentos Matemáticos y Estadísticos para IA  
**Script** · [evaluacion_modelos_ia_semana6.py](./evaluacion_modelos_ia_semana6.py)

El script simula la detección de anomalías de red y muestra cómo seleccionar un clasificador con validación cruzada, evaluarlo en una prueba reservada y comparar sus resultados con una línea base. Las anomalías representan el 5 % de los eventos.

## Instalación y ejecución

La demostración se verificó con **Python 3.12** y **scikit-learn 1.8.0**. Abre una terminal en la carpeta donde guardaste el script. Los datos se generan durante la ejecución y el reporte se imprime en la terminal.

### macOS y Linux

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install scikit-learn==1.8.0
.venv/bin/python evaluacion_modelos_ia_semana6.py
~~~

### Windows (PowerShell)

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install scikit-learn==1.8.0
.\.venv\Scripts\python.exe evaluacion_modelos_ia_semana6.py
~~~

Si aparece `ModuleNotFoundError: No module named 'sklearn'`, ejecuta el comando de instalación con el mismo intérprete de `.venv` que usas para correr el script.

## Qué hace el script

1. **Genera los datos y reserva la prueba.** `make_classification` crea 2.000 eventos sintéticos con ocho características. La etiqueta `1` representa una anomalía y la etiqueta `0` un evento normal. La división estratificada conserva la proporción de clases. El conjunto de desarrollo contiene 1.600 eventos y 80 anomalías. La prueba contiene 400 eventos y 20 anomalías.
2. **Compara dos modelos en desarrollo.** La regresión logística se ejecuta en un `Pipeline` con `StandardScaler`. El escalador aprende sus parámetros solo con el bloque de entrenamiento de cada partición. El árbol de decisión tiene profundidad máxima de cuatro. Ambos modelos se evalúan sobre las mismas cinco particiones estratificadas.
3. **Selecciona por F1 medio.** El F1 de la clase positiva es la media armónica de la precisión y la sensibilidad. El script muestra la media y la desviación estándar del F1 entre particiones. La semilla 42 se usa para generar los datos, repartirlos y configurar la validación cruzada y el árbol.
4. **Evalúa en la prueba reservada.** Reentrena el modelo elegido con los 1.600 eventos de desarrollo y lo evalúa sobre los 400 eventos de prueba. En esa misma prueba evalúa un `DummyClassifier` que siempre predice la clase mayoritaria. La selección del modelo se cierra antes de consultar la prueba.

## Resultados verificados

### Validación cruzada en desarrollo

| Modelo | F1 medio | Desviación estándar |
| --- | ---: | ---: |
| Regresión logística | 0,024 | 0,047 |
| Árbol de decisión | **0,537** | 0,135 |

El script selecciona el árbol por su mayor F1 medio.

### Prueba reservada

| Modelo | Exactitud global | Sensibilidad de anomalías | F1 de anomalías | Anomalías detectadas |
| --- | ---: | ---: | ---: | ---: |
| Árbol de decisión | 96,25 % | 25 % | 0,400 | 5 de 20 |
| Línea base mayoritaria | 95,00 % | 0 % | 0,000 | 0 de 20 |

La matriz de confusión del árbol usa etiquetas en orden `[1, 0]`. Las filas representan los valores reales y las columnas, las predicciones.

| Clase real | Predice anomalía | Predice normal |
| --- | ---: | ---: |
| Anomalía | 5 verdaderos positivos | 15 falsos negativos |
| Normal | 0 falsos positivos | 380 verdaderos negativos |

La **exactitud** cuenta los 385 aciertos sobre 400 eventos. La **precisión de anomalías** es del 100 % porque las cinco alertas fueron correctas. La **sensibilidad** es del 25 % porque se detectaron cinco de las veinte anomalías. En el reporte, `support` indica cuántos eventos reales hay por clase. Para la línea base, `zero_division=0` hace que la precisión de anomalías se muestre como cero cuando no hay alertas.

## Para discutir en clase

1. ¿Cómo puede la línea base alcanzar un 95 % de exactitud si omite todas las anomalías?
2. Si el equipo necesita detectar al menos el 80 % de las anomalías, ¿qué métrica revisaría primero?
3. ¿Cómo cambiaría la selección si se compararan varios umbrales de alerta? ¿En qué conjunto deberían evaluarse para conservar la prueba final?
