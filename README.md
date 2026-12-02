# Natural-Language-Processing-with-Disaster-Tweets

Las redes sociales, y Twitter en particular, se han vuelto un canal de aviso en tiempo real durante emergencias: las personas reportan sismos, incendios o inundaciones antes de que lo hagan los medios. Agencias de ayuda humanitaria y de noticias quisieran monitorear esos mensajes de forma automática. El obstáculo es que el lenguaje es ambiguo: *"the sky is ablaze tonight"* puede describir un incendio real o un atardecer.

En este proyecto construimos y comparamos modelos de aprendizaje profundo (una red de GPT-2 con LoRA) frente a un modelo de referencia clásico (TF-IDF + Regresión Logística) para decidir si un tweet habla de un **desastre real**.

**Modelo**

Se implementó un modelo basado en GPT-2 con Low-Rank Adaptation (LoRA) para clasificar tweets relacionados con situaciones de desastre.

El objetivo es evaluar cómo la incorporación de información contextual adicional mejora la clasificación de los mensajes. Para ello, se desarrollaron tres configuraciones de entrada:

- Modelo A: Texto del tweet.

- Modelo B: Texto del tweet + keyword.

- Modelo C: Texto del tweet + keyword + location.

Posteriormente, se realizaron experimentos modificando los hiperparámetros de LoRA (r, alpha y dropout) para seleccionar la configuración con mejor desempeño según F1-score.

**Evaluación y resultados**

Se compararon las configuraciones mediante Accuracy, Precision, Recall, F1-score y funciones de pérdida de entrenamiento y validación.

Finalmente, se entrenó el modelo seleccionado y se comparó contra un modelo de referencia TF-IDF + Regresión Logística.

**Ejecución**

El módulo utiliza los datos originales de la carpeta _Datos/_, genera la visualización y pre análisis en _Datos/Visualizacion.py_ y genera sus resultados en _Modelo/GPT2_LoRA._

*Se añade el notebook de python de trabajo inicial.* _Modelo/proyectoredes.ipynb_
