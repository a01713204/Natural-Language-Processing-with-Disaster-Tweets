import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# IMPORTAR DATOS
url_test = "https://raw.githubusercontent.com/a01713204/Natural-Language-Processing-with-Disaster-Tweets/refs/heads/main/Datos/test.csv"
url_train = "https://raw.githubusercontent.com/a01713204/Natural-Language-Processing-with-Disaster-Tweets/refs/heads/main/Datos/train.csv"

# Dataframes
df_train = pd.read_csv(url_train)
df_test = pd.read_csv(url_test)

# VISUALIZAR Y ANALIZAR DATOS
# Tamaño de dataframes
print("Train:", df_train.shape)
print("Test:", df_test.shape)

print("##################" * 5)

# Visualización de dataframe ( a partir de aqui usamos los datos de 'train', ya que son con lps cuales entrenaremos al modelo inicialmete)
display(df_train.head())

print("##################" * 5)

# Info del dataset
df_train.info()

print("##################" * 5)

# Columnas del dataset
print(df_train.columns)

print("##################" * 5)

# Buscamos valores null
print(df_train.isnull().sum())

print("##################" * 5)

# Estadistica y descripcipon general
display(df_train.describe(include='all'))

print("##################" * 5)

# Revisión de las etiquetas
print(df_train['target'].value_counts())

print("##################" * 5)

# Distribución porcentual
print(df_train["target"].value_counts(normalize=True) * 100)

df_train["target"].value_counts().plot(kind="bar", title="Distribución de incidentes")
plt.xlabel("Clase")
plt.ylabel("Número de tweets")
plt.show()

print("##################" * 5)

# Maximo de palabras en los tweets de la base de datos.
# Esta información se usara para saber cuantos tokens maximos se requieren para tokenizar los tweets.
def maximo_palabras_por_fila(df, columna):
    return df[columna].dropna().astype(str).str.split().str.len().max()


max_palabras_tweets = maximo_palabras_por_fila(df_train, "text")
print(f"Máximo de palabras: {max_palabras_tweets}")

