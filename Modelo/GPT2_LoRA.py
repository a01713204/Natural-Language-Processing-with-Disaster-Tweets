### LIBRERIAS

p install -q transformers==4.46.3 peft==0.13.2 accelerate datasets
# transformers es el usado en la actividad inicial de gpt2 y LoRA, PEFT es una libreria para aplicar LoRA directamente

# quitamos random, ya que aplicaremos datos fuente y LoRA como libreria
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datasets import Dataset
# Torch, para los tensores de la red neuronal
import torch
import torch.nn.functional as F
# aplicamos sklearn para la revisión del modelo
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)
# mantenemos el uso de transformers
from transformers import (AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,TrainingArguments,Trainer)
#implementamos PEFT para el uso de LoRA de manera no manual.
from peft import (LoraConfig,get_peft_model,TaskType)

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu")

print("Dispositivo:", device)

### DIVISIÓN DE DATOS (ENTRENAMIENTO/VALIDACIÓN)
# Definimos las varaiables, y mantenemos todo el dataset para poder agregar keywords y location al modelo
train_df, val_df = train_test_split(df_train, test_size=0.20, random_state=42, stratify=df_train["target"])

print("Entrenamiento:", train_df.shape)
print("Validación:", val_df.shape)

print("\nDistribución de entrenamiento:")
print(train_df["target"].value_counts(normalize=True))

print("\nDistribución de validación:")
print(val_df["target"].value_counts(normalize=True))


### CONFIGURACIONES DE MODELO VARIABLES

# Preparamos las varaiables de entrada desde el dataframe de los datos de entrenamiento.
def prepare_text(df, use_keyword=False, use_location=False):
    texts = []
    for _, row in df.iterrows():
        # Primera variable: texto del tweet (en los 3 modelos)
        text = str(row["text"]) if pd.notna(row["text"]) else ""
        input_text = f"Tweet: {text}"

        # Segunda variable: keyword (se agrega en el segundo modelo, mantiene en el tercero)
        if use_keyword:
            keyword = (
                str(row["keyword"])
                if pd.notna(row["keyword"])
                else "desconocida"
            )
            input_text += f" Keyword: {keyword}"

        # Tercera variable: location (se usa hasta el tercer modelo)
        if use_location:
            location = (
                str(row["location"])
                if pd.notna(row["location"])
                else "desconocida"
            )
            input_text += f" Location: {location}"

        texts.append(input_text)
    return texts

# Generamos los 3 modelos y su configuración
# MODELO A: solamente usamos el texto del tweet
train_df["input_A"] = prepare_text(train_df)
val_df["input_A"] = prepare_text(val_df)

# MODELO B: usamos el texto y agregamos keyword
train_df["input_B"] = prepare_text(train_df, use_keyword=True)
val_df["input_B"] = prepare_text(val_df, use_keyword=True)

# MODELO C: usamos texto, keyword y agregamos variable location
train_df["input_C"] = prepare_text(train_df, use_keyword=True, use_location=True)
val_df["input_C"] = prepare_text(val_df, use_keyword=True, use_location=True)

### AJUSTES MODELO GPT-2 y LoRA

# Usamos GPT-2
checkpoint = "openai-community/gpt2"
# Fijamos el tokenizador para los tweets
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# Configuramos el padding (GPT-2 no lo tiene por defecto)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Parámetro de tokenización (se explica posteriormente)
MAX_LENGTH = 62

# FUNCIÓN PARA CREAR EL MODELO CON LoRA

def build_lora_model(r, alpha, dropout):
  # Planteamos el modelo, en este caso aplicamos un modelo de Sequence Classification el cual recibe una secuencia y responde con una clasificación
  # en este caso, es lo que se requiere para  decidir si es un incidente o no lo es, ysando 2 labels (0 y 1).
  model = AutoModelForSequenceClassification.from_pretrained(checkpoint,num_labels=2)

  model.config.pad_token_id = tokenizer.pad_token_id
  model.config.use_cache = False

  # Configuración de LoRA con:
  lora_config = LoraConfig(
      task_type=TaskType.SEQ_CLS,
      r=r, # rango de adaptación r
      lora_alpha=alpha, # escalamiento con alpha
      lora_dropout=dropout, #regularizacion / dropout (el porcentaje de apagado de neuronas para evitar sobreajuste)
      target_modules=["c_attn"], # capas de atención con c_attn para Q,K y V.
      modules_to_save=["score"], # cabezas de clasificación con "score" para 0 y 1
      fan_in_fan_out=True
    )

  # Definimos el modelo con LoRA y los parametros anteriores del modelo
  model = get_peft_model(model, lora_config)

  model.print_trainable_parameters()

  return model


### TOKENIZACIÓN

MAX_LENGTH = 62
# ya que el tweet con mas palabras es de 31, la estimación para la tokenización es de un poco menos del doble de las palabras
# cuando es en ingles, para tener un colchón, planteamos el doble con 62.

def tokenize_function(texts):
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LENGTH
    )

### METRICAS DE EVALUACIÓN

# Las metricas de evaluación las traemos de la librería de sklearn que importaba accurancy, recall, F1-score y más
def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids

    # En caso de que el modelo devuelva más de una salida
    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),

        "recall": recall_score(
            labels, predictions, zero_division=0
        ),

        "f1": f1_score(
            labels, predictions, zero_division=0
        )
    }

### FUNCIÓN GENERAL DE ENTRENAMIENTO

def run_experiment(#se piden los datos y los hiperparametros para el modelo
    input_column,
    experiment_name,
    r=8,
    alpha=16,
    dropout=0.1,
    learning_rate=2e-4,
    weight_decay=0.01,
    epochs=3
):

    print("\n" + "#" * 50)
    print("Experimento:", experiment_name)
    print("=" * 50)

    # 1. Tokenización de los datos
    # se tokenizan las columnas que el modelo usa según su configuración
    train_encodings = tokenize_function(train_df[input_column])
    val_encodings = tokenize_function(val_df[input_column])

    # 2. Construcción de los datasets
    train_data = Dataset.from_dict({**train_encodings,"labels": train_df["target"].tolist()})
    val_data = Dataset.from_dict({**val_encodings,"labels": val_df["target"].tolist()})

    # 3. Crear un modelo nuevo con los parámetros indicados
    # el modelo se genera con los hiperparametros definidos para LoRA
    model = build_lora_model(r=r,alpha=alpha,dropout=dropout)

    # 4. Padding dinámico
    # se le añade el padding que GPT-2 no tiene configurado
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 5. Configuración del entrenamiento
    training_args = TrainingArguments(
        output_dir=f"./results/{experiment_name}",
        num_train_epochs=epochs, # epocas de etrenamiento
        per_device_train_batch_size=8, #tamaño del lote de entranamiento
        per_device_eval_batch_size=16, # tamaño del lote de validación
        learning_rate=learning_rate, # tasa de aprendizaje
        weight_decay=weight_decay, # decaimiento de los pesos
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_strategy="epoch",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42 # reproducibilidad con la semilla 42
    )

    # 6. Configuración del Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # 7. Entrenamiento
    trainer.train()

    # 8. Graficas de función de perdida
    # Recuperamos el historial de perdida para graficar estos resultados.
    history = trainer.state.log_history
    train_loss = []
    val_loss = []

    for entry in history:
        if "loss" in entry and "epoch" in entry:
            train_loss.append({"epoch": entry["epoch"],"loss": entry["loss"]})
        if "eval_loss" in entry and "epoch" in entry:
            val_loss.append({"epoch": entry["epoch"], "loss": entry["eval_loss"]})

    # Guardamos las pérdidas de cada época
    loss_by_epoch = {}

    for entry in history:
        if "epoch" not in entry:
            continue

        epoch = entry["epoch"]

        if "loss" in entry:
            loss_by_epoch.setdefault(epoch, {})["train_loss"] = entry["loss"]

        if "eval_loss" in entry:
            loss_by_epoch.setdefault(epoch, {})["validation_loss"] = entry["eval_loss"]

    loss_history = [{"epoch": epoch, "train_loss": values.get("train_loss"),"validation_loss": values.get("validation_loss")}
                    for epoch, values in sorted(loss_by_epoch.items())]

    # Guardamos el ultimo valor de perdida del experimento
    final_train_loss = (train_loss[-1]["loss"] if train_loss else None)
    final_val_loss = (val_loss[-1]["loss"] if val_loss else None)

    # Graficas de la función de perdida
    plt.figure(figsize=(8, 5))

    if train_loss:
        plt.plot([x["epoch"] for x in train_loss],[x["loss"] for x in train_loss],marker="o",label="Training Loss")

    if val_loss:
        plt.plot([x["epoch"] for x in val_loss],[x["loss"] for x in val_loss],marker="o",label="Validation Loss")

    plt.title(f"Curvas de pérdida - {experiment_name}")
    plt.xlabel("Épocas")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 9. Evaluación con las metricas antes definidas
    metrics = trainer.evaluate()

    # 10. Guardar los resultados
    results = {
        "experiment": experiment_name,
        "r": r,
        "alpha": alpha,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "accuracy": metrics["eval_accuracy"],
        "precision": metrics["eval_precision"],
        "recall": metrics["eval_recall"],
        "f1": metrics["eval_f1"],
        "eval_loss": metrics["eval_loss"],
        "train_loss": final_train_loss,
        "validation_loss": final_val_loss,
        "loss_history": loss_history
    }

    print("\nResultados del experimento:")
    print(results)

    return trainer, results

### EXPERIMENTOS DE CONFIGURACIÓN DE VARIABLES

# Los experiementos de la configuración de modelos de variables
experiments = [("input_A", "Model_A_text"), ("input_B", "Model_B_text_keyword"), ("input_C", "Model_C_text_keyword_location")]

results_variables = []

for column, name in experiments:
    trainer, result = run_experiment(
        input_column=column,
        experiment_name=name,
        # hiperparametros de LoRA fijos
        r=8,
        alpha=16,
        dropout=0.1,
        # hiperparametros de engtrenamiento fijos
        learning_rate=0.0001,
        weight_decay=0.01,
        epochs=3
    )

    results_variables.append(result)

    # Buscamos liberar la memoria antes del nuevo experimento.
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Se genera la tabla comparativa de los resultados de cada modelo
df_results_variables = pd.DataFrame(results_variables)
display( df_results_variables.sort_values(by="f1", ascending=False))
# como se menciona antes, el mismo proyecto fija el F1-score como su evaluación principal

# seleccionamos la mejor configuración de variables
best_variable_result = df_results_variables.loc[df_results_variables["f1"].idxmax()]
best_experiment = best_variable_result["experiment"]

input_mapping = {
    "Model_A_text": "input_A",
    "Model_B_text_keyword": "input_B",
    "Model_C_text_keyword_location": "input_C"
}

best_input = input_mapping[best_experiment]

print("Mejor modelo:", best_experiment)
print("Columna seleccionada:", best_input)
print("F1-score:", best_variable_result["f1"])

# metricas a tomar en cuenta en esta comparación
metrics = ["accuracy", "precision", "recall", "f1"]

df_results_variables.set_index("experiment")[metrics].plot(kind="bar",figsize=(10, 5))

# graficamos
plt.title("Desempeño según variables de entrada")
plt.xlabel("Experimento")
plt.ylabel("Valor de la métrica")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

#  Grafico de función de perdidas
plt.figure(figsize=(12, 6))

# Iteramos sobre cada experimento para graficar su historial de pérdida
for _, row in df_results_variables.iterrows():
    exp_name = row["experiment"]
    history = row.get("loss_history", [])

    if history and isinstance(history, list):
        epochs = [entry["epoch"] for entry in history]
        train_losses = [entry["train_loss"] for entry in history]
        val_losses = [entry["validation_loss"] for entry in history]

        # Graficamos pérdida de entrenamiento
        plt.plot(epochs, train_losses, label=f"{exp_name} (Train Loss)", linestyle="--", marker="o")
        # Graficamos pérdida de validación
        plt.plot(epochs, val_losses, label=f"{exp_name} (Val Loss)", linestyle="-", marker="s")

plt.title("Comparación de la Función de Pérdida entre Modelos")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.xticks(range(1, 4)) # Ajustado para 3 épocas
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

### ENTRENAMIENTO CON CONFIGURACIÓN DE HIPERPARÁMETROS DE LoRA

# Configuraciones de hiperparámetros de LoRA

lora_experiments = [ # Configuraciones C1, C2, C3 y C4
    {"r": 8,  "alpha": 16, "dropout": 0.1},
    {"r": 4,  "alpha": 8,  "dropout": 0.1},
    {"r": 8,  "alpha": 16, "dropout": 0.2},
    {"r": 8,  "alpha": 8,  "dropout": 0.1}
]

results_lora = []

for i, config in enumerate(lora_experiments):
    trainer, result = run_experiment(
        input_column=best_input, # mejor configuración variables Etapa 2
        experiment_name=f"LoRA_experiment_{i+1}",
        # hiperparámetros de cada confuguración de LoRA
        r=config["r"],
        alpha=config["alpha"],
        dropout=config["dropout"],
        # misma configuración de entrenamiento
        learning_rate=0.0001,
        weight_decay=0.01,
        # epocas de entrenamiento
        epochs=3
    )

    results_lora.append(result)

    # limpiamos los valores del entrenamiento anterior, para los nuevos entrenamientos
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Se hace el analisis de la tabal comparativa de cada configuración
df_results_lora = pd.DataFrame(results_lora)
display(df_results_lora.sort_values(by="f1",ascending=False))
# igual que en la etapa anteriro, tomamos el F1-score como la métrica principal para el modelo.

best_lora = df_results_lora.loc[
    df_results_lora["f1"].idxmax()
]

print("Mejor configuración LoRA:")
display(best_lora)

df_results_lora["configuration"] = (
    "r=" + df_results_lora["r"].astype(str)
    + ", alpha=" + df_results_lora["alpha"].astype(str)
    + ", dropout=" + df_results_lora["dropout"].astype(str)
)

df_results_lora.set_index("configuration")[metrics].plot(kind="bar",figsize=(11, 5))

# graficamos desempeño por métricas
plt.title("Desempeño según configuración LoRA")
plt.xlabel("Configuración")
plt.ylabel("Valor de la métrica")
plt.ylim(0, 1)
plt.xticks(rotation=25)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# gráfico de configuraciones de LoRA
plt.figure(figsize=(12, 6))

# Iteramos sobre cada experimento de LoRA para graficar su historial de pérdida
for _, row in df_results_lora.iterrows():
    config_name = row["configuration"]
    history = row.get("loss_history", [])

    if history and isinstance(history, list):
        epochs = [entry["epoch"] for entry in history]
        train_losses = [entry["train_loss"] for entry in history]
        val_losses = [entry["validation_loss"] for entry in history]

        # Graficamos pérdida de entrenamiento
        plt.plot(epochs, train_losses, label=f"{config_name} (Train Loss)", linestyle="--", marker="o")
        # Graficamos pérdida de validación
        plt.plot(epochs, val_losses, label=f"{config_name} (Val Loss)", linestyle="-", marker="s")

plt.title("Comparación de la Función de Pérdida entre Configuraciones LoRA")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.xticks(range(1, 4)) # Ajustado para 3 épocas
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

### ENTRENAMIENTO DEL MODELO FINAL

# ENTRENAR NUEVAMENTE LA MEJOR CONFIGURACIÓN

final_trainer, final_results = run_experiment(
    input_column=best_input,
    experiment_name="Final_model",
    # hiperparametros del mejor modelo de LoRA
    r=int(best_lora["r"]),
    alpha=int(best_lora["alpha"]),
    dropout=float(best_lora["dropout"]),
    # mismos hiperparametros
    learning_rate=float(best_lora["learning_rate"]),
    weight_decay=float(best_lora["weight_decay"]),

    epochs=3
)

# Datos de validación del modelo final
val_encodings = tokenize_function(val_df[best_input])
val_data = Dataset.from_dict({**val_encodings,"labels": val_df["target"].tolist()})

# Predicciones
val_predictions = final_trainer.predict(val_data)

y_pred = np.argmax(val_predictions.predictions, axis=1)
y_true = val_df["target"].to_numpy()

# Matriz de confusión
cm = confusion_matrix(y_true, y_pred)

print("Matriz de confusión:")
print(cm)

print("\nReporte de clasificación:")
print(classification_report(y_true, y_pred))

#Graficamos
plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Matriz de confusión")
plt.xlabel("Predicción")
plt.ylabel("Valor real")

plt.xticks([0, 1], ["No desastre", "Desastre"])
plt.yticks([0, 1], ["No desastre", "Desastre"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()

final_trainer.save_model("./modelo_final_lora")
tokenizer.save_pretrained("./modelo_final_lora")

# se hace el test final con la ultima configuración del modelo guardado

if best_input == "input_A":
    test_texts = prepare_text(df_test)

elif best_input == "input_B":
    test_texts = prepare_text(df_test, use_keyword=True)

else:
    test_texts = prepare_text(df_test, use_keyword=True, use_location=True)

test_encodings = tokenize_function(test_texts)
test_data = Dataset.from_dict(test_encodings)

# Obtener predicciones
test_predictions = final_trainer.predict(test_data)

predictions = np.argmax(test_predictions.predictions,axis=1)

# Crear archivo de resultados
df_submission = pd.DataFrame({"id": df_test["id"],"target": predictions})

display(df_submission.head())

df_submission.to_csv("submission.csv",index=False)

### COMPARACIÓN CON MODELO (TF-IDF + REG, LOGISTICA)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# TF-IDF con unigramas y bigramas, misma partición que GPT-2
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform(train_df["text"])
X_val_tfidf = vectorizer.transform(val_df["text"])

print("Número de características:", X_train_tfidf.shape[1])

baseline = LogisticRegression(max_iter=1000, random_state=42)
baseline.fit(X_train_tfidf, train_df["target"])
y_pred_base = baseline.predict(X_val_tfidf)

print("\nMatriz de confusión (baseline):")
print(confusion_matrix(y_true, y_pred_base))

# Tabla comparativa contra el modelo final
df_comparacion = pd.DataFrame({
    "Modelo": ["TF-IDF + Regresión Logística", "GPT-2 + LoRA (final)"],
    "accuracy": [accuracy_score(y_true, y_pred_base), accuracy_score(y_true, y_pred)],
    "precision": [precision_score(y_true, y_pred_base), precision_score(y_true, y_pred)],
    "recall": [recall_score(y_true, y_pred_base), recall_score(y_true, y_pred)],
    "f1": [f1_score(y_true, y_pred_base), f1_score(y_true, y_pred)]
})
display(df_comparacion.round(4))

df_comparacion.set_index("Modelo")[["accuracy", "precision", "recall", "f1"]].plot(kind="bar", figsize=(9, 5))
plt.title("Modelo de referencia vs. GPT-2 + LoRA")
plt.ylabel("Valor de la métrica")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

