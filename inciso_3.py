import pandas as pd
import numpy as np
from io import StringIO
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

#1. Cargar el dataset
df = pd.read_csv('golf_dataset.csv')

#2. Preprocesamiento
encoders = {}
df_encoded = df.copy()

for col in df.columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le 

X = df_encoded.drop('Play Golf', axis=1) 
y = df_encoded['Play Golf']              

#3. Definir los casos de prueba
nuevos_casos_raw = pd.DataFrame([
    ['Rainy', 'Hot', 'High', 'False'],
    ['Sunny', 'Hot', 'Normal', 'False']
], columns=['Outlook', 'Temperature', 'Humidity', 'Windy'])

nuevos_casos_encoded = nuevos_casos_raw.copy()
for col in nuevos_casos_raw.columns:
    nuevos_casos_encoded[col] = encoders[col].transform(nuevos_casos_raw[col])

print("--- DATOS CODIFICADOS ---")
print(nuevos_casos_encoded)
print("\n")

#4. Entrenar modelos
#KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

#Naive Bayes
nb = GaussianNB()
nb.fit(X, y)

#5. Predicciones
pred_knn = knn.predict(nuevos_casos_encoded)
pred_nb = nb.predict(nuevos_casos_encoded)

res_knn = encoders['Play Golf'].inverse_transform(pred_knn)
res_nb = encoders['Play Golf'].inverse_transform(pred_nb)

print(f"--- RESULTADOS PARA LOS CASOS ---")
print(f"Casos: \n{nuevos_casos_raw.values}")
print(f"Predicción KNN: {res_knn}")
print(f"Predicción Naive Bayes: {res_nb}")
print("\n")

#6. Métricas
y_pred_train_knn = knn.predict(X)

#Métricas para KNN
print("--- MÉTRICAS KNN ---")
print(f"Accuracy: {accuracy_score(y, y_pred_train_knn):.2f}")
print(f"Precision: {precision_score(y, y_pred_train_knn):.2f}")
print(f"Recall: {recall_score(y, y_pred_train_knn):.2f}")
print(f"F1 Score: {f1_score(y, y_pred_train_knn):.2f}")

#Métricas para Naive Bayes
y_pred_train_nb = nb.predict(X)

print("\n--- MÉTRICAS NAIVE BAYES ---")
print(f"Accuracy: {accuracy_score(y, y_pred_train_nb):.2f}")
print(f"Precision: {precision_score(y, y_pred_train_nb):.2f}")
print(f"Recall: {recall_score(y, y_pred_train_nb):.2f}")
print(f"F1 Score: {f1_score(y, y_pred_train_nb):.2f}")

#7. Calcular ROC AUC
prob_knn = knn.predict_proba(X)[:, 1]
prob_nb = nb.predict_proba(X)[:, 1]

print("\n--- ROC AUC SCORE ---")
print(f"KNN AUC: {roc_auc_score(y, prob_knn):.2f}")
print(f"Naive Bayes AUC: {roc_auc_score(y, prob_nb):.2f}")