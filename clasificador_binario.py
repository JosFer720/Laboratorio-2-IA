# CLASIFICADOR SPAM / NO SPAM
# Modelo: Naive Bayes

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
    roc_curve, classification_report
)

# 1. CARGAR DATASET
df = pd.read_csv("spam_ham_es_dataset_v1.csv")

print(df.head())
print(df["tipo"].value_counts())

X = df["texto"]
y = df["tipo"].astype("category").cat.codes

# 2. TRAIN, VALIDATION Y TEST

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

print("\nCantidad de muestras:")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

total = len(df)

print("\n===== DISTRIBUCIÓN DEL DATASET =====")
print(f"Entrenamiento: {len(X_train)} muestras ({len(X_train)/total:.2%})")
print(f"Validación: {len(X_val)} muestras ({len(X_val)/total:.2%})")
print(f"Prueba: {len(X_test)} muestras ({len(X_test)/total:.2%})")

# 3. PIPELINE: TF-IDF Y NAIVE BAYES

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1,2),
        lowercase=True
    )),
    ("clf", MultinomialNB())
])

# 4. VALIDACIÓN CRUZADA
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

print("\nF1 promedio en validación cruzada:", cv_f1.mean())

# 5. ENTRENAR MODELO

model.fit(X_train, y_train)

# 6. EVALUACIÓN EN VALIDATION

y_pred_val = model.predict(X_val)
y_proba_val = model.predict_proba(X_val)[:, 1]

print("\nRESULTADOS EN VALIDATION")
print("Accuracy:", accuracy_score(y_val, y_pred_val))
print("Precision:", precision_score(y_val, y_pred_val))
print("Recall:", recall_score(y_val, y_pred_val))
print("F1:", f1_score(y_val, y_pred_val))
print("ROC AUC:", roc_auc_score(y_val, y_proba_val))
print("Binary Crossentropy:", log_loss(y_val, y_proba_val))

# 7. EVALUACIÓN FINAL EN TEST

y_pred_test = model.predict(X_test)
y_proba_test = model.predict_proba(X_test)[:, 1]

print("\nRESULTADOS FINALES EN TEST")
print("Accuracy:", accuracy_score(y_test, y_pred_test))
print("Precision:", precision_score(y_test, y_pred_test))
print("Recall:", recall_score(y_test, y_pred_test))
print("F1:", f1_score(y_test, y_pred_test))
print("ROC AUC:", roc_auc_score(y_test, y_proba_test))
print("Binary Crossentropy:", log_loss(y_test, y_proba_test))

print("\nReporte completo:\n")
print(classification_report(y_test, y_pred_test))

# 8. CURVA ROC 

fpr, tpr, _ = roc_curve(y_test, y_proba_test)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Naive Bayes")
plt.savefig("roc_curve.png")
plt.close()