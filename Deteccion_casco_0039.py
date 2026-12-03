import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

# Hecho por Caleb Dorado NC = 0039

os.makedirs("datos-0039", exist_ok=True)

# Definimos el nuevo conjunto de datos sobre detección de cascos (Visión por Computadora)
datos_cascos_cv = {
    "Obrero_ID": [f"OBR-{i:03d}" for i in range(1, 13)],
    "Brillo_Zona_Superior": [210, 225, 45, 50, 215, 230, 205, 220, 40, 55, 42, 48],
    "Circularidad_Contorno": [0.88, 0.91, 0.42, 0.48, 0.89, 0.92, 0.86, 0.90, 0.40, 0.45, 0.44, 0.47],
    "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]  # 1=Con Casco, 0=Sin Casco, -1=Sin etiquetar
}

df = pd.DataFrame(datos_cascos_cv)

df.to_csv("datos-0039/cascos_cv.csv", index=False)
print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Sin Casco (0)", 1: "Con Casco (1)"}))

X = df[["Brillo_Zona_Superior", "Circularidad_Contorno"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "SIN CASCO (Riesgo)", 1: "Con Casco"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())
print("\nEjemplos de obreros sin casco descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 0)])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía el sistema al principio
sns.scatterplot(
    data=df, x="Circularidad_Contorno", y="Brillo_Zona_Superior",
    hue="Etiqueta", palette={-1: "lightgray", 0: "crimson", 1: "dodgerblue"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris) Caleb 0039")
axes[0].set_xlabel("Circularidad del Contorno (0.0 - 1.0)")
axes[0].set_ylabel("Brillo Zona Superior (0 - 255)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Circularidad_Contorno", y="Brillo_Zona_Superior",
    hue="Estado_Final", palette={"Con Casco": "dodgerblue", "SIN CASCO (Riesgo)": "crimson"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas) Caleb 0039")
axes[1].set_xlabel("Circularidad del Contorno (0.0 - 1.0)")
axes[1].set_ylabel("Brillo Zona Superior (0 - 255)")

plt.tight_layout()
plt.show()

print("Hecho por Caleb Dorado NC = 0039")