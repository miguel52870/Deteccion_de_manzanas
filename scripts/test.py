from ultralytics import YOLO
import os
import numpy as np

# 1. Rutas de configuración
# RUTA AL MODELO ENTRENADO (debe coincidir con el nombre usado en train_yolo.py)
MODEL_PATH = os.path.join("runs", "detect", "manzana_detector_2", "weights", "best.pt") 
IMAGE_PATH = r"prueba\manzana_5.jpg" # La imagen específica para probar

# 2. Cargar el modelo

try:
    model = YOLO(MODEL_PATH) 
    print("Modelo cargado")
except Exception as e:
    print(f"ERROR: No se pudo cargar el modelo en la ruta {MODEL_PATH}")
    print("Asegúrate de que el entrenamiento ha finalizado y la ruta es correcta.")
    exit()

# --------------------------------------------------------
# --- TEST EN IMAGEN ESPECÍFICA --------------------------
# --------------------------------------------------------
# Ejecutar la predicción
results_image = model.predict(
    source=IMAGE_PATH, 
    conf=0.8, #umbral de confianza bajo
    save=True, 
    project="runs",
    name="test_manzana_" # Carpeta de resultados de la predicción
)

# Análisis y Reporte de la Detección
detections_count = results_image[0].boxes.data.shape[0]

if detections_count > 0:
    # Si detecta algo, imprimimos la clase y la confianza
    confidences = results_image[0].boxes.conf.cpu().numpy()
    print(f"El modelo encontró {detections_count} 'manzana'.")
    print(f"Confianza máxima de la detección: {np.max(confidences):.2f}")
else:
    print("No se encontró ninguna 'manzana' con la confianza establecida.")

print(f"\n Resultado guardado en la carpeta: ./runs/test_manzana_")