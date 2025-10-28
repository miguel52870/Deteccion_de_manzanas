import os
import numpy as np
from ultralytics import YOLO
import shutil
from tqdm import tqdm

# --- CONFIGURACIÓN ---
# Ruta a la carpeta que contiene todas tus imágenes de manzanas
RAW_IMAGES_DIR = 'raw_images'
# Directorio donde se guardará el dataset con anotaciones en formato YOLO
OUTPUT_DATASET_DIR = 'dataset'
# Nombre de la clase que estamos buscando (debe coincidir con el modelo preentrenado)
TARGET_CLASS_NAME = 'apple' # 'apple' es el nombre de la clase en el dataset COCO

# Modelo YOLOv8 
YOLO_MODEL = 'yolov8n.pt'

# Umbral de confianza: Solo acepta predicciones con esta confianza o superior
CONFIDENCE_THRESHOLD = 0.5

# --- INICIALIZACIÓN ---
print(f"Cargando el modelo YOLO: {YOLO_MODEL}")
model = YOLO(YOLO_MODEL)

# Mapeo de IDs de clase de COCO a nuestro ID de clase única (0 para 'manzana')
# Si el modelo preentrenado detecta 'apple' (ID 47 en COCO), lo mapearemos a nuestro ID 0.
# Puedes encontrar los IDs de COCO buscando 'coco names list'
coco_class_names = model.names
target_class_id_coco = -1
for coco_id, name in coco_class_names.items():
    if name == TARGET_CLASS_NAME:
        target_class_id_coco = coco_id
        break

if target_class_id_coco == -1:
    print(f"ERROR: La clase '{TARGET_CLASS_NAME}' no se encontró en el modelo preentrenado COCO.")
    print("Por favor, verifica el TARGET_CLASS_NAME o el modelo YOLO_MODEL.")
    exit()

# --- CREAR ESTRUCTURA DE CARPETAS DE SALIDA ---
os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'images', 'val'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'labels', 'train'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DATASET_DIR, 'labels', 'val'), exist_ok=True)

all_images = [f for f in os.listdir(RAW_IMAGES_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
num_total_images = len(all_images)
num_train_images = 164 # Tu número especificado para entrenamiento
num_val_images = 54   # Tu número especificado para validación

# Asegurarse de que tenemos suficientes imágenes
if num_total_images < (num_train_images + num_val_images):
    print(f"ADVERTENCIA: Solo tienes {num_total_images} imágenes. Necesitas {num_train_images + num_val_images} para los conjuntos de train/val.")
    print("Ajustando el número de imágenes de validación para que no exceda el total.")
    num_val_images = num_total_images - num_train_images
    if num_val_images < 0: num_val_images = 0

print(f"Total de imágenes encontradas: {num_total_images}")
print(f"Imágenes para entrenamiento: {num_train_images}")
print(f"Imágenes para validación: {num_val_images}")

# Mezclar imágenes para una división aleatoria
np.random.shuffle(all_images)
train_images = all_images[:num_train_images]
val_images = all_images[num_train_images:num_train_images + num_val_images]

# --- PROCESO DE AUTO-ANOTACIÓN ---
print("\nIniciando auto-anotación para el conjunto de entrenamiento...")
for img_name in tqdm(train_images, desc="Anotando TRAIN"):
    img_path = os.path.join(RAW_IMAGES_DIR, img_name)
    results = model(img_path, conf=CONFIDENCE_THRESHOLD, verbose=False) # Silenciar la salida de YOLO

    # Copiar la imagen al directorio de salida
    shutil.copy(img_path, os.path.join(OUTPUT_DATASET_DIR, 'images', 'train', img_name))

    # Guardar las anotaciones YOLO
    label_filename = os.path.splitext(img_name)[0] + '.txt'
    label_filepath = os.path.join(OUTPUT_DATASET_DIR, 'labels', 'train', label_filename)

    with open(label_filepath, 'w') as f:
        for r in results:
            for box in r.boxes:
                if int(box.cls) == target_class_id_coco: # Asegurarse de que es una 'apple'
                    # Formato YOLO: class_id x_center y_center width height (normalized)
                    # Nuestro class_id es 0 para 'manzana'
                    bbox_norm = box.xywhn[0].tolist() # Coordenadas normalizadas
                    f.write(f"0 {bbox_norm[0]:.6f} {bbox_norm[1]:.6f} {bbox_norm[2]:.6f} {bbox_norm[3]:.6f}\n")

print("\nIniciando auto-anotación para el conjunto de validación...")
for img_name in tqdm(val_images, desc="Anotando VAL"):
    img_path = os.path.join(RAW_IMAGES_DIR, img_name)
    results = model(img_path, conf=CONFIDENCE_THRESHOLD, verbose=False)

    shutil.copy(img_path, os.path.join(OUTPUT_DATASET_DIR, 'images', 'val', img_name))

    label_filename = os.path.splitext(img_name)[0] + '.txt'
    label_filepath = os.path.join(OUTPUT_DATASET_DIR, 'labels', 'val', label_filename)

    with open(label_filepath, 'w') as f:
        for r in results:
            for box in r.boxes:
                if int(box.cls) == target_class_id_coco:
                    bbox_norm = box.xywhn[0].tolist()
                    f.write(f"0 {bbox_norm[0]:.6f} {bbox_norm[1]:.6f} {bbox_norm[2]:.6f} {bbox_norm[3]:.6f}\n")

print("\nAuto-anotación completada. Dataset YOLO generado en './dataset'.")