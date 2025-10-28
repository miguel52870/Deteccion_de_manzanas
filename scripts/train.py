from ultralytics import YOLO
import os
import torch 
import sys 

# La función principal de Python debe ir siempre dentro de esta protección 
# cuando se utiliza multiprocessing (como los workers de YOLO/PyTorch).
if __name__ == '__main__':
        
    # 1. Rutas y configuración
    MODEL_PATH = os.path.join('runs', 'detect', 'manzana_detector_1', 'weights', 'best.pt')
    # Modelo base sin entrenar (modificar con el path de un modelo ya entrenado para modelos futuros)
    # os.path.join('runs', 'detect', 'carpeta de entrenamiento', 'weights', 'best.pt')

    args = {
        'data': 'data.yaml',                # Archivo de configuración del dataset
        'epochs': 10,                       # Número de épocas
        'imgsz': 640,                       # Tamaño de las imágenes
        'name': 'manzana_detector_2',       # Nombre de la carpeta de resultados (modificar para entrenamientos futuros con modelos ya entrenados)
        'project': 'runs/detect',           # CREACIÓN local EN ./runs/detect/
        'device': '0',                     # Usar CPU (cambiar por '0' si tienes GPU)
        'workers': 10                       # Número de hilos
    }

    # 2. Inicializar y entrenar el modelo
    print("Iniciando entrenamiento de YOLOv8 (10 épocas)...")
    model = YOLO(MODEL_PATH)
    results = model.train(**args)

    # 3. Reporte de la ruta del modelo final
    import os
    modelo_final_path = os.path.join(
        'runs', 'detect', args['name'], 'weights', 'best.pt'
    )
    print("\nEntrenamiento completado.")
    print(f"Modelo final guardado en: ./{modelo_final_path}")