# main.py
import torch
from core.model_loader import load_models     
from core.camera_worker import CameraWorker
from core.config import CAMERAS

def main():
    # Detecta dispositivo disponível
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Usando dispositivo: {device}")

    # Carrega os modelos
    yolo, r3d18 = load_models(device)

    # Inicializa os workers das câmeras
    workers = []
    for baia, source in CAMERAS.items():
        w = CameraWorker(baia, source)  # CameraWorker carrega internamente via inferencia
        workers.append(w)

    # Executa cada câmera 
    for w in workers:
        w.run()

if __name__ == "__main__":
    main()
