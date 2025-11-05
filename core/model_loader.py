
from ultralytics import YOLO
import torch
import torchvision
from torch import nn
from .config import MODEL_PATH_R3D18, MODEL_PATH_YOLO

def load_models(device, num_classes=2):
    """
    Carrega e retorna os dois modelos de IA:
      - YOLO: detecção do cachorro
      - R3D-18: classificação temporal (convulsão / normal)
    """
    print("[IA] Carregando modelos...")# core/model_loader.py
from ultralytics import YOLO
import torch
import torchvision
from torch import nn
from .config import MODEL_PATH_R3D18, MODEL_PATH_YOLO

def load_models(device, num_classes=2):
    """
    Carrega e retorna os dois modelos de IA:
      - YOLO: detecção do cachorro
      - R3D-18: classificação temporal (convulsão / normal)
    """
    print("[IA] 🚀 Carregando modelos...")

    # --- YOLO ---
    try:
        yolo = YOLO(MODEL_PATH_YOLO)
        _ = yolo.names  
        print("[IA] ✅ Modelo YOLO carregado com sucesso.")
    except Exception as e:
        print(f"[IA] ❌ Erro ao carregar YOLO: {e}")
        raise

    # --- R3D-18 ---
    try:
        r3d18 = torchvision.models.video.r3d_18(weights=None)
        r3d18.fc = nn.Linear(r3d18.fc.in_features, num_classes)

        print("[IA] 🔄 Carregando pesos R3D-18...")
        state = torch.load(MODEL_PATH_R3D18, map_location=device)

        # compatibilidade com diferentes formatos de checkpoint
        if isinstance(state, dict) and "state_dict" in state:
            state = {
                k.replace("model.", "").replace("module.", ""): v
                for k, v in state["state_dict"].items()
            }
        else:
            state = {k.replace("module.", ""): v for k, v in state.items()}

        r3d18.load_state_dict(state, strict=False)
        r3d18.to(device)
        r3d18.eval()
        print("[IA] ✅ Modelo R3D-18 carregado e pronto para inferência!")

    except Exception as e:
        print(f"[IA]  Erro ao carregar R3D-18: {e}")
        raise

    print("[IA]  Modelos prontos para uso!\n")
    return yolo, r3d18


    # --- YOLO ---
    yolo = YOLO(MODEL_PATH_YOLO)
    print("[IA] Modelo YOLO carregado com sucesso.")

    # --- R3D-18 ---
    r3d18 = torchvision.models.video.r3d_18(weights=None)
    r3d18.fc = nn.Linear(r3d18.fc.in_features, num_classes)

    state = torch.load(MODEL_PATH_R3D18, map_location=device)

    # compatibilidade com checkpoints salvos via state_dict
    if isinstance(state, dict) and "state_dict" in state:
        state = {
            k.replace("model.", "").replace("module.", ""): v
            for k, v in state["state_dict"].items()
        }
    else:
        state = {k.replace("module.", ""): v for k, v in state.items()}

    r3d18.load_state_dict(state, strict=False)
    r3d18.to(device).eval()

    print("[IA] Modelo R3D-18 carregado e pronto!")
    return yolo, r3d18
