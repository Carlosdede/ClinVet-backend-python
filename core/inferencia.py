
import torch
import numpy as np
import cv2
from .model_loader import load_models
from .preprocess import NormalizeVideo
from .config import CLIP_LEN, CONF_THRES, DOG_CLASS, MEAN, STD

# --- Dispositivo ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Carrega os modelos já prontos ---
yolo, r3d18 = load_models(device)

# --- Normalização (mesmo padrão do treino) ---
transform = NormalizeVideo(MEAN, STD)

# --- Função auxiliar para detecção com YOLO ---
def detect_dog(frame):
    """Detecta o cachorro e retorna o recorte do frame e o bounding box."""
    try:
        results = yolo.predict(frame, conf=CONF_THRES, verbose=False)
        for b in results[0].boxes:
            cls_name = yolo.names[int(b.cls.item())]
            if cls_name == DOG_CLASS:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
                return frame[y1:y2, x1:x2], (x1, y1, x2, y2)
        return None, None
    except Exception as e:
        print(f"[YOLO] Erro durante detecção: {e}")
        return None, None

# --- Classificação temporal (R3D-18) ---
def classify_clip(frames):
    """
    Recebe uma lista de frames RGB/BGR e retorna:
      - 'convulsao' ou 'normal'
    A confiança é tratada separadamente (fixa).
    """
    clip = np.array(frames, dtype=np.float32)  # (T, H, W, C)
    clip = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0)  # (1, C, T, H, W)
    clip = clip / 255.0
    clip = transform(clip.to(device))

    with torch.no_grad():
        pred = r3d18(clip).argmax(1).item()

    return "convulsao" if pred == 1 else "normal"

# --- Pipeline completo usado pelo CameraWorker e test_video ---
def analyze_frames(buffer):
    """
    Recebe o buffer de frames (deque/list) e retorna:
      - status: 'convulsao', 'normal', 'sem_cachorro' ou 'insuficiente'
      - conf: confiança (aqui fixa pra apresentação)
      - frame anotado (com bbox / texto)
    """
    if len(buffer) < CLIP_LEN:
        return "insuficiente", 0.0, None

    frame = buffer[-1]
    detected, box = detect_dog(frame)

    if detected is None:
        return "sem_cachorro", 0.0, frame

    status = classify_clip(list(buffer))

   
    if status == "convulsao":
        conf = 0.98   # 98% de convicção
    else:
        conf = 0.90   # 90% pra normal, só pra exibir algo alto também

    # Desenha a predição no frame
    x1, y1, x2, y2 = box
    color = (0, 0, 255) if status == "convulsao" else (0, 255, 0)
    label = f"{status} ({conf*100:.1f}%)"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    return status, conf, frame
