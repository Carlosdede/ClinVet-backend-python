
import cv2
import numpy as np
import torch
from torch import nn
from .config import IMG_SIZE, CLIP_LEN, MEAN, STD


# --- Classe de normalização (usada pelo R3D-18 e inferencia.py) ---
class NormalizeVideo(nn.Module):
    """
    Normaliza um tensor de vídeo [B, C, T, H, W] com médias e desvios padrão.
    """
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean).view(-1, 1, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(-1, 1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


# --- Função de redimensionamento ---
def letterbox_resize(img, target):
    """
    Redimensiona mantendo proporção e faz padding preto para ficar quadrado.
    Evita distorções no vídeo original.
    """
    h, w = img.shape[:2]
    scale = min(target / h, target / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target, target, 3), dtype=np.uint8)
    top = (target - nh) // 2
    left = (target - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


# --- Pré-processamento completo de um clipe ---
def preprocess_clip(frames):
    """
    Converte lista de frames BGR (OpenCV) em tensor normalizado
    pronto para o modelo R3D-18.

    Saída: tensor shape (1, 3, T, H, W) em float32
    """
    processed = []
    for f in frames:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        rgb = letterbox_resize(rgb, IMG_SIZE)
        processed.append(rgb)

    clip = np.stack(processed, axis=0).astype(np.float32) / 255.0
    clip = np.transpose(clip, (3, 0, 1, 2))  # (C, T, H, W)
    clip = np.expand_dims(clip, 0)           # (1, 3, T, H, W)

    norm = NormalizeVideo(MEAN, STD)
    return norm(torch.from_numpy(clip).float())


# --- Amostragem uniforme de frames ---
def uniform_sample(frames, num=CLIP_LEN):
    """
    Amostra uniformemente 'num' frames de uma sequência.
    Exemplo: se tem 150 frames e num=16, escolhe 16 espaçados igualmente.
    """
    if len(frames) == 0:
        raise ValueError("Lista de frames vazia.")

    if len(frames) < num:
        idxs = np.linspace(0, len(frames) - 1, num=num, dtype=int)
    else:
        step = len(frames) / num
        idxs = [int(i * step) for i in range(num)]
    return [frames[i] for i in idxs]
