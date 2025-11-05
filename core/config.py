import os

# --- Caminhos base ---
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# --- Modelos ---
MODEL_PATH_R3D18 = os.path.join(BASE_DIR, "models", "convulsao.pt")
MODEL_PATH_YOLO  = os.path.join(BASE_DIR, "models", "yolo_dog.pt")

# --- Câmeras monitoradas ---
CAMERAS = {
    "baia01": "rtsp://192.168.10.120:554/user=admin_password=tlJwpbo6_channel=0_stream=0&onvif=0.sdp?real_stream",  
}

# --- Backend Node.js ---

BACKEND_NODE_URL = "https://clinvet-backend.onrender.com/api/alerts"



# --- Parâmetros de vídeo e inferência ---
IMG_SIZE = 224
WINDOW_SECONDS = 10
CLIP_LEN = 32
CONF_THRESHOLD = 0.95
INFERENCE_INTERVAL = 5.0  # intervalo entre inferências em segundos

# --- Normalização usada no treino (R3D-18) ---
MEAN = [0.43216, 0.394666, 0.37645]
STD  = [0.22803, 0.22145, 0.216989]

CLASS_NAMES = ["normal", "convulsao"]

# --- YOLO ---
DOG_CLASS = "dog"
CONF_THRES = 0.4  # confiança mínima para detectar o cachorro

