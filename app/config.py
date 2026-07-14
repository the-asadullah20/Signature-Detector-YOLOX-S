import os

class Settings:
    PROJECT_NAME: str = "Signature Detection API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    
    # Path to the exported ONNX model
    MODEL_PATH: str = os.getenv(
        "MODEL_PATH", 
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "best_ckpt_yolo_s.onnx"))
    )
    
    # Default detection settings
    DEFAULT_CONF_THRESHOLD: float = 0.35
    DEFAULT_IOU_THRESHOLD: float = 0.45
    INPUT_SIZE: tuple = (640, 640)

settings = Settings()
