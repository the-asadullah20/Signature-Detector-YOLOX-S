import os


class Settings:
    PROJECT_NAME: str = "Signature Detection API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"

    # Default detection settings
    DEFAULT_CONF_THRESHOLD: float = 0.35
    DEFAULT_IOU_THRESHOLD: float = 0.45
    # No INPUT_SIZE here: SignatureDetector derives it from the loaded ONNX
    # graph's actual input shape, so it always tracks whatever the model was
    # exported at (see scripts/export_onnx.py, which sources it from exp.test_size).

    @property
    def MODEL_PATH(self) -> str:
        # 1. Check environment variable first
        env_path = os.getenv("MODEL_PATH", None)
        if env_path:
            return os.path.abspath(env_path)

        # 2. Check if a custom trained model exists in the root directory
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        trained_path = os.path.join(root_dir, "best_ckpt_yolo_s_trained.onnx")
        if os.path.exists(trained_path):
            return trained_path

        # 3. Fallback to the default placeholder model
        return os.path.join(root_dir, "best_ckpt_yolo_s.onnx")


settings = Settings()
