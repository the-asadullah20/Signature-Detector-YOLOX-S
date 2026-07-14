import os


class Settings:
    PROJECT_NAME: str = "Signature Detection API"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"

    # Default detection settings
    DEFAULT_CONF_THRESHOLD: float = 0.35
    DEFAULT_IOU_THRESHOLD: float = 0.45
<<<<<<< HEAD
    INPUT_SIZE: tuple = (640, 640)
=======
    # No INPUT_SIZE here: SignatureDetector derives it from the loaded ONNX
    # graph's actual input shape, so it always tracks whatever the model was
    # exported at (see scripts/export_onnx.py, which sources it from exp.test_size).

    # Single canonical local/served filename -- keep this, upload_model.py's
    # path_in_repo, and the registry in sync. See MODEL_PATH docstring for the
    # registry cleanup this replaced (model.onnx, model_quantized.onnx,
    # best_ckpt_yolo_s.onnx, best_ckpt_yolo_s_trained.onnx were all in play before).
    MODEL_FILENAME: str = "model.onnx"

    @property
    def MODEL_PATH(self) -> str:
        env_path = os.getenv("MODEL_PATH", None)
        if env_path:
            return os.path.abspath(env_path)

        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        return os.path.join(root_dir, self.MODEL_FILENAME)

>>>>>>> b421c45c7f3a2a5565a997a692de4ed7fa20c048

settings = Settings()
