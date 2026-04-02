"""
config.py — loads settings from .env file
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    CAMERA_SOURCE:         str | int = 0
    SLOTS_CONFIG:          str       = "slots_config.json"
    YOLO_MODEL:            str       = "yolov8s.pt"
    DETECTION_CONFIDENCE:  float     = 0.45
    OCR_COOLDOWN_FRAMES:   int       = 30
    API_HOST:              str       = "0.0.0.0"
    API_PORT:              int       = 8000
    DATABASE_URL:          str       = "sqlite+aiosqlite:///./parking.db"
    PROCESS_WIDTH:         int       = 1280
    PARKING_LOT_NAME:      str       = "Smart Parking System"

    class Config:
        env_file = ".env"

    def model_post_init(self, __context):
        # allow numeric camera source from env
        try:
            object.__setattr__(self, "CAMERA_SOURCE", int(self.CAMERA_SOURCE))
        except (ValueError, TypeError):
            pass


settings = Settings()
