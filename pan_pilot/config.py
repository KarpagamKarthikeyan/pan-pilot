"""Runtime configuration constants for pan-pilot."""

from pathlib import Path

# Webcam capture
CAPTURE_INTERVAL_SECONDS = 3.0  # how often to grab a frame for inference
JPEG_QUALITY = 75  # 0-100; lower = faster transit to model + browser

# Ollama vision model
OLLAMA_HOST = "http://localhost:11434"
VISION_MODEL = "moondream"
INFERENCE_TIMEOUT_SECONDS = 30.0
MIN_CONFIDENCE_TO_ADVANCE = 0.55

# Web UI
HTTP_HOST = "127.0.0.1"
HTTP_PORT = 8000

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECIPES_DIR = PROJECT_ROOT / "recipes"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
