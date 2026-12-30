from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_ENV_FILE_PATHS = (
    str(_BACKEND_DIR / ".env"),
    str(_BACKEND_DIR.parent / ".env"),
    ".env",
    "backend/.env",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILE_PATHS,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "dev"
    API_BASE_URL: str = "http://localhost:8000"
    FRONTEND_ORIGIN: str = "http://localhost:5173"

    # MongoDB settings (single cluster, two segregated databases)
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB_AUTH: str = "go24_auth"
    MONGO_DB_COMPLAINTS: str = "go24_complaints"

    # Optional Redis for rate-limiting
    REDIS_URL: Optional[str] = None

    # JWT Authentication settings
    JWT_SECRET: str = "dev-jwt-secret-please-change-in-production-min-32-chars"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TTL_MIN: int = 15
    JWT_REFRESH_TTL_DAYS: int = 7

    # OTP and Verification settings
    OTP_HMAC_SECRET: str = "dev-otp-hmac-secret-please-change-in-production-min-32-chars"
    OTP_TTL_MINUTES: int = 10
    OTP_COOLDOWN_SECONDS: int = 60
    OTP_MAX_PER_HOUR: int = 3
    OTP_MAX_ATTEMPTS: int = 3
    EMAIL_VERIFICATION_TTL_HOURS: int = 24

    # Email provider (Brevo) settings
    BREVO_API_KEY: str = ""
    BREVO_API_URL: str = "https://api.brevo.com/v3/smtp/email"
    EMAIL_SENDER_NAME: str = "Go-24"
    EMAIL_SENDER_ADDRESS: str = "noreply@go24.in"

    # Captcha settings
    CAPTCHA_SECRET: str = ""

    # Storage settings
    STORAGE_PROVIDER: str = "mongo"  # "mongo", "local", or "s3"
    MEDIA_URL_TTL_SECONDS: int = 86400
    STORAGE_LOCAL_DIR: str = "storage"
    STORAGE_BUCKET_PRIVATE: str = "go24-evidence-private"
    STORAGE_BUCKET_PUBLIC: str = "go24-evidence-public"
    S3_ENDPOINT_URL: Optional[str] = None
    S3_REGION_NAME: Optional[str] = "ap-south-1"
    S3_ACCESS_KEY_ID: Optional[str] = None
    S3_SECRET_ACCESS_KEY: Optional[str] = None

    # Complaint and Upload limits
    MAX_UPLOAD_MB: int = 10
    DAILY_COMPLAINT_LIMIT: int = 10

    # Place search, geocoding & OpenStreetMap compliance settings
    PLACE_SEARCH_RATE_LIMIT_PER_MIN: int = 60
    REVERSE_GEOCODE_RATE_LIMIT_PER_MIN: int = 30
    PHOTON_ENABLED: bool = False
    PHOTON_BASE_URL: str = "https://photon.komoot.io"
    NOMINATIM_REVERSE_ENABLED: bool = False
    NOMINATIM_BASE_URL: str = "https://nominatim.openstreetmap.org"
    GEOCODER_USER_AGENT: str = "Go24-Mysuru/0.2"
    GEOCODER_CONTACT_EMAIL: str = ""

    # Legal / Consent
    POLICY_VERSION: str = "1.0"

    # AI Vision and Upvote settings
    AI_ENABLED: bool = True
    AI_PROVIDER: str = "off"  # "local", "ensemble", "gemini", "fake", or "off"
    AI_PILOT_ADVISORY: bool = False
    AI_MODEL: str = "gemini-2.5-flash"
    GEMINI_API_KEY: str = ""
    AI_TIMEOUT_SECONDS: int = 20
    AI_DAILY_CALL_LIMIT: int = 500
    ASSISTANT_ENABLED: bool = True
    ASSISTANT_MAX_MESSAGE_CHARS: int = 800
    ASSISTANT_TIMEOUT_SECONDS: int = 20
    ASSISTANT_RATE_LIMIT_PER_HOUR: int = 30
    ASSISTANT_MAX_HISTORY_TURNS: int = 6
    AI_CATEGORY_MISMATCH_THRESHOLD: Optional[float] = None
    AI_GENERATED_SUSPECT_THRESHOLD: float = 0.8
    AI_MODEL_DIR: str = "models/current"
    AI_ENSEMBLE_MODEL_PATH: str = "models/ai_services/civic_issue_model.joblib"
    AI_RELEVANCE_THRESHOLD: float = 0.35
    AI_LOCAL_MAX_CONCURRENCY: int = 2
    AI_LOCAL_MAX_QUEUE: int = 16
    AI_LOCAL_TIMEOUT_SECONDS: int = 5
    DUPLICATE_TEXT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    DUPLICATE_RADIUS_METERS: float = 20.0
    UPVOTE_DAILY_LIMIT: int = 20
    UPVOTE_RADIUS_METERS: float = 50.0

    # Evidence gate policy settings
    EVIDENCE_POLICY_STRICT: bool = True
    EVIDENCE_LOCATION_GATE_ENABLED: bool = True
    EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED: bool = False
    EVIDENCE_MAX_AGE_HOURS: float = 24.0
    EVIDENCE_MAX_FUTURE_SKEW_MINUTES: float = 10.0
    EVIDENCE_GPS_MAX_DISTANCE_M: float = 1000.0
    EVIDENCE_ALLOW_UNVERIFIED_CAMERA_ORIGINAL: bool = True
    EVIDENCE_CAPTURE_SESSION_TTL_MINUTES: int = 10
    EVIDENCE_DAILY_REJECTION_LIMIT: int = 15
    EVIDENCE_REJECTION_RETENTION_DAYS: int = 90
    EVIDENCE_REPEAT_REJECTION_PHASH_DISTANCE: int = 4

    # Seed credentials
    FIRST_ADMIN_EMAIL: str = "admin@go24.in"
    FIRST_ADMIN_PASSWORD: str = "Admin@Go24Mysuru2026!"
    ROADS_OFFICER_EMAIL: str = "roads.officer@mysuru.gov.in"
    ROADS_OFFICER_PASSWORD: str = "Roads@Officer2026!"
    SANITATION_OFFICER_EMAIL: str = "sanitation.officer@mysuru.gov.in"
    SANITATION_OFFICER_PASSWORD: str = "Sanitation@Officer2026!"
    ADMIN_FALLBACK_EMAIL: str = "admin-fallback@go24.in"

    # Public landing stats (threshold-gated, cached aggregate)
    PUBLIC_STATS_MIN_COMPLAINTS: int = 25
    PUBLIC_STATS_MIN_FEEDBACK: int = 10
    PUBLIC_STATS_CACHE_TTL_SECONDS: int = 300

    @property
    def is_dev(self) -> bool:
        return self.APP_ENV.lower() == "dev"


settings = Settings()
