from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mongodb_uri: str = "mongodb://localhost:27017"   # was: mongo_uri
    mongodb_db: str = "ar_inspection"                # was: mongo_db
    mongo_collection_inspections: str = "inspections"
    mongo_collection_users: str = "users"

    yolo_model_path: str = "weights/best.pt"
    yolo_confidence: float = 0.45
    yolo_img_size: int = 640

    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "anthropic/claude-3.5-sonnet"
    openrouter_http_referer: str | None = None
    openrouter_x_title: str | None = None

    cors_allow_origins: str = "*"

    jwt_secret_key: str = "change-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    frontend_base_url: str | None = None

    google_client_id: str | None = None
    google_client_secret: str | None = None
    github_client_id: str | None = None
    github_client_secret: str | None = None

    oauth_redirect_uri_google: str = "http://localhost:8000/auth/oauth/google/callback"
    oauth_redirect_uri_github: str = "http://localhost:8000/auth/oauth/github/callback"


settings = Settings()