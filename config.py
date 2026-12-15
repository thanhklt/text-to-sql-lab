from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OPENAI_KEY: str
    OPENAI_URL: str
    OPENAI_MODEL: str = "gemini-2.5-flash"

    model_config = SettingsConfigDict(
        env_file= ".env",
        extra= "ignore"
    )

Config = Settings()
