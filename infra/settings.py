from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    env: Literal["dev", "prod"] = "dev"
    random_seed: int = 42
    test_size: float = 0.2

    model_config = {"env_file": ".env", "env_prefix": "INS_"}


settings = Settings()
