"""Resolve credentials without starting interactive authorization."""

import os
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, SecretStr


class AuthConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["api_key", "chatgpt"] = "api_key"
    api_key_env: str = "OPENAI_API_KEY"
    profile: str = "default"


class Credentials(BaseModel):
    token: SecretStr


class CredentialProvider(Protocol):
    def resolve(self) -> Credentials: ...


class EnvironmentCredential:
    def __init__(self, name: str):
        self.name = name

    def resolve(self) -> Credentials:
        if not os.getenv(self.name):
            raise ValueError(f"Credential environment variable {self.name} is not set")
        return Credentials(token=SecretStr(os.environ[self.name]))


def credential_provider(config: AuthConfig, *, directory: Path | None = None) -> CredentialProvider:
    if config.type == "api_key":
        return EnvironmentCredential(config.api_key_env)
    from litecode_agent.auth.chatgpt import ChatGPTCredential

    return ChatGPTCredential(config.profile, directory=directory)


def connected(config: AuthConfig) -> bool:
    if config.type == "api_key":
        return bool(os.getenv(config.api_key_env))
    from litecode_agent.auth.storage import CredentialStore

    return CredentialStore().load(config.profile).get("access_token") is not None
