"""Discover model names from explicitly configured OpenAI-compatible services."""

from concurrent.futures import ThreadPoolExecutor

import requests
from pydantic import BaseModel, Field

from litecode_agent.auth import AuthConfig, connected, credential_provider
from litecode_agent.auth.storage import CredentialStore
from litecode_agent.config import get_config_from_spec
from litecode_agent.models import get_model_class


class ModelCatalog(BaseModel):
    provider: str
    api_base: str
    api_key_env: str | None = None
    auth: AuthConfig | None = None
    model_class: str = "litellm"
    model_kwargs: dict = Field(default_factory=dict)


def catalog_auth(catalog: ModelCatalog) -> AuthConfig:
    return catalog.auth or AuthConfig(api_key_env=catalog.api_key_env or "OPENAI_API_KEY")


def fetch_models(catalog: ModelCatalog) -> dict[str, dict]:
    auth = catalog_auth(catalog)
    if auth.type == "chatgpt" and catalog.api_base.rstrip("/") != "https://api.openai.com/v1":
        raise ValueError("ChatGPT model discovery requires the official OpenAI API")
    response = requests.get(
        catalog.api_base.rstrip("/") + "/models",
        headers={"Authorization": "Bearer " + credential_provider(auth).resolve().token.get_secret_value()},
        timeout=8,
    )
    response.raise_for_status()
    payload = response.json()
    items = ([item for item in payload["models"] if item.get("visibility") == "list"]
             if auth.type == "chatgpt" else payload["data"])
    adapter = get_model_class("", catalog.model_class)
    builder = getattr(adapter, "connection_config", None)
    connection = (builder(catalog.api_base, auth, catalog.model_kwargs) if callable(builder) else
                  {"api_key_env": auth.api_key_env, "model_kwargs": catalog.model_kwargs | {"api_base": catalog.api_base}})
    return {
        item.get("slug", item.get("id")): {
            "model_name": f"{catalog.provider}/{item.get('slug', item.get('id'))}",
            "model_class": catalog.model_class,
            **connection,
        }
        for item in items
    }


def available_models(current: dict, options: dict, catalogs: dict | None = None) -> tuple[dict, list[str]]:
    configured = {}
    for name, value in (get_config_from_spec("model_catalogs.yaml") if catalogs is None else catalogs).items():
        catalog = ModelCatalog.model_validate(value)
        auth = catalog_auth(catalog)
        accounts = (list(dict.fromkeys([auth.profile, *CredentialStore().profiles()]))
                    if auth.type == "chatgpt" else [auth.profile])
        for profile in accounts:
            selected = auth.model_copy(update={"profile": profile})
            if connected(selected):
                configured[name if profile == auth.profile else f"{name}:{profile}"] = catalog.model_copy(update={"auth": selected})
    profiles = {current["model_name"]: current}
    warnings = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {name: pool.submit(fetch_models, catalog) for name, catalog in configured.items()}
        for name, future in pending.items():
            if error := future.exception():
                warnings.append(f"{name}: model list unavailable ({type(error).__name__})")
            else:
                profiles.update({f"{name}/{model}": profile for model, profile in sorted(future.result().items())})
    return profiles | options, warnings
