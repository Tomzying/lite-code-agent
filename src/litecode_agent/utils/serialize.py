from typing import Any

UNSET = object()


def recursive_merge(*dictionaries: dict | None) -> dict:
    """Merge multiple dictionaries recursively.

    Later dictionaries take precedence over earlier ones.
    Nested dictionaries are merged recursively.
    UNSET values are skipped.
    """
    if not dictionaries:
        return {}
    result: dict[str, Any] = {}
    for d in dictionaries:
        if d is None:
            continue
        for key, value in d.items():
            if value is UNSET:
                continue
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = recursive_merge(result[key], value)
            elif isinstance(value, dict):
                # Recursively merge dict values to filter out nested UNSET values
                result[key] = recursive_merge(value)
            else:
                result[key] = value
    return result


def public_config(value: Any) -> Any:
    """Omit inline credentials from persisted settings without mutating runtime options."""
    if isinstance(value, list):
        return [public_config(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        name = str(key).lower().replace("-", "_")
        if name in {"headers", "extra_headers", "default_headers", "authorization", "cookie", "credentials"}:
            continue
        if name.endswith(("api_key", "apikey", "password", "secret", "token", "private_key", "access_key")):
            continue
        result[key] = public_config(item)
    return result
