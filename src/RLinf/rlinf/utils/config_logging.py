"""Redact credentials from saved/logged configuration without changing runtime values."""


def redact_config(value):
    """Return a recursively copied config with credential fields removed."""
    if isinstance(value, dict):
        return {
            key: "<redacted>"
            if str(key)
            .lower()
            .endswith(
                (
                    "api_key",
                    "api_keys",
                    "password",
                    "secret",
                    "access_token",
                    "auth_token",
                )
            )
            else redact_config(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_config(item) for item in value]
    return value
