from pathlib import Path
import yaml


def load_yaml_config(config_path: str) -> dict:
    """
    YAML config dosyasını yükler.
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def merge_configs(base_config: dict, override_config: dict) -> dict:
    """
    Base config ile branch-specific config'i recursive olarak birleştirir.
    """
    merged = base_config.copy()

    for key, value in override_config.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged