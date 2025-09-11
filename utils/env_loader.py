import os
import yaml
import json
import logging

def load_env_from_yaml(env_name: str, config: dict):
    file_map = config.get("env_vars", {})
    yaml_file = file_map.get(env_name)

    if not yaml_file:
        raise ValueError(f"No YAML path configured for env: {env_name}")

    with open(yaml_file, "r") as f:
        config = yaml.safe_load(f)

    logging.info("*****LOADING ENVIRONMENT VARIABLES FROM YAML*****")

    for key, value in config.items():
        if key == "env" and isinstance(value, list):
            for entry in value:
                name = entry.get("name")
                val = entry.get("value")
                if val is not None:
                    os.environ[name] = str(val)
                    logging.info(f"set env var: {name} = {val}")
                else:
                    logging.warning(f"Skipping env var: {name} (no 'value' found)")
        elif isinstance(value, dict) or isinstance(value, list):
            logging.info(f"skipped setting complex key: {key}")
        else:
            os.environ[key] = str(value)
            logging.info(f"set env var: {key} = {value}")

    logging.info("YAML environment variables loaded successfully.")
