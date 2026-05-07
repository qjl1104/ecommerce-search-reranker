import yaml
import os
from pathlib import Path

class ConfigDict(dict):
    """一个支持通过属性访问字典键的包装器 (dot-notation)"""
    def __getattr__(self, key):
        if key in self:
            value = self[key]
            if isinstance(value, dict):
                return ConfigDict(value)
            return value
        raise AttributeError(f"Config object has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

def load_config(config_path: str = "configs/config.yaml") -> ConfigDict:
    """加载 YAML 配置文件并返回 ConfigDict"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
        
    with open(path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
        
    return ConfigDict(config_data)

# 默认单例配置
config = None
def get_config(config_path: str = "configs/config.yaml"):
    global config
    if config is None:
        config = load_config(config_path)
    return config
