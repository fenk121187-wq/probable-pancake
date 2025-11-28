"""Utility functions and helpers for Agent0."""
import logging
from typing import Optional


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Get a configured logger for the given module name.
    
    Args:
        name: Logger name (typically __name__)
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Only configure if not already configured
    if not logger.handlers:
        logger.setLevel(level)
        
        # Create console handler with formatting
        handler = logging.StreamHandler()
        handler.setLevel(level)
        
        # Create formatter
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        
        # Add handler to logger
        logger.addHandler(handler)
    
    return logger


def ensure_directory(path: str) -> None:
    """Ensure a directory exists, creating it if necessary.
    
    Args:
        path: Directory path
    """
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)


def dict_to_namespace(d: dict):
    """Convert dict to SimpleNamespace for easy attribute access.
    
    Args:
        d: Dictionary to convert
        
    Returns:
        SimpleNamespace with dict keys as attributes
    """
    from types import SimpleNamespace
    return SimpleNamespace(**d)


def load_config_with_defaults(config_path: str, defaults: Optional[dict] = None) -> dict:
    """Load YAML config with optional defaults.
    
    Args:
        config_path: Path to YAML config file
        defaults: Default values dict
        
    Returns:
        Merged config dictionary
    """
    import yaml
    from pathlib import Path
    
    logger = get_logger(__name__)
    
    # Start with defaults
    config = defaults.copy() if defaults else {}
    
    # Load and merge user config
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file) as f:
            user_config = yaml.safe_load(f) or {}
            config.update(user_config)
            logger.info(f"Loaded config from {config_path}")
    else:
        logger.warning(f"Config file not found: {config_path}, using defaults")
    
    return config
