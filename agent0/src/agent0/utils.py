"""Small helper utilities used across the scaffold."""
import logging


def get_logger(name: str = "agent0"):
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger(name)
