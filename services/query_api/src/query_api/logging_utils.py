"""Structured JSON logging helper for CloudWatch Logs Insights."""

import json
import logging

logger = logging.getLogger("query_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def log_json(level: str, event: str, **fields) -> None:
    payload = {"level": level, "event": event, **fields}
    line = json.dumps(payload, default=str)
    if level == "ERROR":
        logger.error(line)
    else:
        logger.info(line)
