import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent logging across services."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
