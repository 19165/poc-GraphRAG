import logging
from rich.console import Console
from rich.logging import RichHandler

console = Console()

def setup_logger(name: str = "GraphRAG") -> logging.Logger:
    """Configures a structured Rich logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        rich_handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            rich_tracebacks=True,
            markup=True,
        )
        formatter = logging.Formatter("%(message)s")
        rich_handler.setFormatter(formatter)
        logger.addHandler(rich_handler)
    return logger

logger = setup_logger()
