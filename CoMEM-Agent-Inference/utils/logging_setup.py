"""Logging setup for the GUI Agent"""
import logging
from pathlib import Path
import argparse


def setup_logging(args: argparse.Namespace):
    """Setup logging configuration and return logging components"""
    if hasattr(args, 'result_dir') and args.result_dir:
        log_root = Path(args.result_dir)
    else:
        log_root = Path(".")

    LOG_FOLDER = log_root / "log_files" / args.evaluation_type / args.domain
    LOG_FOLDER.mkdir(parents=True, exist_ok=True)
    
    datetime = args.datetime
    LOG_FILE_NAME = str(LOG_FOLDER / f"log_{args.model}_{datetime}.log")
    
    logger = logging.getLogger("logger")
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_FILE_NAME)
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)

    # Set the log format
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    return datetime, LOG_FILE_NAME, logger 