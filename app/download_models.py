# python app/download_models.py

import shutil
import json
import os
from pathlib import Path
import sys
from TTS.utils.manage import ModelManager
from app.logger import logger

os.environ['COQUI_TOS_AGREED'] = "1"

def get_config(file: str):
    """Load configuration from a JSON file."""
    with open(file) as f:
        data = json.load(f)
        return data

def download_model(models_config_file:str="app/models/models_config.json"):
    """
    Download models and vocoders based on the provided configuration file.

    Args:
    models_config_file (str): Path to the models configuration file.
    """
    try:
        models_vocoder_config_all = get_config(os.path.abspath(models_config_file))

        for item_type in ["model", "vocoder"]:
            try:
                item_all = models_vocoder_config_all[f"{item_type}s"]
            except KeyError:
                logger.error(f"No {item_type} config entry found. Skipping download...")
                continue
            for item_i in item_all:
                item_full_name = item_i[f"{item_type}_full_name"]
                item_path = os.path.abspath(item_i[f"{item_type}_path"])

                # Create the output directory if it doesn't exist
                shutil.rmtree(item_path, ignore_errors=True)
                os.makedirs(item_path, exist_ok=True)

                # Initialize the model manager
                download_tmp_path = os.path.abspath("/tmp/tts-download")
                item_manager = ModelManager(
                    output_prefix=download_tmp_path, progress_bar=True
                )
                logger.info(f"Downloading {item_full_name}...")
                item_path_tmp, _, _ = item_manager.download_model(item_full_name)
                source_dir_tmp = Path(os.path.abspath(item_path_tmp))
                if item_type == "vocoder":
                    source_dir_tmp = source_dir_tmp.parent

                # Move files to the desired output path and Clean up temporary directory
                for file in source_dir_tmp.glob("*"):
                    shutil.move(str(file), item_path)
                shutil.rmtree(download_tmp_path)

                logger.info(f"Model downloaded successfully to: {item_path}")
        return True
    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    download_model()