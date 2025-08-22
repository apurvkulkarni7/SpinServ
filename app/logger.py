import logging
from logging.handlers import TimedRotatingFileHandler
import os
from dotenv import load_dotenv
load_dotenv()

LOG_DIR=os.environ["LOG_DIR"]

os.makedirs(LOG_DIR, exist_ok=True)

logging.root.handlers = []
logging.basicConfig(
    level=logging.DEBUG,
    handlers=[
        TimedRotatingFileHandler(
            filename=f'{LOG_DIR}/app.log',
            when='midnight',
            interval=1,
            backupCount=365,
            encoding='utf-8',
            utc=True
        )
    ],
    format='[%(asctime)s] [%(levelname)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger()