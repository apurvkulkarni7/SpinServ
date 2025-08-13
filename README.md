# SpInServ: Speech Intelligence Service

## Overview

SpInServ (Speech Intelligence Service) is a unified Text‑to‑Speech (TTS) and
Speech‑to‑Text (STT) platform that lets you:

- Generate natural‑sounding voice from any text (usin XTTS‑V2, Kokoro).
- Transcribe audio to text in multiple languages.
- Translate transcriptions to a target language of your choice.
- Generate subtitles in SRT format

## Requirements

### Software

- Python 3.12+
  - [Python venv](https://docs.python.org/3/library/venv.html)
- [ffmpeg](https://ffmpeg.org/download.html)
- [Docker](https://docs.docker.com/engine/install/)

### Hardware

- 8GB Memory (RAM)
- 10 GB Disk space

## Getting Started

### Local Machine

1. Clone the repository.
2. Copy the `.env.template` file to `.env` and configure the environment variables.
   - The `.env` file contains `OPENAI_API_KEY` information. For ScaDS.AI
     employees, this can be obtained from [ScaDS.AI's LLM Services](https://llm.scads.ai/)
3. Download models using: `run --download-models`
4. Run `./run --dev` or `./run --prod` to start the application.

### Docker

1. Build the Docker image using the provided Dockerfile.
   ```bash
   docker build -t spinserv .
   ```
2. Copy the .env.template file to .env and configure the environment variables.
3. To start the service in development mode, use the following command:

   ```bash
   docker compose up spinserv-dev
   ```

   This will run the service with the command `python -m app.main`.

4. To start the service in production mode, use the following command:
   ```bash
   docker compose spinserv-prod
   ```
   This will run the service with the command
   ```bash
   gunicorn -w 1 --timeout 60 -k uvicorn.workers.UvicornWorker --bind "$HOST_SERVER_IP:$HOST_SERVER_PORT" --log-level info app.main:app`.
   ```

## Usage

- The application will be available at [http://localhost:7860](http://localhost:5000) (default port).

![spinserv](spinserv.mp4)

## Notes

- The `.env` file should be configured before running the application.
- The `run` script will automatically create a virtual environment and install necessary packages if they do not exist.

## Future Development

- Support for additional text-to-speech models will be added in future updates.
- Real‑time WebSocket transcription & synthesis
- Management of models via a seperate service
- Custom prompts for transcription
