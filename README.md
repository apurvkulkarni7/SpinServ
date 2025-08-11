# Text To Speech

## Overview

A simple text-to-speech application utilizing the XTTSV2 model, with future support for additional models.

## Requirements

* Python 3.11+

## Getting Started

### Local Machine

1. Clone the repository.
2. Copy the `.env.template` file to `.env` and configure the environment variables.
3. Download models using: `run --download-models` 
4. Run `./run --dev` or `./run --prod` to start the application.

### Docker

1. Build the Docker image using the provided Dockerfile.
    ```bash
    docker build -t spinserv .
    ```
2. To start the service in development mode, use the following command:
    ```bash
    docker compose up spinserv-dev
    ```
   This will run the service with the command `python -m app.main`.

3. To start the service in production mode, use the following command:
    ```bash
    docker compose spinserv-prod
    ```
   This will run the service with the command
    ```bash
    gunicorn -w 1 --timeout 60 -k uvicorn.workers.UvicornWorker --bind "$HOST_SERVER_IP:$HOST_SERVER_PORT" --log-level info app.main:app`.
    ```

## Usage

* The application will be available at [http://localhost:7860](http://localhost:5000) (default port).

## Notes

* The `.env` file should be configured before running the application.
* The `run` script will automatically create a virtual environment and install necessary packages if they do not exist.

## Future Development

* Support for additional text-to-speech models will be added in future updates.
