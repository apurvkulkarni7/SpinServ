FROM python:3.12.0-slim

WORKDIR /app

ENV COQUI_TOS_AGREED="1"

RUN apt update && apt upgrade -y && apt install -y ffmpeg

COPY requirements.txt .

RUN python -m venv venv && \
    . venv/bin/activate && \
    pip install --upgrade pip && \
    pip install -r requirements.txt

COPY ./app /app/app/
COPY ./run /app/

RUN chmod +x ./run

RUN ./run --download-models