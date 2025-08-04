FROM python:3.11.0-slim
WORKDIR /app

ENV COQUI_TOS_AGREED="1"

RUN apt update && apt upgrade -y

COPY requirements.txt .

RUN python -m venv venv && \
    . venv/bin/activate && \
    pip install --upgrade pip && \
    pip install -r requirements.txt

COPY ./app /app/app/
COPY ./run /app/

RUN . venv/bin/activate && \
    python app/download_models.py

ENTRYPOINT ["./run"]