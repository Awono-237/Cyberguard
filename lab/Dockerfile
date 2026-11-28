FROM python:3.12-slim

RUN useradd --create-home --shell /bin/bash cyberlab \
    && mkdir -p /app /lab_logs \
    && chown -R cyberlab:cyberlab /app /lab_logs

WORKDIR /app
COPY --chown=cyberlab:cyberlab . /app/lab

USER cyberlab
ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "lab.run_container_sim"]
