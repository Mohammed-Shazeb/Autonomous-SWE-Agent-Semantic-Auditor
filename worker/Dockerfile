FROM python:3.14.5-slim

RUN python -m pip install --no-cache-dir pytest==9.1.1

ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
WORKDIR /case
USER 65534:65534
ENTRYPOINT ["/usr/bin/timeout", "--kill-after=2s"]
