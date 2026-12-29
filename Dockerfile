FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config ./config
COPY src ./src
COPY examples ./examples
USER 65534:65534
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["python", "-m", "examples.basic_completion"]
