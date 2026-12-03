FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-extras.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-extras.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY configs ./configs
RUN pip install --no-cache-dir --no-deps -e .
ENTRYPOINT ["prlab"]
