FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --frozen

COPY src ./src
COPY samples ./samples
COPY .streamlit ./.streamlit
COPY entrypoint.sh ./
RUN chmod +x entrypoint.sh

EXPOSE 8501 8502

CMD ["./entrypoint.sh"]
