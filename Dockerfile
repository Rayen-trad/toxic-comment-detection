FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /srv

# CPU build of torch: the CUDA one would triple the image size
COPY requirements.txt .
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

ARG MODEL_NAME=unitary/toxic-bert
ENV MODEL_NAME=${MODEL_NAME}
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification as M; \
AutoTokenizer.from_pretrained('${MODEL_NAME}'); M.from_pretrained('${MODEL_NAME}')"
ENV HF_HUB_OFFLINE=1

COPY app/ app/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
