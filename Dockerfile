# Hugging Face Spaces (Docker) image for MedLab.  Local run:  docker build -t medlab . && docker run -p 7860:7860 medlab
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt
# Bake the pretrained models into the image so the first visitor doesn't wait for downloads
RUN python -c "from transformers import AutoModel, AutoImageProcessor, ASTFeatureExtractor, ASTForAudioClassification; \
AutoModel.from_pretrained('facebook/dinov2-small'); AutoImageProcessor.from_pretrained('facebook/dinov2-small'); \
ASTFeatureExtractor.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593'); ASTForAudioClassification.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593'); \
from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
COPY --chown=user . .
# Donate-a-Cry corpus (Open Database License) for the example clips
RUN git clone --depth 1 https://github.com/gveres/donateacry-corpus data/cry/raw \
    && rm -rf data/cry/raw/.git data/cry/raw/donateacry-android-upload-bucket data/cry/raw/donateacry-ios-upload-bucket
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port", "7860", "--server.address", "0.0.0.0", "--server.enableXsrfProtection", "false"]
