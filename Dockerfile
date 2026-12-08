# syntax=docker/dockerfile:1
# VoiceTut-TTS web app.
#   INSTALL_OMNIVOICE=true  (default) installs torch + the OmniVoice backbone for real speech.
#   INSTALL_OMNIVOICE=false builds a small image that only runs the model-free preview
#                           (start it with VOICETUT_MOCK=1).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VOICETUT_PORT=7860 \
    VOICETUT_MOCK=0

WORKDIR /app

# libsndfile: soundfile; ffmpeg: audio decoding for references and ASR;
# git: OmniVoice is installed from GitHub; gcc + libc6-dev: torch/triton kernel builds.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libsndfile1 ffmpeg git gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# Heavy, rarely changing layers first so code edits rebuild in seconds.
# torch is pinned so a rebuild can't silently move the model to a different runtime.
ARG INSTALL_OMNIVOICE=true
ARG TORCH_VERSION=2.11.0
RUN if [ "$INSTALL_OMNIVOICE" = "true" ]; then \
        pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
            --index-url https://download.pytorch.org/whl/cu128 && \
        pip install "git+https://github.com/k2-fsa/OmniVoice.git"; \
    fi

COPY pyproject.toml README.md LICENSE ./
COPY voicetut_tts ./voicetut_tts
COPY reference_speakers ./reference_speakers
COPY app.py ./

# Gradio 6 matches what OmniVoice installs; transformers (exact: it runs the model) and
# huggingface_hub pinned to versions OmniVoice is tested with.
RUN pip install ".[web]" "gradio>=6,<7" "transformers==5.26.0" "huggingface_hub>=2.4,<3"

# Voice check (speechbrain) for the real model only. The constraints file holds torch,
# torchaudio and numpy at the versions installed above, so it can't pull in another torch.
RUN if [ "$INSTALL_OMNIVOICE" = "true" ]; then \
        pip freeze | grep -iE '^(torch|torchaudio|numpy)==' > /tmp/constraints.txt && \
        pip install -c /tmp/constraints.txt ".[voice]" "speechbrain==1.1.2"; \
    fi

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"VOICETUT_PORT\",\"7860\")}/healthz', timeout=4)"

CMD ["python", "app.py"]
