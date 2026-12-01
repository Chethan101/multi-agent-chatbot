# Nexus container - used by Render (free web service), Hugging Face Spaces, or any Docker host.
# The API key is NOT in the image: set GOOGLE_API_KEY / LLM_PROVIDER / APP_PASSWORD
# as secrets (environment variables) on the hosting platform.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
# the Streamlit version and the deploy tool aren't needed in the container
RUN grep -v -E "^(streamlit|huggingface_hub)" requirements.txt > req.txt && pip install -r req.txt

COPY --chown=user . .
USER user
EXPOSE 7860
# hosts like Render pass the port in $PORT; Hugging Face uses 7860
CMD ["sh", "-c", "python server.py --port ${PORT:-7860}"]
