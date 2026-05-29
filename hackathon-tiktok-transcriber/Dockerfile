FROM python:3.11-slim

# Install ffmpeg (required by both yt-dlp and faster-whisper)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install yt-dlp and the optimized local transcription library
RUN pip install --no-cache-dir yt-dlp faster-whisper

COPY extractor.py .

# Create output folder for transcription results
RUN mkdir /app/output

CMD ["python", "extractor.py"]