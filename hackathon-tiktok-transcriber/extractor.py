import yt_dlp
import sys
import os
from faster_whisper import WhisperModel

def download_and_transcribe(url):
    temp_audio_filename = "temp_video_audio"
    temp_audio_path = f"/app/{temp_audio_filename}.mp3"
    output_text_path = "/app/output/transcription.txt"
    
    # 1. Configure yt-dlp to download temporary audio
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': f'/app/{temp_audio_filename}.%(ext)s',
        'quiet': True,
        'no_warnings': True
    }

    print("Step 1: Extracting audio stream from TikTok...")
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as e:
        print(f"Extraction failed: {e}")
        return

    # 2. Initialize the local transcription model
    print("Step 2: Initializing transcription model (this may take a moment on first run)...")
    # Using 'base' offers a great balance of speed and accuracy on a standard CPU.
    # Swap to 'tiny' if you want it to run even faster.
    model = WhisperModel("base", device="cpu", compute_type="int8")

    print("Step 3: Processing audio to text...")
    if not os.path.exists(temp_audio_path):
        print("Error: Audio file was not generated successfully.")
        return

    # Run the model over the file
    segments, info = model.transcribe(temp_audio_path, beam_size=5)
    
    # Combine the processed text segments
    full_transcript = ""
    for segment in segments:
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
        full_transcript += segment.text + " "
    # 3. Save the final result to the shared volume
    with open(output_text_path, "w", encoding="utf-8") as f:
        f.write(full_transcript.strip())
        
    print(f"\nSuccess! Final transcription saved to local volume.")

    # Clean up the temporary audio file inside the container
    if os.path.exists(temp_audio_path):
        os.remove(temp_audio_path)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_url = sys.argv[1]
        download_and_transcribe(target_url)
    else:
        print("Please provide a valid TikTok URL.")