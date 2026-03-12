from pydub import AudioSegment
import numpy as np
import soundfile as sf
import resampy
from scipy.signal import get_window

# Config
FS = 48000
INPUT_PATH = "main_audio.wav"  # Now using pydub for wav
OUTPUT_PATH = "processed_mix.wav"
PLAY_AFTER = True

# Denoiser settings (for later usage in your script)
FRAME = 256
HOP = 256
WINDOW = get_window('hann', FRAME, fftbins=True).astype(np.float32)
NOISE_FLOOR_ALPHA = 0.98
FLOOR_BIAS_DB = 15.0
MAX_ATTEN_DB = 12.0

# Load the audio file using pydub
def load_audio_file(file_path):
    # Using pydub to load .wav files
    audio = AudioSegment.from_wav(file_path)
    samples = np.array(audio.get_array_of_samples())
    samples = samples.reshape((-1, 2))  # Assuming stereo (2 channels)
    sr = audio.frame_rate
    return samples, sr

# Generate ambient audio by extracting a quiet part of the program audio
def generate_ambient_from_program(program_path, duration_seconds=5, threshold_db=-40.0):
    """
    Generate ambient noise from the program audio by extracting a quieter section.
    """
    program_audio, sr = load_audio_file(program_path)
    
    # Calculate the RMS (Root Mean Square) to identify quiet segments
    rms = np.sqrt(np.mean(program_audio ** 2, axis=0))  # RMS for each channel
    program_db = 20 * np.log10(np.maximum(rms, 1e-12))  # Convert RMS to dB
    
    # Extract a quiet segment (below the threshold)
    quiet_section = program_audio[program_db < threshold_db]
    
    # Limit duration to desired length for ambient noise
    ambient_audio = quiet_section[:sr * duration_seconds]
    
    # Return ambient noise instead of saving to a file
    return ambient_audio, sr

# Resample if needed to the target sample rate
def resample_if_needed(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    if x.ndim == 1:
        return resampy.resample(x, sr_in, sr_out)
    else:
        return np.stack([resampy.resample(x[:, 0], sr_in, sr_out),
                         resampy.resample(x[:, 1], sr_in, sr_out)], axis=1)

# Process the program and ambient audio (denoise and mix)
def process_audio(prog, amb, sr_p, sr_a):
    # Resample both if needed
    prog = resample_if_needed(prog, sr_p, FS)
    amb = resample_if_needed(amb, sr_a, FS)
    
    # For simplicity, let's just mix the program and ambient together
    mixed = prog + amb * 0.7  # Adjust ambient gain to mix with the program
    mixed = np.clip(mixed, -1.0, 1.0)  # Avoid clipping
    
    return mixed

# Main function to generate ambient audio, process it, and save the output
def main():
    # Load the main audio file
    prog, sr_p = load_audio_file(INPUT_PATH)
    
    # Generate ambient audio from the same file
    amb, sr_a = generate_ambient_from_program(INPUT_PATH)
    
    # Process audio (denoising, mixing, etc.)
    processed_audio = process_audio(prog, amb, sr_p, sr_a)
    
    # Save the processed output to a file
    sf.write(OUTPUT_PATH, processed_audio, FS)
    print(f"Processed file saved to: {OUTPUT_PATH}")

    # Optionally play back the processed audio
    if PLAY_AFTER:
        import sounddevice as sd
        sd.play(processed_audio, FS)
        sd.wait()

# Run the script
if __name__ == "__main__":
    main()
