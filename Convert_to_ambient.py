import wave
import numpy as np

def remove_vocals(input_path, output_path):
    # Open the input .wav file
    with wave.open(input_path, 'rb') as audio_file:
        # Get the audio parameters
        n_channels = audio_file.getnchannels()
        sample_width = audio_file.getsampwidth()
        framerate = audio_file.getframerate()
        n_frames = audio_file.getnframes()
        audio_params = (n_channels, sample_width, framerate)

        # Read all audio frames
        frames = audio_file.readframes(n_frames)

    # Convert the byte data to numpy array
    audio_data = np.frombuffer(frames, dtype=np.int16)
    
    if n_channels == 2:
        # Reshape the stereo data to separate left and right channels
        audio_data = audio_data.reshape(-1, 2)

        # Invert the right channel to cancel out vocals
        audio_data[:, 1] = -audio_data[:, 1]

        # Combine the channels (this will cancel out the vocals)
        output_data = audio_data[:, 0] + audio_data[:, 1]
    else:
        # If the file is not stereo, just pass the audio through
        output_data = audio_data

    # Convert the data back to bytes
    output_frames = output_data.astype(np.int16).tobytes()

    # Write the output to a new file
    with wave.open(output_path, 'wb') as output_file:
        output_file.setparams(audio_params)
        output_file.writeframes(output_frames)

    print(f"Background noise saved to {output_path}")

# Example usage
input_path = "main_audio.m4a"  # Path to your input file (stereo .m4a file)
output_path = "background_noise.m4a"  # Path to save the output without vocals

remove_vocals(input_path, output_path)
