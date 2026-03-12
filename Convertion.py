from pydub import AudioSegment

# Load the m4a file
audio = AudioSegment.from_file("program.m4a")

# Export to WAV if needed
audio.export("program.wav", format="wav")
