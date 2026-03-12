import numpy as np
import soundfile as sf
import resampy
from scipy.signal import get_window
from collections import deque

print("SCRIPT STARTED")

# ======================================
# CONFIGURATION
# ======================================

FS = 48000
PROGRAM_PATH = "program.wav"
AMBIENT_PATH = "ambient.wav"
OUTPUT_PATH = "processed_mix.wav"

PLAY_AFTER = False

# Denoiser settings
# Denoiser settings
FRAME = 1024
HOP = 512
WINDOW = get_window('hann', FRAME, fftbins=True).astype(np.float32)
NOISE_FLOOR_ALPHA = 0.98
FLOOR_BIAS_DB = 15.0
MAX_ATTEN_DB = 12.0

# Ambient transparency settings
AMBIENT_HIGHPASS_HZ = 120.0
EXP_THRESHOLD_DB = -40.0
EXP_KNEE_DB = 16.0
EXP_RATIO = 1.4
EXP_ATTACK_MS = 8.0
EXP_RELEASE_MS = 8.0
EXP_HOLD_MS = 240.0
MAX_EXP_ATTEN_DB = -15.0
PHASE_ALIGN_DELAY_SAMPLES = 0

# Gains and Safety
PROGRAM_GAIN = 1.05
AMBIENT_GAIN = 0.7
MIX_GAIN = 1.0
LIMITER_THRESHOLD = 0.98
LIMITER_RELEASE_MS = 50.0

# ======================================
# UTILITIES
# ======================================

def db_to_lin(db): return 10.0**(db/20.0)
def lin_to_db(x, eps=1e-12): return 20.0*np.log10(np.maximum(np.abs(x), eps))

# ======================================
# BIQUAD HP FILTER
# ======================================

def biquad_hp_init(fs, fc, q=np.sqrt(0.5)):
    w0 = 2*np.pi*fc/fs
    alpha = np.sin(w0)/(2*q)
    cosw0 = np.cos(w0)

    b0 = (1 + cosw0) / 2
    b1 = -(1 + cosw0)
    b2 = (1 + cosw0) / 2
    a0 = 1 + alpha
    a1 = -2 * cosw0
    a2 = 1 - alpha

    b = np.array([b0/a0, b1/a0, b2/a0], dtype=np.float32)
    a = np.array([1.0, a1/a0, a2/a0], dtype=np.float32)
    return b, a

class Biquad:
    def __init__(self, b, a, ch=2):
        self.b, self.a = b, a
        self.z = np.zeros((ch, 2), dtype=np.float32)
        self.ch = ch

    def process(self, x):
        if x.ndim == 1: x = x[:, None]
        y = np.empty_like(x)
        b0, b1, b2 = self.b
        _, a1, a2 = self.a

        for c in range(x.shape[1]):
            z1, z2 = self.z[c]
            xc = x[:, c]
            yc = np.empty_like(xc)
            for n in range(len(xc)):
                wn = xc[n] - a1*z1 - a2*z2
                yn = b0*wn + b1*z1 + b2*z2
                z2, z1 = z1, wn
                yc[n] = yn
            self.z[c] = [z1, z2]
            y[:, c] = yc
        return y

# ======================================
# SOFT-KNEE EXPANDER
# ======================================

class SoftKneeExpander:
    def __init__(self, fs, thr_db, knee_db, ratio, attack_ms, release_ms, hold_ms, max_atten_db):
        self.thr = thr_db
        self.knee = knee_db
        self.ratio = ratio
        self.attack = np.exp(-1.0/(fs*(attack_ms/1000.0)))
        self.release = np.exp(-1.0/(fs*(release_ms/1000.0)))
        self.hold_samples = int(fs*(hold_ms/1000.0))
        self.max_atten = max_atten_db
        self.env_db = -120.0
        self.gain_db = 0.0
        self.hold_counter = 0

    def process(self, x):
        y = np.empty_like(x)
        for n, xn in enumerate(x):
            in_db = lin_to_db(xn)
            over = in_db - self.thr

            if over < -self.knee/2:
                target = over/self.ratio
            elif over > self.knee/2:
                target = over/self.ratio
            else:
                # soft knee crossfade
                frac = (over + self.knee/2)/self.knee
                target = over * frac / self.ratio

            target = min(target, 0)
            target = max(target, self.max_atten)

            if target < self.gain_db:
                self.gain_db = self.attack*self.gain_db + (1-self.attack)*target
            else:
                self.gain_db = self.release*self.gain_db + (1-self.release)*target

            gain = db_to_lin(self.gain_db)
            y[n] = xn * gain
        return y

# ======================================
# SAFETY LIMITER
# ======================================

class SafetyLimiter:
    def __init__(self, fs, thr=0.98, release_ms=50.0):
        self.thr = thr
        self.release = np.exp(-1.0/(fs*(release_ms/1000.0)))
        self.g = 1.0

    def process(self, x):
        peak = np.max(np.abs(x))
        if peak > self.thr:
            self.g = min(self.g, self.thr/(peak+1e-12))
        else:
            self.g = self.release*self.g + (1-self.release)*1.0
        return x * self.g

# ======================================
# SPECTRAL GATE (DENOISER)
# ======================================

class SpectralGate:
    def __init__(self, frame, hop, window):
        self.frame = frame
        self.hop = hop
        self.win = window
        self.noise = None
        self.alpha = NOISE_FLOOR_ALPHA
        self.floor_bias = db_to_lin(FLOOR_BIAS_DB)
        self.min_gain = db_to_lin(-MAX_ATTEN_DB)
        self.win_norm = np.sum(self.win**2)/hop
        self.buf = np.zeros(frame, dtype=np.float32)

    def process(self, x):
        if x.ndim > 1:
            y = np.stack([self._process_mono(x[:,0]),
                          self._process_mono(x[:,1])], axis=1)
        else:
            y = self._process_mono(x)
        return np.clip(y, -1, 1)

    def _process_mono(self, x):
        out = np.zeros_like(x)
        i = 0
        while i < len(x):
            take = min(self.hop, len(x)-i)
            # Shift buffer left by hop
            self.buf[:-self.hop] = self.buf[self.hop:]

            # Insert new samples at the end
            self.buf[-take:] = x[i:i+take]


            X = np.fft.rfft(self.buf * self.win)
            mag = np.abs(X)

            if self.noise is None:
                self.noise = mag.copy()
            else:
                self.noise = self.alpha*self.noise + (1-self.alpha)*mag

            gate = np.maximum(mag/(self.noise*self.floor_bias + 1e-12), self.min_gain)
            Y = X*gate
            y = np.fft.irfft(Y).real
            out[i:i+take] += y[self.frame-self.hop:self.frame-self.hop+take]/self.win_norm
            i += take
        return out

# ======================================
# DELAY
# ======================================

class DelayLine:
    def __init__(self, delay_samples, channels=2):
        self.delay = max(0, int(delay_samples))
        self.channels = channels
        self.buffers = [deque([0.0]*self.delay, maxlen=self.delay) for _ in range(channels)]

    def process(self, x):
        if x.ndim == 1: x = x[:,None]
        y = np.empty_like(x)
        for c in range(x.shape[1]):
            buf = self.buffers[c]
            for n in range(x.shape[0]):
                buf.append(x[n,c])
                y[n,c] = buf[0]
        return y

# ======================================
# HELPERS
# ======================================

def ensure_stereo(x):
    if x.ndim == 1:
        return np.stack([x,x], axis=1)
    if x.shape[1] == 1:
        return np.repeat(x,2,axis=1)
    return x

def resample_if_needed(x, sr_in, sr_out):
    if sr_in == sr_out: return x.astype(np.float32)
    if x.ndim == 1:
        y = resampy.resample(x, sr_in, sr_out)
    else:
        yL = resampy.resample(x[:,0], sr_in, sr_out)
        yR = resampy.resample(x[:,1], sr_in, sr_out)
        y = np.stack([yL,yR],axis=1)
    return y.astype(np.float32)

def pad_to_match(a, b):
    n = max(a.shape[0], b.shape[0])
    def pad(x):
        if x.shape[0] < n:
            padlen = n - x.shape[0]
            if x.ndim == 1:
                return np.concatenate([x, np.zeros(padlen, dtype=x.dtype)])
            else:
                return np.vstack([x, np.zeros((padlen, x.shape[1]), dtype=x.dtype)])
        return x
    return pad(a), pad(b)

# ======================================
# MAIN PIPELINE
# ======================================

def main():
    print("=" * 60)
    print("AUDIO PROCESSING - SIMPLE MIX")
    print("=" * 60)

    # Step 1 -------------------------------------------------
    print("\n[Step 1/8] Loading audio files...")
    prog, sr_p = sf.read(PROGRAM_PATH, always_2d=False)
    amb, sr_a = sf.read(AMBIENT_PATH, always_2d=False)

    print(f" Program loaded: {len(prog)/sr_p:.2f}s @ {sr_p}Hz")
    print(f" Ambient loaded: {len(amb)/sr_a:.2f}s @ {sr_a}Hz")

    # Step 2 -------------------------------------------------
    print(f"\n[Step 2/8] Resampling to {FS}Hz...")
    prog = resample_if_needed(prog, sr_p, FS)
    amb = resample_if_needed(amb, sr_a, FS)
    print(" Resampling complete.")

    # Step 3 -------------------------------------------------
    print("\n[Step 3/8] Converting to Stereo...")
    prog = ensure_stereo(prog.astype(np.float32))
    amb = ensure_stereo(amb.astype(np.float32))
    print(f" Program shape : {prog.shape}")
    print(f" Ambient shape : {amb.shape}")

    # Step 4 -------------------------------------------------
    print("\n[Step 4/8] Denoising ambient signal...")
    denoiser = SpectralGate(FRAME, HOP, WINDOW)
    amb_denoised = denoiser.process(amb)
    print(" Ambient denoised.")

    # Step 5 -------------------------------------------------
    print("\n[Step 5/8] High-pass filtering ambient...")
    b, a = biquad_hp_init(FS, AMBIENT_HIGHPASS_HZ)
    hp = Biquad(b, a, ch=2)
    amb_filtered = hp.process(amb_denoised)
    print(" High-pass filter applied.")

    # Step 6 -------------------------------------------------
    print("\n[Step 6/8] Applying expansion...")

    # FIX #1: Use positive max attenuation (15dB)
    expander = SoftKneeExpander(
        FS,
        thr_db=EXP_THRESHOLD_DB,
        knee_db=EXP_KNEE_DB,
        ratio=EXP_RATIO,
        attack_ms=EXP_ATTACK_MS,
        release_ms=EXP_RELEASE_MS,
        hold_ms=EXP_HOLD_MS,
        max_atten_db=abs(MAX_EXP_ATTEN_DB)  # force positive
    )

    amb_expanded = np.zeros_like(amb_filtered)
    for ch in range(2):
        amb_expanded[:, ch] = expander.process(amb_filtered[:, ch])

    print(" Expansion complete.")

    # Step 7 -------------------------------------------------
    print("\n[Step 7/8] Mixing signals...")

    # Optional phase alignment
    if PHASE_ALIGN_DELAY_SAMPLES != 0:
        delay = DelayLine(PHASE_ALIGN_DELAY_SAMPLES, channels=2)
        amb_expanded = delay.process(amb_expanded)

    # FIX #2: pad to match lengths
    prog, amb_expanded = pad_to_match(prog, amb_expanded)

    # Apply gains
    prog *= PROGRAM_GAIN
    amb_expanded *= AMBIENT_GAIN

    mix = prog + amb_expanded
    print(" Mix complete.")

    # Step 8 -------------------------------------------------
    print("\n[Step 8/8] Applying safety limiter...")
    limiter = SafetyLimiter(FS, thr=LIMITER_THRESHOLD, release_ms=LIMITER_RELEASE_MS)
    mix = limiter.process(mix)
    mix *= MIX_GAIN
    print(" Limiting complete.")

    # Save --------------------------------------------------
    print(f"\nSaving output to: {OUTPUT_PATH}")
    sf.write(OUTPUT_PATH, mix, FS)
    print("Done! Output saved successfully.")
    print("=" * 60)

if __name__ == "__main__":
    main()



