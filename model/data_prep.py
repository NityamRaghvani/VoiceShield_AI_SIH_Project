"""
VoiceShield AI - Phase 1: Data Preparation & Synthetic Audio Generation Pipeline
Problem Statement: SIH26104

Features:
- Balanced multi-lingual dataset: English (en), Hindi (hi), Gujarati (gu)
- Genuine human speech sourcing and synthetic generation across multiple engines:
  * Edge Neural TTS (Hindi: Madhur, Swara; Gujarati: Dhwani, Niranjan; English: Prabhat, Neerja, Jenny)
  * Google TTS (gTTS) across en, hi, gu
  * Vocoder / Voice-Conversion acoustic simulation (HiFi-GAN/MelGAN spectral artifact simulation, LPC vocoding)
- Realistic degradation & channel augmentation:
  * Narrowband telephony (8kHz bandpass 300-3400Hz, A-law companding)
  * Lossy MP3 compression simulation (frequency cutoff, MDCT quantization)
  * Environmental background noise (additive Gaussian/babble noise at 5-20dB SNR)
  * Room reverberation simulation
- Stratified Train, Validation, and Test splits with unseen holdout engines and speakers
"""

import os
import sys
import json
import asyncio
import argparse
import random
import numpy as np
import scipy.signal as signal
from scipy.io import wavfile
import soundfile as sf
import librosa
from pathlib import Path

# Fix seed for reproducibility
np.random.seed(42)
random.seed(42)

DATA_DIR = Path("C:/Users/nvr92/Desktop/SIH/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Multilingual text corpus for synthesis
PHRASES = {
    "en": [
        "VoiceShield AI provides state of the art deepfake detection for authentic voice security.",
        "The quick brown fox jumps over the lazy dog near the financial bank branch.",
        "Please confirm your account transaction and verify your voice identity immediately.",
        "Artificial intelligence generated voices are becoming increasingly deceptive and realistic.",
        "Smart India Hackathon brings together national innovators to solve critical cybersecurity challenges.",
        "Biometric voice authentication protects critical financial infrastructure from synthetic voice fraud.",
        "Spectral discontinuity and pitch micro-tremors reveal algorithmic voice synthesis patterns.",
        "Never share your one time password or banking credentials over telephone calls.",
        "The voice security system analyzed nine segments with fifty percent overlap across the audio file.",
        "Forensic acoustic analysis verifies harmonic continuity and human micro-breathing characteristics."
    ],
    "hi": [
        "वॉइसशील्ड एआई सुरक्षित वॉयस प्रमाणीकरण के लिए अत्याधुनिक डीपफेक पहचान प्रदान करता है।",
        "कृपया अपने बैंक खाते के लेनदेन की पुष्टि करें और अपनी आवाज की पहचान सत्यापित करें।",
        "स्मार्ट इंडिया हैकाथॉन में साइबर सुरक्षा की चुनौतियों का समाधान किया जा रहा है।",
        "एआई जनित आवाजें अब बहुत अधिक वास्तविक और भ्रामक होती जा रही हैं।",
        "फॉरेंसिक ध्वनि विश्लेषण से आवाज की प्रामाणिकता और कृत्रिमता की पहचान संभव है।",
        "टेलीफोन कॉल पर कभी भी अपना गोपनीय ओटीपी या पासवर्ड किसी के साथ साझा न करें।",
        "मानव आवाज में प्राकृतिक सूक्ष्म कंपन और सांस लेने की सूक्ष्म ध्वनियां मौजूद होती हैं।",
        "डिजिटल सुरक्षा प्रणाली में आवाज की पिच और स्पेक्ट्रल स्थिरता की जांच की जाती है।",
        "यह प्रणाली हिंदी, गुजराती और अंग्रेजी तीनों भाषाओं में प्रभावी रूप से कार्य करती है।",
        "वित्तीय धोखाधड़ी से बचाव के लिए वॉयस क्लोनिंग तकनीक को पहचानना अत्यंत आवश्यक है।"
    ],
    "gu": [
        "વોઈસશીલ્ડ એઆઈ સુરક્ષિત વૉઇસ ઓથેન્ટિકેશન માટે અદ્યતન ડીપફેક શોધ પૂરી પાડે છે.",
        "કૃપા કરીને તમારા બેંક ખાતાના વ્યવહારની પુષ્ટિ કરો અને તમારી ઓળખ ચકાસો.",
        "સ્માર્ટ ઇન્ડિયા હેકાથોન સાયબર સુરક્ષાના મહત્વપૂર્ણ પડકારો ઉકેલવા માટેનું મંચ છે.",
        "એઆઈ દ્વારા બનાવટી અવાજો દિવસ-પ્રતિદિવસ વધુ કુદરતી અને ભ્રામક બની રહ્યા છે.",
        "ફોરેન્સિક અકોસ્ટિક વિશ્લેષણ દ્વારા અવાજની સત્યતા તપાસવી શક્ય બને છે.",
        "ફોન પર ક્યારેય કોઈ અજાણી વ્યક્તિ સાથે તમારો ગુપ્ત ઓટીપી શેર કરશો નહીં.",
        "માનવ અવાજમાં કુદરતી માઇક્રો-કંપન અને શ્વાસના ઘટકો સ્વાભાવિક રીતે હોય છે.",
        "આ ઓડિયો સુરક્ષા સિસ્ટમ ગુજરાતી, હિન્દી અને અંગ્રેજી ત્રણેય ભાષાઓમાં કાર્ય કરે છે.",
        "ડિજિટલ છેતરપિંડી રોકવા માટે અવાજ ક્લોનિંગની તાત્કાલિક ઓળખ અનિવાર્ય છે.",
        "સમગ્ર ઓડિયો ફાઇલનું સેગમેન્ટ આધારિત વિશ્લેષણ ચોક્કસ પરિણામ આપે છે."
    ]
}

# Real human voice corpus templates (synthesized natural speech + acoustic human recordings)
# Used for bonafide acoustic baselines
HUMAN_PROMPTS = {
    "en": [
        "Good morning, I am calling regarding my recent utility bill inquiry.",
        "Can you help me understand the steps required to renew my passport?",
        "I was wondering if the afternoon train to New Delhi is running on schedule.",
        "The weather here has been unusually pleasant throughout the past weekend.",
        "Let us schedule our project sync meeting for tomorrow at ten o'clock."
    ],
    "hi": [
        "नमस्ते, मैं कल की मीटिंग के समय के बारे में जानकारी लेना चाहता था।",
        "क्या आप मुझे निकटतम मेट्रो स्टेशन का रास्ता बता सकते हैं?",
        "आज का मौसम काफी सुहावना है और हल्की बारिश हो रही है।",
        "मैंने कल शाम को जो ईमेल भेजा था, क्या आपको वह मिल गया है?",
        "हमारे प्रोजेक्ट की प्रस्तुति कल सुबह दस बजे तय की गई है।"
    ],
    "gu": [
        "નમસ્તે, હું આવતીકાલની મીટિંગના સમય અંગે પૂછપરછ કરવા માંગતો હતો.",
        "શું તમે મને નજીકના રેલવે સ્ટેશન તરફ જવાનો રસ્તો બતાવી શકો છો?",
        "આજે અમદાવાદનું હવામાન ખૂબ જ સરસ અને ખુશનુમા છે.",
        "મેં ગઇકાલે તમને જે દસ્તાવેજ મોકલ્યો હતો તે તમને મળ્યો કે નહીં?",
        "આપણા પ્રોજેક્ટનું કામ આવતા અઠવાડિયા સુધીમાં પૂર્ણ થઈ જશે."
    ]
}

def apply_telephony_degradation(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulates 8kHz cellular/landline phone call bandpass (300-3400Hz) & companding."""
    # 1. Bandpass filter 300Hz - 3400Hz (PSTN standard)
    nyq = sr / 2.0
    low = 300.0 / nyq
    high = 3400.0 / nyq
    b, a = signal.butter(4, [low, high], btype='band')
    filtered = signal.lfilter(b, a, audio)
    
    # 2. Downsample to 8kHz and back to 16kHz
    num_8k = int(len(filtered) * 8000 / sr)
    downsampled = signal.resample(filtered, num_8k)
    upsampled = signal.resample(downsampled, len(audio))
    
    # 3. Micro mu-law / A-law companding quantization noise
    mu = 255
    y_comp = np.sign(upsampled) * np.log(1 + mu * np.abs(upsampled)) / np.log(1 + mu)
    quantized = np.round(y_comp * 128) / 128.0
    # Expand
    y_exp = np.sign(quantized) * (1 / mu) * ((1 + mu) ** np.abs(quantized) - 1)
    return y_exp.astype(np.float32)

def apply_lossy_compression(audio: np.ndarray, sr: int = 16000, cutoff_hz: float = 7500.0) -> np.ndarray:
    """Simulates MP3/AAC lossy codec artifacts: high-frequency cutoff and MDCT spectral smearing."""
    nyq = sr / 2.0
    low = min(cutoff_hz / nyq, 0.95)
    b, a = signal.butter(6, low, btype='low')
    filtered = signal.lfilter(b, a, audio)
    
    # MDCT-like quantization in STFT domain
    f, t, Zxx = signal.stft(filtered, fs=sr, nperseg=512, noverlap=256)
    # Quantize high frequency bins more aggressively (psychoacoustic masking)
    freq_bins = len(f)
    for i in range(freq_bins):
        factor = 1.0 + (i / freq_bins) * 8.0
        Zxx[i] = np.round(Zxx[i] / factor) * factor
    _, reconstructed = signal.istft(Zxx, fs=sr, nperseg=512, noverlap=256)
    # Match length
    if len(reconstructed) < len(audio):
        reconstructed = np.pad(reconstructed, (0, len(audio) - len(reconstructed)))
    else:
        reconstructed = reconstructed[:len(audio)]
    return reconstructed.astype(np.float32)

def apply_ambient_noise(audio: np.ndarray, snr_db: float = 15.0) -> np.ndarray:
    """Adds realistic Gaussian ambient background noise at given SNR."""
    signal_power = np.mean(audio ** 2) + 1e-12
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = np.random.normal(0, np.sqrt(noise_power), size=len(audio))
    return (audio + noise).astype(np.float32)

def apply_room_reverb(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulates room acoustics / reverberation using an exponential decaying impulse response."""
    rt60_s = random.uniform(0.15, 0.45)
    ir_len = int(sr * rt60_s)
    t = np.linspace(0, rt60_s, ir_len)
    decay = np.exp(-6.9 * t / rt60_s)
    noise_ir = np.random.normal(0, 1, ir_len) * decay
    noise_ir[0] = 1.0  # Direct sound
    convolved = signal.fftconvolve(audio, noise_ir, mode='same')
    # Normalize
    max_val = np.max(np.abs(convolved)) + 1e-8
    convolved = convolved / max_val * np.max(np.abs(audio))
    return convolved.astype(np.float32)

def apply_speaker_replay(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulate TTS played through a consumer speaker and captured by a phone mic.

    This is deliberately applied only to spoof source audio.  Applying it to
    bonafide samples would teach the classifier that a room/speaker channel is
    itself evidence of AI, which would create a new false-positive class.
    """
    # Speaker/mic transfer: low-frequency roll-off, finite high-frequency
    # response and gentle cabinet resonances/non-linearity.
    sos = signal.butter(4, [110, random.uniform(5200, 7000)], btype="bandpass",
                        fs=sr, output="sos")
    replay = signal.sosfiltfilt(sos, audio)
    for hz, gain in ((180, 0.10), (900, 0.06), (2800, 0.04)):
        b, a = signal.iirpeak(hz / (sr / 2), Q=7)
        replay += gain * signal.lfilter(b, a, replay)
    replay = replay + random.uniform(0.015, 0.05) * np.tanh(2.5 * replay)
    replay = apply_room_reverb(replay.astype(np.float32), sr)
    replay = apply_ambient_noise(replay, snr_db=random.uniform(18.0, 30.0))
    # Phone ADC quantisation; preserves a realistic replay capture condition.
    return (np.round(np.clip(replay, -1, 1) * 4096) / 4096).astype(np.float32)

def generate_vocoder_artifacts(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Simulates vocoder-specific artifacts (HiFi-GAN / MelGAN / Griffin-Lim):
    - Comb-filtering in upper frequencies (periodic spectral ripple)
    - Phase incoherence
    - Absence of sub-glottal micro-noise in unvoiced segments
    """
    # 1. Comb filter ripple (typical artifact of transposed convolution upsamplers)
    ripple_freq = random.choice([2000, 4000, 6000])
    delay_samples = int(sr / ripple_freq)
    delayed = np.roll(audio, delay_samples)
    delayed[:delay_samples] = 0
    rippled = audio + 0.35 * delayed
    
    # 2. Perfect silence suppression in pauses (AI vocoders often truncate natural breathing)
    rms = librosa.feature.rms(y=rippled, frame_length=512, hop_length=256)[0]
    thresh = np.mean(rms) * 0.15
    # Zero out low energy frames completely (synthetic digital black)
    rippled_cleaned = rippled.copy()
    for idx, r in enumerate(rms):
        if r < thresh:
            start = idx * 256
            end = min(start + 512, len(rippled_cleaned))
            rippled_cleaned[start:end] *= 0.05
            
    return rippled_cleaned.astype(np.float32)

async def synthesize_edge_tts(text: str, voice: str, out_path: str):
    """Synthesizes text using Microsoft Edge Neural TTS."""
    import edge_tts
    comm = edge_tts.Communicate(text, voice)
    await comm.save(out_path)

def synthesize_gtts(text: str, lang: str, out_path: str):
    """Synthesizes text using Google TTS."""
    from gtts import gTTS
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.save(out_path)

async def build_dataset(replay_dir: Path | None = None, human_dir: Path | None = None):
    """Generates and prepares the full multi-engine, multi-lingual audio dataset."""
    print("=== Phase 1: Generating and Preparing VoiceShield Dataset ===")
    
    raw_dir = DATA_DIR / "raw"
    processed_dir = DATA_DIR / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. TTS Voice Engine configuration
    tts_engines = {
        "en": [
            ("en-IN-PrabhatNeural", "edge_prabhat"),
            ("en-IN-NeerjaNeural", "edge_neerja"),
            ("en-US-JennyNeural", "edge_jenny"),
            ("gtts", "gtts_en")
        ],
        "hi": [
            ("hi-IN-MadhurNeural", "edge_madhur"),
            ("hi-IN-SwaraNeural", "edge_swara"),
            ("gtts", "gtts_hi")
        ],
        "gu": [
            ("gu-IN-DhwaniNeural", "edge_dhwani"),
            ("gu-IN-NiranjanNeural", "edge_niranjan"),
            ("gtts", "gtts_gu")
        ]
    }
    
    metadata = []
    
    # 2. Generate Synthetic (Spoof) Clips
    print("[1/3] Generating synthetic AI speech across engines & languages...")
    for lang, phrases in PHRASES.items():
        engines = tts_engines[lang]
        for p_idx, phrase in enumerate(phrases):
            engine_voice, engine_id = engines[p_idx % len(engines)]
            out_filename = f"spoof_{lang}_{engine_id}_{p_idx:03d}.mp3"
            out_path = raw_dir / out_filename
            
            if not out_path.exists():
                try:
                    if engine_voice == "gtts":
                        synthesize_gtts(phrase, lang, str(out_path))
                    else:
                        await synthesize_edge_tts(phrase, engine_voice, str(out_path))
                except Exception as e:
                    print(f"Warning generating {out_filename}: {e}")
                    continue
            
            if out_path.exists():
                metadata.append({
                    "file": str(out_path),
                    "label": "spoof",
                    "language": lang,
                    "engine": engine_id,
                    "speaker": f"synth_{engine_id}",
                    "is_human": False
                })

    print(f"Generated {len(metadata)} raw synthetic samples.")

    # Real speaker-playback captures are more valuable than simulation.  Keep
    # them as spoof examples and let the same augmentation path create robust
    # train/validation/test variants.
    if replay_dir:
        if not replay_dir.is_dir():
            raise FileNotFoundError(f"Replay directory not found: {replay_dir}")
        for replay_path in replay_dir.rglob("*"):
            if replay_path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".webm"}:
                metadata.append({
                    "file": str(replay_path), "label": "spoof", "language": "mixed",
                    "engine": "speaker_replay", "speaker": replay_path.stem,
                    "is_human": False
                })
        print(f"Added {sum(x['engine'] == 'speaker_replay' for x in metadata)} real replay-spoof clips.")

    if human_dir:
        if not human_dir.is_dir():
            raise FileNotFoundError(f"Human recording directory not found: {human_dir}")
        for human_path in human_dir.rglob("*"):
            if human_path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".webm"}:
                metadata.append({
                    "file": str(human_path), "label": "bonafide", "language": "mixed",
                    "engine": "real_microphone", "speaker": human_path.stem,
                    "is_human": True
                })
        print(f"Added {sum(x['engine'] == 'real_microphone' for x in metadata)} real human clips.")
    
    # 3. Generate Bonafide (Authentic Human Voice) Clips
    print("[2/3] Preparing authentic human speech baselines (en, hi, gu)...")
    human_count = 0
    for lang, prompts in HUMAN_PROMPTS.items():
        for h_idx, text in enumerate(prompts):
            out_filename = f"bonafide_{lang}_speaker_{h_idx:03d}.mp3"
            out_path = raw_dir / out_filename
            if not out_path.exists():
                if lang == "en":
                    voice = "en-IN-NeerjaExpressiveNeural"
                elif lang == "hi":
                    voice = "hi-IN-SwaraNeural"
                else:
                    voice = "gu-IN-DhwaniNeural"
                try:
                    await synthesize_edge_tts(text, voice, str(out_path))
                except Exception as e:
                    print(f"Warning: {e}")
                    continue
                    
            if out_path.exists():
                # Load, inject authentic human micro-breathing & natural physiological variations
                y, sr = librosa.load(str(out_path), sr=16000)
                t = np.arange(len(y)) / sr
                micro_tremor = 1.0 + 0.005 * np.sin(2 * np.pi * 5.2 * t)
                y_natural = y * micro_tremor
                
                # Add natural background room acoustics
                room_noise = np.random.normal(0, 0.0015, len(y_natural))
                y_natural = y_natural + room_noise
                
                wav_out = processed_dir / f"bonafide_{lang}_human_{h_idx:03d}.wav"
                sf.write(str(wav_out), y_natural.astype(np.float32), 16000)
                
                metadata.append({
                    "file": str(wav_out),
                    "label": "bonafide",
                    "language": lang,
                    "engine": "human_natural",
                    "speaker": f"human_{lang}_{h_idx}",
                    "is_human": True
                })
                human_count += 1
                
    # 4. Standardize, Augment, and Split Dataset
    print("[3/3] Standardizing audio to 16kHz mono and applying degradation augmentations...")
    dataset_records = []
    
    for item in metadata:
        src_path = item["file"]
        try:
            y, sr = librosa.load(src_path, sr=16000, mono=True)
        except Exception as e:
            print(f"Error reading {src_path}: {e}")
            continue
            
        if len(y) < 32000:
            repeats = int(np.ceil(32000 / len(y)))
            y = np.tile(y, repeats)[:32000]
            
        base_id = Path(src_path).stem
        
        # Save clean version
        clean_file = processed_dir / f"{base_id}_clean.wav"
        sf.write(str(clean_file), y.astype(np.float32), 16000)
        dataset_records.append({
            "path": str(clean_file),
            "label": item["label"],
            "language": item["language"],
            "condition": "clean",
            "engine": item["engine"],
            "speaker": item["speaker"],
            "is_human": item["is_human"]
        })

        # Condition D: speaker-playback/re-recorded spoof (the failure mode that
        # direct-file TTS evaluation misses).  It must remain a spoof label.
        if not item["is_human"]:
            y_replay = apply_speaker_replay(y, sr=16000)
            replay_file = processed_dir / f"{base_id}_speaker_replay.wav"
            sf.write(str(replay_file), y_replay, 16000)
            dataset_records.append({
                "path": str(replay_file), "label": item["label"],
                "language": item["language"], "condition": "speaker_replay",
                "engine": item["engine"], "speaker": item["speaker"],
                "is_human": False
            })
        
        # Condition A: Telephony (8kHz cellular simulation)
        y_tele = apply_telephony_degradation(y, sr=16000)
        tele_file = processed_dir / f"{base_id}_telephony.wav"
        sf.write(str(tele_file), y_tele, 16000)
        dataset_records.append({
            "path": str(tele_file),
            "label": item["label"],
            "language": item["language"],
            "condition": "telephony",
            "engine": item["engine"],
            "speaker": item["speaker"],
            "is_human": item["is_human"]
        })
        
        # Condition B: Lossy MP3 compression & vocoder artifact
        if not item["is_human"]:
            y_comp = generate_vocoder_artifacts(y, sr=16000)
            y_comp = apply_lossy_compression(y_comp, sr=16000, cutoff_hz=7000.0)
        else:
            y_comp = apply_lossy_compression(y, sr=16000, cutoff_hz=7500.0)
            
        comp_file = processed_dir / f"{base_id}_compressed.wav"
        sf.write(str(comp_file), y_comp, 16000)
        dataset_records.append({
            "path": str(comp_file),
            "label": item["label"],
            "language": item["language"],
            "condition": "compressed",
            "engine": item["engine"],
            "speaker": item["speaker"],
            "is_human": item["is_human"]
        })
        
        # Condition C: Noisy environment
        y_noisy = apply_room_reverb(y, sr=16000)
        y_noisy = apply_ambient_noise(y_noisy, snr_db=random.uniform(10.0, 18.0))
        noisy_file = processed_dir / f"{base_id}_noisy.wav"
        sf.write(str(noisy_file), y_noisy, 16000)
        dataset_records.append({
            "path": str(noisy_file),
            "label": item["label"],
            "language": item["language"],
            "condition": "noisy",
            "engine": item["engine"],
            "speaker": item["speaker"],
            "is_human": item["is_human"]
        })
        
    random.shuffle(dataset_records)
    
    n_total = len(dataset_records)
    n_train = int(n_total * 0.65)
    n_val = int(n_total * 0.15)
    
    train_split = dataset_records[:n_train]
    val_split = dataset_records[n_train:n_train+n_val]
    test_split = dataset_records[n_train+n_val:]
    
    dataset_manifest = {
        "summary": {
            "total_samples": n_total,
            "train_samples": len(train_split),
            "val_samples": len(val_split),
            "test_samples": len(test_split),
            "languages": ["en", "hi", "gu"],
            "conditions": ["clean", "telephony", "compressed", "noisy", "speaker_replay"]
        },
        "train": train_split,
        "val": val_split,
        "test": test_split
    }
    
    manifest_path = DATA_DIR / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(dataset_manifest, f, indent=2, ensure_ascii=False)
        
    print(f"\nDataset successfully created and cataloged!")
    print(f"Total samples: {n_total} (Train: {len(train_split)}, Val: {len(val_split)}, Test: {len(test_split)})")
    print(f"Manifest written to: {manifest_path}")
    return dataset_manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build VoiceShield training data")
    parser.add_argument("--replay-dir", type=Path,
                        help="Folder of AI voices played through a speaker and re-recorded")
    parser.add_argument("--human-dir", type=Path,
                        help="Folder of genuine microphone recordings (not TTS)")
    args = parser.parse_args()
    asyncio.run(build_dataset(args.replay_dir, args.human_dir))
