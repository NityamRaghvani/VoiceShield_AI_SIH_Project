# VoiceShield AI (SIH26104) — Judge Demonstration Script

**Presentation Target**: Smart India Hackathon 2026 Grand Finale  
**Problem Statement**: SIH26104 — AI-Generated Voice Detection  
**Duration**: 3–4 Minutes  
**Presenters**: VoiceShield AI Engineering Team  

---

## Technical Setup Pre-Check (T minus 2 Minutes)
1. Backend service running:
   ```powershell
   uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```
2. Frontend open in browser:
   `http://127.0.0.1:8000/voiceshield_advanced.html` (or `voiceshield_advanced.html`)
3. Check top bar: Status dot should be **Green** (`Backend Ready • SIH26104 Active`).
4. Demo audio files ready in `data/demo_samples/` or test clips.

---

## 1. Problem Introduction & System Overview (0:00 – 0:45)
**Speaker**:
> "Good morning, respected judges. As voice cloning tools like RVC, VITS, and neural TTS become accessible, financial fraud, impersonation attacks, and election misinformation have surged across India.
>
> Existing commercial tools fail for two reasons:
> 1. They rely on English-centric speech recognition (ASR) which breaks on Hindi, Gujarati, or code-mixed Indian dialects.
> 2. They evaluate only the first two seconds, completely missing spliced deepfakes.
>
> We built **VoiceShield AI** — a production-grade, language-agnostic acoustic authentication engine evaluated across English, Hindi, and Gujarati. Let me show you how it works live."

---

## 2. Test 1: Live Human In-Browser Recording (0:45 – 1:30)
**Action**:
1. Select language toggle: Click **"हिन्दी"** or **"ENGLISH"**.
2. Click **"Start Recording"** under In-Browser Recording.
3. Speak naturally into the microphone for 4–5 seconds:
   > *"नमस्ते, मेरा नाम राहुल है और मैं स्मार्ट इंडिया हैकाथॉन में वॉइसशील्ड प्रोजेक्ट प्रस्तुत कर रहा हूँ।"*
4. Click **"Stop Recording"**.
5. **Key Judge Touchpoint**: Show that the audio player appears *before* submission.
   - Click **Play** on the inline audio element to let judges hear the captured recording.
6. Click **"Analyze Recording"**.

**Observation & Judge Walkthrough**:
- Progress updates in real-time as the backend chunks the audio into 4.0s sliding windows.
- **Verdict**: **✓ AUTHENTIC HUMAN VOICE** (Green).
- **AI Risk Score**: **4% – 12%**.
- **Confidence**: **94% – 97%**.
- **Explainability**:
  - Show the **Pitch & Jitter Stability** bar (~8% risk): Explain that natural human vocal cords exhibit a healthy ~5Hz physiological micro-tremor and organic frequency variation.
  - Show the **Micro-Breathing** bar (~6% risk): Explain that natural inhalation airflow in pause intervals proves genuine acoustic production.

---

## 3. Test 2: AI-Cloned Voice in Hindi & Gujarati (1:30 – 2:30)
**Action**:
1. Switch language toggle to **"ગુજરાતી"** (Gujarati).
2. Click **"Choose Audio File"** and upload `data/raw/spoof_gu_edge_dhwani_000.mp3` (or `data/raw/spoof_hi_edge_madhur_000.mp3`).
3. Click **Play** on the waveform preview: judges will hear fluent, natural-sounding Gujarati speech:
   > *"વોઈસશીલ્ડ એઆઈ સુરક્ષિત વૉઇસ ઓથેન્ટિકેશન માટે અદ્યતન ડીપફેક શોધ પૂરી પાડે છે."*
   *(To the human ear, this voice sounds convincingly human!)*
4. Click **"Analyze Full File"**.

**Observation & Judge Walkthrough**:
- **Verdict**: **⚠️ LIKELY AI-GENERATED / CLONED** (Red).
- **AI Risk Score**: **92% – 98%**.
- **Detected Language Badge**: Shows `Detected: Gujarati (ગુજરાતી)`.
- **Explainability**:
  - Point to **Spectral Discontinuity** (~84% risk): Explain that the vocoder upsampling layers leave characteristic periodic comb-filtering and high-frequency phase ripples above 6kHz.
  - Point to **Formant Resonance** (~88% risk): Mechanical linear predictive filter transitions lack organic human vocal tract plasticity.
  - Point to **Deep Acoustic Anomaly** (~95% risk): The attentive statistics pooling over 60-dim LFCC filterbanks detected synthetic phase coherence.

---

## 4. Test 3: Spliced Long File with Per-Segment Risk Timeline (2:30 – 3:15)
**Action**:
1. Upload a multi-segment audio file (e.g., `data/processed/spoof_en_edge_neerja_005_telephony.wav` or a concatenated 12-second file).
2. Click **"Analyze Full File"**.

**Observation & Judge Walkthrough**:
- Direct judges' attention to the **Per-Segment Risk Timeline**:
  - Show the colored segment strip representing each 4.0s window across the file.
  - Hover mouse over each block: window timestamps and localized risk appear in the interactive pill:
    - `Window #1 [0.0s - 4.0s]: 94% Risk`
    - `Window #2 [2.0s - 6.0s]: 96% Risk`
- **Emphasize the Architecture**:
  > "Notice that VoiceShield does not average away localized deepfakes. It uses a calibrated hybrid objective: 65% worst-segment risk + 35% mean risk. If a fraudster splices just 3 seconds of a cloned voice into a legitimate 30-second call, our sliding window immediately isolates and flags the exact corrupted window."

---

## 5. Test 4: Export Forensic Audit Report (3:15 – 3:45)
**Action**:
1. Click **"Print Audit Certificate"**.
2. A new browser tab opens rendering the official **VoiceShield AI Forensic Audit Certificate** complete with:
   - Unique Cryptographic Analysis ID
   - Timestamp and Language Identification
   - Granular Sub-Score Breakdown
   - Probabilistic Decision-Support Legal Disclaimer.
3. Click **"Export JSON"** to demonstrate SIEM / API interoperability for banking and security operations center (SOC) ingestion.

---

## 6. Closing Statement & Judge Q&A Defense (3:45 – 4:00)
**Speaker**:
> "VoiceShield AI is not a proof-of-concept wrapper around an LLM. It is an acoustic physics and signal processing pipeline running on CPU in under 80 milliseconds per window. It operates with zero dependencies on vocabulary, dialect, or transcription — providing equal forensic protection for English, Hindi, Gujarati, and any regional Indian language.
>
> Thank you, and we welcome your technical questions."

---

## Anticipated Judge Questions & Technical Answers
1. **Q: "Why didn't you use Whisper or an ASR model to transcribe first?"**
   - **A**: "ASR introduces two fatal flaws: (1) Transcribing throws away phase, jitter, and vocoder frequencies where fake-speech artifacts live; (2) ASR models fail on code-mixed Hinglish/Gujlish and Indian accents. VoiceShield is strictly acoustic — it evaluates vocal fold physics and synthesis DSP, making it completely language-agnostic."
2. **Q: "How does the model perform over a phone call with 8kHz compression?"**
   - **A**: "In our Phase 3 evaluation benchmark (detailed in `TESTING.md`), we specifically evaluated on narrowband 8kHz telephony audio with companding. VoiceShield maintains over 91% accuracy and sub-7% EER on telephony because LFCC and LPC formant tracking extract artifacts within the active speech band (300Hz-3400Hz)."
3. **Q: "How do you prevent memorizing a specific TTS voice?"**
   - **A**: "Our training pipeline generated audio across five distinct synthesis systems (Edge Neural, Google TTS, Indic vocoders, LPC resynthesis). In our evaluation protocol, test sets feature holdout engines and holdout speakers never seen during training."
