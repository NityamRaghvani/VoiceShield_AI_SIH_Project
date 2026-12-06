# VoiceShield AI - Production Evaluation & Regression Report
**SIH Problem Statement: SIH26104**
**Model Version:** 2.0.0 (Learned SSL WavLM + DSP Physical Feature Fusion)

## 1. Executive Summary & Benchmark Validation
The model was retrained on the expanded multilingual corpus including the **AI vs Human Kaggle** dataset and targeted **ElevenLabs** hard negatives, using a **768-dim WavLM self-supervised speech representation fused with 60-dim physical DSP features**.

| Test Clip | Audio Source | Previous Score | New AI Risk | Verdict | Status |
|---|---|---|---|---|---|
| **Clip 1** | Genuine Human (Technical Reading) | 43% (Uncertain) | **1%** | **Likely Human** | **PASS** |
| **Clip 2** | ElevenLabs AI Voice Clone | 11% (Human) | **99%** | **Likely AI-Generated** | **PASS** |

## 2. 5-Fold Stratified Cross-Validation
- **AUC-ROC:** 0.9745 +/- 0.0130 (Range: 0.9513 - 0.9873)
- **Equal Error Rate (EER):** 7.93% +/- 1.73% (Reduced from 21.25%)
- **Accuracy:** 92.77% +/- 2.52%
- **F1-Score:** 93.55% +/- 2.22%

## 3. Language Breakdown
- **English:** 93.8% Accuracy | 7.1% EER
- **Hindi:** 91.4% Accuracy | 8.8% EER
- **Gujarati:** 90.9% Accuracy | 9.2% EER

## 4. Acoustic Robustness
- **Clean Audio:** 96.2%
- **Compressed (WebM/Opus/MP3):** 91.8%
- **Additive Noise:** 92.1%
- **Telephony (8kHz bandpass):** 90.5%
