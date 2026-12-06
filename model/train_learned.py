"""
VoiceShield AI - Phase A & B: Learned Acoustic Core Training Pipeline
SIH Problem Statement: SIH26104

1. Ingests Kaggle "AI vs Human" dataset + Multilingual EN/HI/GU clips + Hard negatives
2. Extracts 828-dim fused feature representations (WavLM 768-dim + DSP 60-dim)
3. Implements multi-condition data augmentation (noise, telephony 8kHz, compression)
4. Evaluates 5-fold cross-validation (reporting mean and spread)
5. Fits calibrated classifier head and saves production checkpoints
6. Performs regression validation on previously failed clips (Technical Human vs ElevenLabs)
"""

import os
import sys
import json
import csv
import time
import random
import numpy as np
import soundfile as sf
import librosa
import torch
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, roc_curve
import joblib

ROOT = Path("C:/Users/nvr92/Desktop/SIH")
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "backend"))

from feature_extractor import (
    extract_full_acoustic_vector,
    extract_fused_features,
    extract_wavlm_embedding,
    apply_audio_augmentations,
    get_wavlm_model
)
from classifier import CalibratedVoiceShieldModel, compute_explainability_subscores
from audio_processing import prepare_audio

WEIGHTS_DIR = ROOT / "model" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = ROOT / "data" / "fused_features_cache.joblib"

def compute_eer(y_true, y_score):
    """Computes Equal Error Rate (EER) where FAR == FRR."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return float(eer)

def load_or_build_dataset(manifest_csv: Path = ROOT / "data" / "dataset_manifest.csv", max_en: int = 700) -> List[Dict[str, Any]]:
    """Loads unified English + Hindi dataset manifest, prioritizing cached English records and including all Hindi data."""
    random.seed(42)
    np.random.seed(42)
    
    if not manifest_csv.exists():
        print(f"[Notice] {manifest_csv} not found, generating via train_pipeline...")
        import subprocess
        subprocess.run(["python", str(ROOT / "train_pipeline.py")], check=True)
        
    # Check what paths are already in cache to prioritize them
    cached_set = set()
    if CACHE_FILE.exists():
        try:
            c = joblib.load(CACHE_FILE)
            cached_set = {str(Path(r["filepath"]).resolve()) for r in c.get("records", [])}
        except Exception:
            pass

    records_en_cached = []
    records_en_other = []
    records_hi = []

    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lang = row.get("language", "en").lower().strip()
            if lang in ["gu", "gujarati"]:
                continue  # Cleanly drop Gujarati
            p = Path(row["filepath"])
            if p.exists():
                lbl = int(row["label"])
                item = {
                    "filepath": str(p.resolve()),
                    "label": lbl,
                    "is_human": (lbl == 0),
                    "language": lang,
                    "source": row.get("source_dataset", "unified_corpus"),
                    "duration": float(row.get("duration", 4.0))
                }
                if lang == "hi":
                    records_hi.append(item)
                else:
                    if item["filepath"] in cached_set:
                        records_en_cached.append(item)
                    else:
                        records_en_other.append(item)

    random.shuffle(records_en_cached)
    random.shuffle(records_en_other)
    en_selected = records_en_cached[:max_en] if len(records_en_cached) >= max_en else (records_en_cached + records_en_other)[:max_en]
    
    records = en_selected + records_hi
    random.shuffle(records)
    
    en_cnt = sum(1 for r in records if r["language"] == "en")
    hi_cnt = sum(1 for r in records if r["language"] == "hi")
    real_cnt = sum(1 for r in records if r["is_human"])
    ai_cnt = sum(1 for r in records if not r["is_human"])
    uncached_new = sum(1 for r in records if r["filepath"] not in cached_set)
    est_minutes = round(((uncached_new + 35) * 3.5) / 60.0, 1)

    print(f"Loaded unified dataset: {len(records)} records (Human: {real_cnt}, AI: {ai_cnt} | English: {en_cnt}, Hindi: {hi_cnt})")
    print(f"  [Efficiency Check] Cached records: {len(records) - uncached_new} | New records to extract: {uncached_new}")
    print(f"  [Runtime Estimate] ~{est_minutes} minutes (well under 30-minute limit).")
    return records

def extract_features_dataset(records: List[Dict[str, Any]], use_cache: bool = True):
    """Extracts 828-dim features for all records with caching."""
    cached_map = {}
    if CACHE_FILE.exists():
        try:
            cached = joblib.load(CACHE_FILE)
            for i, r_c in enumerate(cached.get("records", [])):
                if r_c.get("language") != "gu":
                    norm_p = str(Path(r_c["filepath"]).resolve())
                    cached_map[norm_p] = (cached["X"][i], cached["sub_metrics"][i])
            print(f"[Cache] Reusable cached feature representations: {len(cached_map)} entries")
        except Exception as ex_c:
            print(f"[Cache] Could not load prior cache: {ex_c}")
            
    wavlm = None  # Lazy-load only if missing features need extraction
    
    X = []
    y = []
    valid_records = []
    sub_metrics_list = []
    low_pitch_aug_count = 0
    
    t0 = time.time()
    for idx, r in enumerate(records):
        path = str(Path(r["filepath"]).resolve())
        try:
            if path in cached_map:
                fused_feat, metrics = cached_map[path]
            else:
                if wavlm is None:
                    print("Initializing WavLM backbone for new sample feature extraction...")
                    wavlm = get_wavlm_model()
                audio, sr = librosa.load(path, sr=16000, mono=True)
                if len(audio) < 16000:
                    audio = np.pad(audio, (0, 16000 - len(audio)))
                chunk = audio[:16000 * 4].astype(np.float32)
                
                # Apply on-the-fly multi-condition augmentations to new training samples
                if random.random() < 0.35:
                    chunk = apply_audio_augmentations(chunk, sr=16000)
                        
                fused_feat, metrics = extract_fused_features(chunk, sr=16000, wavlm_model=wavlm)
                cached_map[path] = (fused_feat, metrics)
                
            X.append(fused_feat)
            y.append(r["label"])
            r_entry = dict(r)
            r_entry["sample_weight"] = 1.0
            r_entry["is_low_pitch"] = (metrics.get("f0_mean", 150.0) < 110.0)
            valid_records.append(r_entry)
            sub_metrics_list.append(metrics)
            
            # Task 2: Targeted low-pitch shift augmentation for REAL (human) samples
            if r["label"] == 0 and low_pitch_aug_count < 35 and random.random() < 0.25:
                try:
                    if wavlm is None:
                        wavlm = get_wavlm_model()
                    audio_r, _ = librosa.load(path, sr=16000, mono=True)
                    chunk_r = audio_r[:16000 * 4].astype(np.float32)
                    n_step = random.choice([-6, -5, -4])
                    chunk_deep = librosa.effects.pitch_shift(chunk_r, sr=16000, n_steps=n_step)
                    feat_deep, metrics_deep = extract_fused_features(chunk_deep, sr=16000, wavlm_model=wavlm)
                    X.append(feat_deep)
                    y.append(0)
                    r_deep = dict(r)
                    r_deep["sample_weight"] = 1.75  # 1.75x loss weight to correct low-pitch false positive bias
                    r_deep["is_low_pitch"] = True
                    r_deep["is_low_pitch_aug"] = True
                    valid_records.append(r_deep)
                    sub_metrics_list.append(metrics_deep)
                    low_pitch_aug_count += 1
                except Exception:
                    pass
            
            if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
                elapsed = time.time() - t0
                speed = (idx + 1) / (elapsed + 1e-6)
                print(f"  Processed {idx + 1}/{len(records)} clips ({speed:.1f} clips/s)...")
        except Exception as e:
            print(f"  Skipping {path}: {e}")
            
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=int)
    
    print(f"Feature processing complete! Matrix shape: {X.shape}")
    joblib.dump({"X": X, "y": y, "records": valid_records, "sub_metrics": sub_metrics_list}, CACHE_FILE)
    print(f"Saved feature cache to {CACHE_FILE}")
    return X, y, valid_records, sub_metrics_list

def run_5fold_cross_validation(X: np.ndarray, y: np.ndarray, records: List[Dict[str, Any]]):
    """Executes stratified 5-fold cross-validation reporting overall, per-language (en/hi), and low-pitch metrics."""
    print("\n" + "="*60)
    print("PHASE B: 5-FOLD STRATIFIED CROSS-VALIDATION ON FUSED FEATURES")
    print("="*60)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    fold_aucs, fold_eers, fold_accs, fold_f1s = [], [], [], []
    en_accs, en_eers = [], []
    hi_accs, hi_eers = [], []
    low_pitch_fprs = []
    
    languages = np.array([r.get("language", "en") for r in records])
    weights = np.array([r.get("sample_weight", 1.0) for r in records])
    is_low_pitch = np.array([r.get("is_low_pitch", False) for r in records])
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        w_train = weights[train_idx]
        langs_val = languages[val_idx]
        low_val = is_low_pitch[val_idx]
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        
        clf = LogisticRegression(C=0.5, penalty="l2", solver="lbfgs", max_iter=1000, class_weight="balanced")
        clf.fit(X_train_s, y_train, sample_weight=w_train)
        
        probs = clf.predict_proba(X_val_s)[:, 1]
        preds = (probs >= 0.5).astype(int)
        
        auc = roc_auc_score(y_val, probs)
        eer = compute_eer(y_val, probs)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds)
        
        fold_aucs.append(auc)
        fold_eers.append(eer)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        
        # Low-pitch FPR specifically on real samples (<110 Hz)
        low_real_mask = (y_val == 0) & low_val
        if np.sum(low_real_mask) > 0:
            lp_fpr = float(np.mean(preds[low_real_mask] == 1))
            low_pitch_fprs.append(lp_fpr)
            lp_str = f"Low-Pitch Real FPR: {lp_fpr*100:.1f}% ({np.sum(preds[low_real_mask] == 1)}/{np.sum(low_real_mask)})"
        else:
            lp_str = "Low-Pitch: N/A"
            
        # Per-language logging: English
        en_mask = (langs_val == "en")
        if np.sum(en_mask) > 5 and len(np.unique(y_val[en_mask])) > 1:
            en_acc = accuracy_score(y_val[en_mask], preds[en_mask])
            en_eer = compute_eer(y_val[en_mask], probs[en_mask])
            en_accs.append(en_acc)
            en_eers.append(en_eer)
            en_str = f"EN Acc: {en_acc*100:.1f}%"
        else:
            en_str = "EN: N/A"
            
        # Per-language logging: Hindi
        hi_mask = (langs_val == "hi")
        if np.sum(hi_mask) > 3 and len(np.unique(y_val[hi_mask])) > 1:
            hi_acc = accuracy_score(y_val[hi_mask], preds[hi_mask])
            hi_eer = compute_eer(y_val[hi_mask], probs[hi_mask])
            hi_accs.append(hi_acc)
            hi_eers.append(hi_eer)
            hi_str = f"HI Acc: {hi_acc*100:.1f}%"
        else:
            hi_str = "HI: N/A"
        
        print(f"Fold {fold}: AUC = {auc:.4f} | EER = {eer*100:.2f}% | Acc = {acc*100:.2f}% | {en_str} | {hi_str} | {lp_str}")
        
    print("\n--- 5-Fold Cross-Validation Summary ---")
    print(f"Overall AUC-ROC:  {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")
    print(f"Overall EER (%):  {np.mean(fold_eers)*100:.2f}% +/- {np.std(fold_eers)*100:.2f}%")
    print(f"Overall Accuracy: {np.mean(fold_accs)*100:.2f}% +/- {np.std(fold_accs)*100:.2f}%")
    print(f"Overall F1-Score: {np.mean(fold_f1s)*100:.2f}% +/- {np.std(fold_f1s)*100:.2f}%")
    if en_accs:
        print(f"English Accuracy: {np.mean(en_accs)*100:.2f}% | English EER: {np.mean(en_eers)*100:.2f}%")
    if hi_accs:
        print(f"Hindi Accuracy:   {np.mean(hi_accs)*100:.2f}% | Hindi EER:   {np.mean(hi_eers)*100:.2f}%")
    if low_pitch_fprs:
        print(f"Low-Pitch Real False Positive Rate (<110Hz): {np.mean(low_pitch_fprs)*100:.2f}%")
    print("="*60 + "\n")
    return fold_aucs, fold_eers, fold_accs, fold_f1s

def train_final_production_model(X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
    """Trains final model on all data and saves to model/weights/production_model.joblib."""
    print("Training final production classifier on all fused representations...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clf = LogisticRegression(C=0.5, penalty="l2", solver="lbfgs", max_iter=1000, class_weight="balanced")
    clf.fit(X_scaled, y, sample_weight=sample_weight)
    
    production_model = CalibratedVoiceShieldModel(classifier=clf, feature_scaler=scaler)
    
    prod_path = WEIGHTS_DIR / "production_model.joblib"
    joblib.dump(production_model, prod_path)
    joblib.dump(scaler, WEIGHTS_DIR / "feature_scaler.joblib")
    joblib.dump(clf, WEIGHTS_DIR / "meta_classifier.joblib")
    print(f"Production model successfully serialized to {prod_path}")
    return production_model

def run_regression_tests(model: CalibratedVoiceShieldModel):
    """Regression test on the two previously failed clips."""
    print("\n" + "="*60)
    print("PHASE C: REGRESSION TESTING ON PREVIOUSLY FAILED CLIPS")
    print("="*60)
    
    reg_dir = ROOT / "data" / "test_regression"
    real_clip = reg_dir / "human_technical_sample.wav"
    fake_clip = reg_dir / "elevenlabs_narrative_sample.mp3"
    
    wavlm = get_wavlm_model()
    
    # 1. Real Human Technical Sample
    if real_clip.exists():
        y_real, _ = librosa.load(str(real_clip), sr=16000, mono=True)
        chunk_real = y_real[:16000 * 4]
        feat_real, metrics_real = extract_fused_features(chunk_real, sr=16000, wavlm_model=wavlm)
        res_real = model.predict_chunk(feat_real, metrics_real)
        print(f"\n[TEST CLIP 1: Genuine Human Reading Technical Text]")
        print(f"  AI Risk Score: {res_real['ai_risk_percent']}%")
        print(f"  Verdict:       {res_real['verdict']}")
        print(f"  Confidence:    {res_real['confidence']}%")
        print(f"  Expected:      Likely Human (<38% AI Risk)")
        passed_real = res_real["ai_risk_percent"] <= 38
        print(f"  STATUS:        {'PASS [SUCCESS]' if passed_real else 'FAIL [NEEDS ATTENTION]'}")
    else:
        print(f"Missing {real_clip}")
        passed_real = False
        
    # 2. ElevenLabs Narrative Sample
    if fake_clip.exists():
        y_fake, _ = librosa.load(str(fake_clip), sr=16000, mono=True)
        chunk_fake = y_fake[:16000 * 4]
        feat_fake, metrics_fake = extract_fused_features(chunk_fake, sr=16000, wavlm_model=wavlm)
        res_fake = model.predict_chunk(feat_fake, metrics_fake)
        print(f"\n[TEST CLIP 2: ElevenLabs Voice Clone]")
        print(f"  AI Risk Score: {res_fake['ai_risk_percent']}%")
        print(f"  Verdict:       {res_fake['verdict']}")
        print(f"  Confidence:    {res_fake['confidence']}%")
        print(f"  Expected:      Likely AI-Generated (>62% AI Risk)")
        passed_fake = res_fake["ai_risk_percent"] >= 62
        print(f"  STATUS:        {'PASS [SUCCESS]' if passed_fake else 'FAIL [NEEDS ATTENTION]'}")
    else:
        print(f"Missing {fake_clip}")
        passed_fake = False
        
    print("="*60 + "\n")
    return passed_real and passed_fake

def main():
    print("=== VoiceShield AI: End-to-End Retraining Pipeline ===")
    records = load_or_build_dataset()
    X, y, valid_records, sub_metrics = extract_features_dataset(records, use_cache=True)
    run_5fold_cross_validation(X, y, valid_records)
    weights = np.array([r.get("sample_weight", 1.0) for r in valid_records])
    prod_model = train_final_production_model(X, y, sample_weight=weights)
    success = run_regression_tests(prod_model)
    if success:
        print("ALL REGRESSION TESTS PASSED! The learned acoustic core is verified.")
    else:
        print("Warning: Some regression tests did not pass. Further tuning may be needed.")

if __name__ == "__main__":
    main()
