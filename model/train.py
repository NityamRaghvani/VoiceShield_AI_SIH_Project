"""
VoiceShield AI - Phase 2: Model Training & Probability Calibration Pipeline
SIH Problem Statement: SIH26104

Trains:
1. Deep Acoustic Neural Backbone (Attentive Statistics Pooling + Residual Dense Blocks)
2. Calibrated Meta-Classifier (Logistic Regression with Platt / Temperature Scaling)
Saves production checkpoints to model/weights/
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from pathlib import Path
import soundfile as sf
import librosa
import joblib

# Import local modules
from feature_extractor import extract_full_acoustic_vector
from classifier import DeepAcousticBackbone, compute_explainability_subscores, CalibratedVoiceShieldModel

WEIGHTS_DIR = Path("C:/Users/nvr92/Desktop/SIH/model/weights")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_MANIFEST = Path("C:/Users/nvr92/Desktop/SIH/data/dataset_manifest.json")

class AudioAcousticDataset(Dataset):
    def __init__(self, records, feature_cache=None):
        self.records = records
        self.features = []
        self.labels = []
        self.sub_metrics = []
        
        print(f"Extracting acoustic features for {len(records)} audio samples...")
        for i, r in enumerate(records):
            audio_path = r["path"]
            label_val = 0.0 if r["is_human"] else 1.0 # 0 = bonafide/human, 1 = spoof/AI
            try:
                y, sr = sf.read(audio_path)
                if len(y.shape) > 1:
                    y = y[:, 0]
                feat, metrics = extract_full_acoustic_vector(y.astype(np.float32), sr=sr)
                self.features.append(feat)
                self.labels.append(label_val)
                self.sub_metrics.append(metrics)
            except Exception as e:
                print(f"Error extracting features from {audio_path}: {e}")
                
        self.features = np.array(self.features, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.float32)
        print(f"Extraction complete: {len(self.features)} valid feature vectors (dim={self.features.shape[1] if len(self.features) else 0}).")
        
    def __len__(self):
        return len(self.features)
        
    def __getitem__(self, idx):
        return torch.tensor(self.features[idx]), torch.tensor(self.labels[idx])

def train_neural_backbone(train_feats, train_labels, val_feats, val_labels, epochs=35, lr=0.001):
    """Trains the Deep Acoustic Backbone using PyTorch with early stopping."""
    in_dim = train_feats.shape[1]
    model = DeepAcousticBackbone(in_features=in_dim, hidden_dim=128)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(train_feats, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)
    )
    val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(val_feats, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.float32).unsqueeze(1)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    best_val_auc = -1.0
    best_weights = None
    
    print("\n--- Training Deep Acoustic Backbone ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            logits, _ = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x_b)
            
        train_loss /= len(train_dataset)
        scheduler.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            v_x = torch.tensor(val_feats, dtype=torch.float32)
            v_logits, _ = model(v_x)
            v_probs = torch.sigmoid(v_logits).numpy().flatten()
            val_loss = criterion(v_logits, torch.tensor(val_labels, dtype=torch.float32).unsqueeze(1)).item()
            try:
                val_auc = roc_auc_score(val_labels, v_probs)
            except Exception:
                val_auc = 0.5
                
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
            
    if best_weights is not None:
        model.load_state_dict(best_weights)
    print(f"Best Validation AUC: {best_val_auc:.4f}")
    return model

def run_training_pipeline():
    print("=== Starting VoiceShield AI Phase 2: Model Training & Calibration ===")
    
    if not DATA_MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found at {DATA_MANIFEST}. Please run data_prep.py first.")
        
    with open(DATA_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    train_recs = manifest["train"]
    val_recs = manifest["val"]
    test_recs = manifest["test"]
    
    # 1. Extract features for all splits
    train_ds = AudioAcousticDataset(train_recs)
    val_ds = AudioAcousticDataset(val_recs)
    test_ds = AudioAcousticDataset(test_recs)
    
    # 2. Fit Feature Scaler on Training data
    scaler = StandardScaler()
    train_feats_scaled = scaler.fit_transform(train_ds.features)
    val_feats_scaled = scaler.transform(val_ds.features)
    test_feats_scaled = scaler.transform(test_ds.features)
    
    # 3. Train Deep Acoustic Neural Backbone
    nn_backbone = train_neural_backbone(
        train_feats_scaled, train_ds.labels,
        val_feats_scaled, val_ds.labels,
        epochs=40, lr=0.001
    )
    
    # 4. Generate Neural Probabilities for Meta-Learner Training
    nn_backbone.eval()
    with torch.no_grad():
        train_t = torch.tensor(train_feats_scaled, dtype=torch.float32)
        train_nn_probs = torch.sigmoid(nn_backbone(train_t)[0]).numpy().flatten()
        
        val_t = torch.tensor(val_feats_scaled, dtype=torch.float32)
        val_nn_probs = torch.sigmoid(nn_backbone(val_t)[0]).numpy().flatten()
        
    # 5. Extract Forensic Subscores & Assemble Meta-Feature Matrix
    def build_meta_matrix(nn_probs, sub_metrics_list):
        rows = []
        for p, m in zip(nn_probs, sub_metrics_list):
            sc = compute_explainability_subscores(m)
            rows.append([
                p,
                sc["spectral_score"] / 100.0,
                sc["pitch_stability_score"] / 100.0,
                sc["missing_breathing_score"] / 100.0,
                sc["formant_score"] / 100.0
            ])
        return np.array(rows, dtype=np.float32)
        
    train_meta_X = build_meta_matrix(train_nn_probs, train_ds.sub_metrics)
    val_meta_X = build_meta_matrix(val_nn_probs, val_ds.sub_metrics)
    
    # 6. Train and Calibrate Meta-Classifier (Platt Scaling)
    print("\n--- Fitting Calibrated Meta-Ensemble Classifier ---")
    meta_clf = LogisticRegression(C=1.5, max_iter=500, solver='lbfgs')
    meta_clf.fit(train_meta_X, train_ds.labels)
    
    # Evaluate Meta Classifier on Validation set
    val_cal_probs = meta_clf.predict_proba(val_meta_X)[:, 1]
    val_auc = roc_auc_score(val_ds.labels, val_cal_probs)
    val_acc = accuracy_score(val_ds.labels, val_cal_probs >= 0.5)
    print(f"Meta-Model Validation AUC: {val_auc:.4f} | Validation Accuracy: {val_acc * 100:.2f}%")
    
    # 7. Create Unified Production Model Object
    production_model = CalibratedVoiceShieldModel(
        nn_model=nn_backbone,
        meta_clf=meta_clf,
        feature_scaler=scaler
    )
    
    # 8. Save Model Checkpoints & Artifacts
    print("\n--- Saving Production Artifacts ---")
    torch.save(nn_backbone.state_dict(), WEIGHTS_DIR / "backbone_state.pt")
    joblib.dump(meta_clf, WEIGHTS_DIR / "meta_classifier.joblib")
    joblib.dump(scaler, WEIGHTS_DIR / "feature_scaler.joblib")
    joblib.dump(production_model, WEIGHTS_DIR / "production_model.joblib")
    
    # Save cache of test data for Phase 3 evaluation
    test_cache = {
        "features": test_ds.features,
        "labels": test_ds.labels,
        "sub_metrics": test_ds.sub_metrics,
        "records": test_recs
    }
    joblib.dump(test_cache, WEIGHTS_DIR / "test_evaluation_cache.joblib")
    
    print(f"All model checkpoints successfully saved to: {WEIGHTS_DIR}")
    return production_model

if __name__ == "__main__":
    run_training_pipeline()
