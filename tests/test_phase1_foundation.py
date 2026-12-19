from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
MODEL_DIR = ROOT / "model"
for path in (str(ROOT), str(BACKEND_DIR), str(MODEL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


class SettingsTests(unittest.TestCase):
    def tearDown(self) -> None:
        from core.config import get_settings

        get_settings.cache_clear()
        for key in ("VOICESHIELD_CLASSIFIER_PATH", "VOICESHIELD_WAVLM_MODEL_PATH"):
            os.environ.pop(key, None)

    def test_classifier_path_can_be_overridden(self) -> None:
        from core.config import get_settings

        configured_path = ROOT / "fixtures" / "classifier.joblib"
        os.environ["VOICESHIELD_CLASSIFIER_PATH"] = str(configured_path)
        get_settings.cache_clear()
        self.assertEqual(get_settings().classifier_path, configured_path.resolve())


class ModelLoadingTests(unittest.TestCase):
    def test_classifier_artifact_loads_with_expected_feature_dimension(self) -> None:
        import joblib

        artifact = MODEL_DIR / "weights" / "production_model.joblib"
        model = joblib.load(artifact)
        self.assertEqual(model.feature_scaler.n_features_in_, 828)

    def test_missing_classifier_is_not_ready(self) -> None:
        from inference import VoiceShieldInferenceEngine

        engine = VoiceShieldInferenceEngine(ROOT / "missing" / "production_model.joblib")
        self.assertFalse(engine.is_ready)
        self.assertIn("Classifier artifact is missing", engine.initialization_error)

    def test_wavlm_loader_is_local_only(self) -> None:
        import feature_extractor

        fake_model = Mock()
        loader = Mock(return_value=fake_model)
        fake_transformers = types.SimpleNamespace(
            WavLMModel=types.SimpleNamespace(from_pretrained=loader)
        )
        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            feature_extractor._WAVLM_MODEL = None
            with patch("feature_extractor.Path.is_dir", return_value=True):
                feature_extractor.get_wavlm_model(Path("/provisioned/wavlm"))
        loader.assert_called_once_with(str(Path("/provisioned/wavlm")), local_files_only=True)
        fake_model.eval.assert_called_once()
        feature_extractor._WAVLM_MODEL = None


class HealthEndpointTests(unittest.TestCase):
    def test_liveness_does_not_require_readiness(self) -> None:
        import app

        with patch.object(app, "engine_is_ready", return_value=False), patch.object(app, "get_engine") as loader:
            response = app.health_check()
        self.assertEqual(response["status"], "healthy")
        self.assertFalse(response["model_loaded"])
        loader.assert_not_called()

    def test_readiness_returns_503_when_models_are_missing(self) -> None:
        import app

        not_ready_engine = unittest.mock.Mock(is_ready=False)
        with patch.object(app, "get_engine", return_value=not_ready_engine):
            response = app.readiness_check()
        self.assertEqual(response.status_code, 503)

    def test_readiness_returns_ready_when_models_are_loaded(self) -> None:
        import app

        ready_engine = unittest.mock.Mock(is_ready=True)
        with patch.object(app, "get_engine", return_value=ready_engine):
            response = app.readiness_check()
        self.assertEqual(response["status"], "ready")


if __name__ == "__main__":
    unittest.main()
