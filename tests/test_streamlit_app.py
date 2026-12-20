import json
import unittest
from unittest.mock import Mock, patch

from schema import FEATURE_COLUMNS
from streamlit_app import (
    GENERIC_GROQ_MESSAGES,
    GuidanceError,
    build_feature_row,
    get_generic_groq_guidance,
    predict_with_guidance,
)


def valid_values():
    return {
        "age": 65,
        "gender": "Female",
        "total_bilirubin": 0.7,
        "direct_bilirubin": 0.1,
        "alkaline_phosphotase": 187,
        "alamine_aminotransferase": 16,
        "aspartate_aminotransferase": 18,
        "total_proteins": 6.8,
        "albumin": 3.3,
        "albumin_globulin_ratio": 0.9,
    }


class FakeModel:
    def __init__(self, predicted_class):
        self.predicted_class = predicted_class
        self.rows = None

    def predict(self, rows):
        self.rows = rows
        return [self.predicted_class]


class StreamlitScreeningTests(unittest.TestCase):
    def test_feature_row_matches_training_schema(self):
        row = build_feature_row(valid_values())

        self.assertEqual(len(row), len(FEATURE_COLUMNS))
        self.assertEqual(row[0], 65.0)
        self.assertEqual(row[1], "Female")

    def test_symptom_notes_are_not_model_features(self):
        values = valid_values()
        values["symptoms"] = "private symptom notes"

        with self.assertRaisesRegex(ValueError, "all required lab fields"):
            build_feature_row(values)

    def test_invalid_numbers_are_rejected(self):
        values = valid_values()
        values["total_bilirubin"] = float("nan")

        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            build_feature_row(values)

    def test_prediction_returns_source_class_and_local_guidance(self):
        model = FakeModel(2)

        predicted_class, guidance = predict_with_guidance(model, valid_values())

        self.assertEqual(predicted_class, 2)
        self.assertIn("does not rule out", guidance)
        self.assertEqual(len(model.rows[0]), len(FEATURE_COLUMNS))

    def test_groq_requires_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(GuidanceError, "GROQ_API_KEY"):
                get_generic_groq_guidance()

    def test_groq_receives_only_fixed_generic_prompt(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "General guidance text."}}]}
        ).encode("utf-8")

        with patch("streamlit_app.urlopen", return_value=response) as mocked_urlopen:
            guidance = get_generic_groq_guidance(
                api_key="test-key", model_name="test-model"
            )

        request = mocked_urlopen.call_args.args[0]
        self.assertEqual(guidance, "General guidance text.")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertIn(b"general educational guidance", request.data)
        self.assertNotIn(b"private symptom", request.data)
        self.assertNotIn(b"prediction", request.data)
        self.assertEqual(json.loads(request.data)["messages"], GENERIC_GROQ_MESSAGES)


if __name__ == "__main__":
    unittest.main()
