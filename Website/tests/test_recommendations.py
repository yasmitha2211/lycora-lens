import json
import unittest
from pathlib import Path

from Recommendations.recommendation_engine import (
    DISEASE_RULES,
    LOW_CONFIDENCE_THRESHOLD,
    TRANSLATIONS,
    _get_translations,
    generate_recommendations,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RecommendationEngineTests(unittest.TestCase):
    def results(self, disease="Early_blight", severity="MEDIUM", rgb_confidence=0.91, thermal_confidence=0.82):
        return {
            "rgb": {
                "disease": disease,
                "confidence": rgb_confidence,
                "probabilities": {disease: rgb_confidence},
            },
            "thermal": {
                "severity": severity,
                "confidence": thermal_confidence,
                "probabilities": {severity: thermal_confidence},
            },
            "fusion": {
                "assessment": "The separate model predictions were returned.",
                "recommendation": "Observe both results independently.",
                "limitations": "The predictions do not establish causality.",
            },
        }

    def test_rules_cover_every_saved_rgb_class(self):
        with (PROJECT_ROOT / "RGB_Model" / "models" / "class_names.json").open(encoding="utf-8") as file:
            saved_classes = set(json.load(file))
        self.assertEqual(set(DISEASE_RULES), saved_classes)
        advice_by_class = {}
        for disease in saved_classes:
            result = generate_recommendations(self.results(disease=disease))
            self.assertEqual(result["status"], "ready", disease)
            disease_actions = [item["action"] for item in result["recommendations"]]
            self.assertTrue(disease_actions, disease)
            advice_by_class[disease] = disease_actions[1]
        self.assertGreater(len(set(advice_by_class.values())), 1)

    def test_healthy_prediction_has_careful_wording(self):
        result = generate_recommendations(self.results(disease="Healthy", severity="LOW"))
        all_text = " ".join(item["action"] + " " + item["reason"] for item in result["recommendations"])
        self.assertIn("Continue routine", all_text)
        self.assertIn("does not guarantee", all_text)
        self.assertEqual(result["disease"], "Healthy")

    def test_low_medium_and_high_severity_have_distinct_steps(self):
        outputs = {
            severity: generate_recommendations(self.results(severity=severity))["recommendations"][-1]["action"]
            for severity in ("LOW", "MEDIUM", "HIGH")
        }
        self.assertEqual(len(set(outputs.values())), 3)
        self.assertIn("monitoring", outputs["LOW"])
        self.assertIn("compare", outputs["MEDIUM"])
        self.assertIn("Promptly inspect", outputs["HIGH"])
        high_healthy = generate_recommendations(
            self.results(disease="Healthy", severity="HIGH")
        )
        self.assertIn("Because the thermal estimate is High", high_healthy["expert_help"])

    def test_low_confidence_adds_documented_review_warning(self):
        result = generate_recommendations(self.results(rgb_confidence=0.4))
        self.assertTrue(any("60%" in warning for warning in result["uncertainty_warnings"]))
        self.assertEqual(LOW_CONFIDENCE_THRESHOLD, 0.60)
        self.assertTrue(any("not a validated" in warning for warning in result["uncertainty_warnings"]))

    def test_healthy_medium_or_high_thermal_adds_noncausal_explanation(self):
        for severity in ("MEDIUM", "HIGH"):
            result = generate_recommendations(self.results(disease="Healthy", severity=severity))
            self.assertTrue(any("not direct contradictions" in warning for warning in result["uncertainty_warnings"]))
            self.assertIn(severity.title(), result["uncertainty_warnings"][-1])

    def test_unhealthy_rgb_with_low_thermal_is_not_treated_as_agreement(self):
        result = generate_recommendations(self.results(disease="Late_blight", severity="LOW"))
        self.assertTrue(any("does not rule out visible disease" in warning for warning in result["uncertainty_warnings"]))

    def test_missing_or_failed_model_outputs_withhold_guidance(self):
        for payload in (
            {},
            {"rgb": {"error": "private model failure"}, "thermal": {"severity": "HIGH"}},
            {"rgb": {"disease": "Healthy"}, "thermal": {"severity": "LOW"}},
            {"rgb": {"disease": "NotAClass"}, "thermal": {"severity": "LOW"}},
            {"rgb": {"disease": "Healthy"}, "thermal": {"severity": "EXTREME"}},
        ):
            result = generate_recommendations(payload)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["recommendations"], [])
            self.assertTrue(result["uncertainty_warnings"])
            self.assertTrue(result["expert_help"])

    def test_fusion_assessment_is_used_for_incomplete_warning(self):
        data = self.results()
        data["fusion"]["assessment"] = "Combined assessment is incomplete because thermal inference failed."
        result = generate_recommendations(data)
        self.assertEqual(result["fusion_assessment"], data["fusion"]["assessment"])
        self.assertTrue(any("reports an incomplete assessment" in warning for warning in result["uncertainty_warnings"]))

    def test_all_recommendation_strings_have_three_language_entries(self):
        self.assertEqual(set(TRANSLATIONS), {"en", "ta", "hi"})
        self.assertEqual(set(TRANSLATIONS["en"]), set(TRANSLATIONS["ta"]))
        self.assertEqual(set(TRANSLATIONS["en"]), set(TRANSLATIONS["hi"]))
        for language in TRANSLATIONS:
            result = generate_recommendations(self.results(), language)
            self.assertEqual(result["title"], TRANSLATIONS[language]["title"])
            self.assertTrue(result["recommendations"][0]["action"])
        self.assertEqual(
            generate_recommendations(self.results(), "unsupported")["title"],
            TRANSLATIONS["en"]["title"],
        )
        partial_catalog = {
            "en": {"title": "English fallback", "reason": "English reason"},
            "ta": {"title": "தமிழ் தலைப்பு"},
        }
        self.assertEqual(_get_translations("ta", partial_catalog)["reason"], "English reason")


if __name__ == "__main__":
    unittest.main()
