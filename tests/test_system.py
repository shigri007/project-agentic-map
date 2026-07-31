import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from geotwin_agent.agent import GeoTwinAgent, IntentParser, validate_args
from geotwin_agent.data import LAYER_QUERIES, normalise, synthesise_layer
from geotwin_agent.foundation import Config, estimate_building_height, haversine_m
from geotwin_agent.spatial import EntityStore


class SystemTests(unittest.TestCase):
    def test_haversine_identity_and_symmetry(self):
        self.assertEqual(haversine_m(33.71, 73.05, 33.71, 73.05), 0)
        forward = haversine_m(33.71, 73.05, 33.72, 73.06)
        reverse = haversine_m(33.72, 73.06, 33.71, 73.05)
        self.assertTrue(math.isclose(forward, reverse))

    def test_height_provenance_precedence(self):
        cfg = Config()
        height, source, confidence, levels = estimate_building_height(
            {"height": "24 m", "building:levels": "3"}, cfg
        )
        self.assertEqual(height, 24)
        self.assertEqual(source, "observed_osm")
        self.assertEqual(confidence, 0.95)
        self.assertEqual(levels, 3)

    def test_intent_parser_extracts_place_and_radius(self):
        intent = IntentParser(Config()).parse("Find hospitals within 2 km of F-8 Markaz.")
        self.assertEqual(intent.name, "find_near_place")
        self.assertEqual(intent.slots["feature_types"], ["hospital"])
        self.assertEqual(intent.slots["place"], "f-8 markaz")
        self.assertEqual(intent.slots["radius_m"], 2000)

    def test_tool_schema_rejects_invalid_radius(self):
        error = validate_args(
            "find_within_radius",
            {"feature_type": "hospital", "lat": 33.71, "lon": 73.05, "radius_m": -1},
        )
        self.assertIsNotNone(error)

    def test_synthetic_answers_are_not_attributed_to_osm(self):
        cfg = Config()
        raw = {layer: synthesise_layer(layer, cfg) for layer in LAYER_QUERIES}
        store = normalise(raw, cfg)
        with TemporaryDirectory() as directory:
            agent = GeoTwinAgent(EntityStore(store, cfg), cfg, root=Path(directory))
            answer = agent.ask("Find hospitals within 2 km of F-8 Markaz.")
        self.assertEqual(answer.sources, ["synthetic_demo"])


if __name__ == "__main__":
    unittest.main()
