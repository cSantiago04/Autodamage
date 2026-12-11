from unittest.mock import MagicMock, patch

import pytest

from src.shops import finder

LAT, LON = 39.75, -104.99
ELEMENTS = [
    {"type": "node", "id": 1, "lat": 39.76, "lon": -104.99,
     "tags": {"shop": "car_repair", "name": "Quick Lube & Repair", "addr:housenumber": "10", "addr:street": "Main St"}},
    {"type": "way", "id": 2, "center": {"lat": 39.80, "lon": -104.99},
     "tags": {"shop": "car_repair", "name": "Ace Collision Center", "phone": "555-0100"}},
    {"type": "node", "id": 3, "lat": 39.751, "lon": -104.99,
     "tags": {"craft": "car_painter", "name": "Pro Paint"}},
    {"type": "node", "id": 4, "lat": 39.751, "lon": -104.99, "tags": {"shop": "car_repair"}},  # no name
    {"type": "way", "id": 5, "center": {"lat": 39.80, "lon": -104.99},
     "tags": {"shop": "car_repair", "name": "Ace Collision Center"}},  # duplicate (node + building)
]


def test_parse_orders_body_shops_first_then_distance():
    shops = finder.parse_shops(ELEMENTS, LAT, LON)
    assert [s["name"] for s in shops] == ["Pro Paint", "Ace Collision Center", "Quick Lube & Repair"]
    assert shops[0]["body_shop"] and not shops[2]["body_shop"]
    assert shops[2]["address"] == "10 Main St"
    assert shops[1]["osm_url"].endswith("/way/2")


def test_distance_is_reasonable():
    assert 0.65 < finder._distance_miles(LAT, LON, 39.76, -104.99) < 0.75  # ~0.01 deg latitude = ~0.69 mi


def test_find_shops_unknown_place_raises():
    with patch.object(finder, "geocode", return_value=None):
        with pytest.raises(ValueError):
            finder.find_shops("Nowhereville")


def test_find_shops_end_to_end_mocked():
    resp = MagicMock()
    resp.json.return_value = {"elements": ELEMENTS}
    with patch.object(finder, "geocode", return_value=(LAT, LON, "Denver, CO")), \
         patch.object(finder.requests, "post", return_value=resp):
        result = finder.find_shops("Denver, CO")
    assert result["place"] == "Denver, CO" and len(result["shops"]) == 3
    md = finder.shops_markdown(result)
    assert "Ace Collision Center" in md and "(body / collision)" in md


def test_empty_result_message():
    assert "No repair shops" in finder.shops_markdown({"place": "X", "shops": []})
