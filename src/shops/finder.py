"""
finder.py
Stage 5: nearby repair shops from OpenStreetMap (free, no API key).

  1. Nominatim turns a ZIP code / city / address into coordinates
  2. Overpass finds car-repair places around that point
  3. Body / collision shops are listed first, then other repair shops, by distance

OpenStreetMap coverage of shops is decent but less complete than Google's, and some
entries lack addresses or phone numbers. Both services are free community services with
usage policies (identify the app, keep request volume low), which this one-search-per-
click demo respects.

    from src.shops.finder import find_shops
    shops = find_shops("80202", radius_miles=10)
"""

import math

import requests

USER_AGENT = "autodamage-demo/0.1 (portfolio project)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
BODY_WORDS = ("collision", "body", "paint", "auto body", "dent")


def geocode(query, timeout=15):
    """Returns (lat, lon, display name) for a place, or None if not found (US only)."""
    resp = requests.get(NOMINATIM_URL, params={"q": query, "format": "json", "limit": 1, "countrycodes": "us"},
                        headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    hits = resp.json()
    if not hits:
        return None
    return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0].get("display_name", query)


def _overpass_query(lat, lon, radius_m):
    around = f"(around:{radius_m},{lat},{lon})"
    return f"""[out:json][timeout:25];
(
  nwr["shop"="car_repair"]{around};
  nwr["craft"="car_painter"]{around};
  nwr["service:vehicle:body_repair"="yes"]{around};
);
out center tags;"""


def _distance_miles(lat1, lon1, lat2, lon2):
    r = 3958.8  # Earth radius in miles
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _is_body_shop(tags):
    name = tags.get("name", "").lower()
    return (tags.get("service:vehicle:body_repair") == "yes" or tags.get("craft") == "car_painter"
            or any(w in name for w in BODY_WORDS))


def _address(tags):
    street = " ".join(x for x in (tags.get("addr:housenumber"), tags.get("addr:street")) if x)
    city = ", ".join(x for x in (tags.get("addr:city"), tags.get("addr:state")) if x)
    return ", ".join(x for x in (street, city) if x) or None


def parse_shops(elements, lat, lon, limit=10):
    """Overpass elements -> list of shop dicts, body shops first, then nearest first."""
    shops, seen = [], set()
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name")
        e_lat = el.get("lat", el.get("center", {}).get("lat"))
        e_lon = el.get("lon", el.get("center", {}).get("lon"))
        if not name or e_lat is None or e_lon is None:
            continue
        key = (name.lower(), round(e_lat, 3), round(e_lon, 3))  # same shop mapped as node + building
        if key in seen:
            continue
        seen.add(key)
        shops.append({
            "name": name,
            "body_shop": _is_body_shop(tags),
            "distance_miles": round(_distance_miles(lat, lon, e_lat, e_lon), 1),
            "address": _address(tags),
            "phone": tags.get("phone") or tags.get("contact:phone"),
            "website": tags.get("website") or tags.get("contact:website"),
            "osm_url": f"https://www.openstreetmap.org/{el.get('type', 'node')}/{el.get('id')}",
        })
    shops.sort(key=lambda s: (not s["body_shop"], s["distance_miles"]))
    return shops[:limit]


def find_shops(location, radius_miles=10, limit=10, timeout=30):
    """
    Returns {"place": display name, "shops": [...]} or raises ValueError if the location
    isn't found. Each shop: name, body_shop, distance_miles, address, phone, website, osm_url.
    """
    place = geocode(location)
    if place is None:
        raise ValueError(f"Couldn't find '{location}'. Try a ZIP code or 'City, State'.")
    lat, lon, display = place
    resp = requests.post(OVERPASS_URL, data={"data": _overpass_query(lat, lon, int(radius_miles * 1609.34))},
                         headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return {"place": display, "shops": parse_shops(resp.json().get("elements", []), lat, lon, limit)}


def shops_markdown(result, radius_miles=10):
    shops = result["shops"]
    if not shops:
        return (f"No repair shops are mapped in OpenStreetMap within {radius_miles} miles of {result['place']}. "
                "Try a larger radius or a nearby city.")
    lines = [f"**Repair shops near {result['place']}** (OpenStreetMap; body/collision shops first)", ""]
    for s in shops:
        details = " · ".join(x for x in (
            f"{s['distance_miles']} mi", s["address"], s["phone"],
            f"[website]({s['website']})" if s["website"] else None, f"[map]({s['osm_url']})") if x)
        tag = " (body / collision)" if s["body_shop"] else ""
        lines.append(f"- **{s['name']}**{tag}: {details}")
    lines += ["", "_Listings come from OpenStreetMap volunteers and may be incomplete or out of date._"]
    return "\n".join(lines)
