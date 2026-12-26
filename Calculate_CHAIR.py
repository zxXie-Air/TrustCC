import argparse
import json
from pathlib import Path


SYNONYMS = {
    "airport": [
        "airport", "airports", "airfield", "airfields", "airstrip", "airstrips",
    ],
    "bare land": [
        "bare land",
        "bare lands",
        "bare ground",
        "bare soil",
        "dirt",
        "wasteland",
        "vacant lot",
    ],
    "baseball field": [
        "baseball field",
        "baseball fields",
        "baseball diamond",
        "baseball court",
        "baseball courts",
    ],
    "beach": [
        "beach", "beaches", "coast", "coastline", "shore", "sand",
    ],
    "bridge": [
        "bridge", "bridges", "overpass", "overpasses",
    ],
    "building": [
        "building",
        "buildings",
        "house",
        "houses",
        "villa",
        "villas",
        "residence",
        "residences",
        "apartment",
        "apartments",
        "structure",
        "structures",
        "roof",
        "roofs",
        "factory",
        "factories",
        "cabin",
        "cabins",
    ],
    "cars": [
        "car",
        "cars",
        "vehicle",
        "vehicles",
        "truck",
        "trucks",
        "automobile",
        "automobiles",
        "bus",
        "buses",
        "van",
        "vans",
    ],
    "center": [
        "center", "centers", "facility", "facilities",
    ],
    "church": [
        "church", "churches", "chapel", "chapels",
    ],
    "commercial area": [
        "commercial area",
        "commercial areas",
        "commercial zone",
        "commercial building",
        "shopping mall",
        "retail area",
    ],
    "construction site": [
        "construction site",
        "construction sites",
        "building site",
        "building sites",
        "under construction",
    ],
    "dense residential": [
        "dense residential",
        "dense residential area",
        "dense residential areas",
        "dense residential neighborhood",
    ],
    "desert": [
        "desert", "deserts", "arid land",
    ],
    "farmland": [
        "farmland",
        "farmlands",
        "farm",
        "farms",
        "field",
        "fields",
        "crop",
        "crops",
        "cropland",
        "agriculture",
        "agricultural land",
        "arable land",
    ],
    "forest": [
        "forest", "forests", "wood", "woods", "woodland", "woodlands",
    ],
    "industrial area": [
        "industrial area",
        "industrial areas",
        "industrial zone",
        "industrial park",
        "factory area",
    ],
    "impermeable surface": [
        "impermeable surface",
        "impermeable surfaces",
        "impervious surface",
        "impervious surfaces",
    ],
    "lake": [
        "lake", "lakes", "reservoir", "reservoirs",
    ],
    "meadow": [
        "meadow", "meadows", "grassland", "grasslands", "lawn", "lawns", "turf",
    ],
    "medium residential": [
        "medium residential",
        "medium residential area",
        "medium residential areas",
        "medium residential neighborhood",
    ],
    "mountain": [
        "mountain", "mountains", "hill", "hills", "peak", "peaks",
    ],
    "park": [
        "park", "parks", "public park",
    ],
    "parking lot": [
        "parking lot", "parking lots", "parking area", "parking space", "car park",
    ],
    "pavement": [
        "pavement",
        "pavements",
        "paved area",
        "paved areas",
        "paved surface",
        "asphalt",
        "concrete",
    ],
    "playground": [
        "playground", "playgrounds", "play area",
    ],
    "pond": [
        "pond", "ponds", "pool", "pools",
    ],
    "port": [
        "port", "ports", "harbor", "harbors", "dock", "docks", "pier", "piers",
    ],
    "railway station": [
        "railway station", "railway stations", "train station", "train stations",
    ],
    "resort": [
        "resort", "resorts", "holiday resort",
    ],
    "river": [
        "river", "rivers", "stream", "streams", "canal", "canals",
    ],
    "road": [
        "road",
        "roads",
        "street",
        "streets",
        "highway",
        "highways",
        "path",
        "paths",
        "track",
        "tracks",
        "lane",
        "lanes",
        "avenue",
        "avenues",
    ],
    "school": [
        "school",
        "schools",
        "college",
        "colleges",
        "campus",
        "university",
        "universities",
    ],
    "sparse residential": [
        "sparse residential",
        "sparse residential area",
        "sparse residential areas",
        "sparse residential neighborhood",
    ],
    "square": [
        "square", "squares", "plaza", "plazas",
    ],
    "stadium": [
        "stadium", "stadiums", "arena", "arenas",
    ],
    "storage tanks": [
        "storage tank", "storage tanks", "tank", "tanks", "oil tank", "water tank",
    ],
    "tree": [
        "tree", "trees",
    ],
    "vegetation": [
        "vegetation",
        "plant",
        "plants",
        "greenery",
        "shrub",
        "shrubs",
        "bush",
        "bushes",
        "grass",
        "grasses",
    ],
    "viaduct": [
        "viaduct", "viaducts",
    ],
    "warehouse": [
        "warehouse", "warehouses", "storehouse", "storehouses",
    ],
}

_LOOKUP = {
    term: category
    for category, terms in SYNONYMS.items()
    for term in terms
}


def extract_categories(sentence):
    words = sentence.lower().replace(".", "").replace(",", "").split()
    found = set()
    used = set()
    for n in (3, 2, 1):
        for start in range(len(words) - n + 1):
            span = range(start, start + n)
            if not used.isdisjoint(span):
                continue
            category = _LOOKUP.get(" ".join(words[start:start + n]))
            if category is not None:
                found.add(category)
                used.update(span)
    return found


def compute_chair(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty JSON list of image-pair records.")
    flagged_sentences = flagged_categories = total_categories = 0
    for i, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("prediction"), str):
            raise ValueError(f"Record {i} requires a prediction string.")
        references = record.get("ground_truth")
        if not (isinstance(references, list) and references
                and all(isinstance(ref, str) for ref in references)):
            raise ValueError(f"Record {i} requires a non-empty ground_truth list of strings.")
        supported = set()
        for ref in references:
            supported.update(extract_categories(ref))
        predicted = extract_categories(record["prediction"])
        unsupported = predicted - supported
        total_categories += len(predicted)
        flagged_categories += len(unsupported)
        flagged_sentences += int(bool(unsupported))

    chair_s = flagged_sentences / len(records) * 100
    chair_i = flagged_categories / total_categories * 100 if total_categories else 0.0
    return chair_s, chair_i


def main():
    parser = argparse.ArgumentParser(description="Evaluate reference-based TrustCC CHAIR.")
    parser.add_argument("predictions", type=Path, help="UTF-8 JSON file of image-pair records")
    args = parser.parse_args()
    try:
        records = json.loads(args.predictions.read_text(encoding="utf-8"))
        chair_s, chair_i = compute_chair(records)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Samples: {len(records)}")
    print(f"CHAIRs: {chair_s:.4f}%")
    print(f"CHAIRi: {chair_i:.4f}%")


if __name__ == "__main__":
    main()
