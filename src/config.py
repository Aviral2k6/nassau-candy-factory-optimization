"""Domain constants, factory coordinates, product mappings, and destination centroids."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Nassau Candy Distributor.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

FACTORIES = {
    "Lot's O' Nuts": {"lat": 32.881893, "lon": -111.768036, "state": "Arizona", "region": "Pacific"},
    "Wicked Choccy's": {"lat": 32.076176, "lon": -81.088371, "state": "Georgia", "region": "Gulf"},
    "Sugar Shack": {"lat": 48.119140, "lon": -96.181150, "state": "Minnesota", "region": "Interior"},
    "Secret Factory": {"lat": 41.446333, "lon": -90.565487, "state": "Illinois", "region": "Interior"},
    "The Other Factory": {"lat": 35.117500, "lon": -89.971107, "state": "Tennessee", "region": "Gulf"},
}

PRODUCT_FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory",
}

PRODUCT_DIVISION_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Chocolate",
    "Wonka Bar - Fudge Mallows": "Chocolate",
    "Wonka Bar -Scrumdiddlyumptious": "Chocolate",
    "Wonka Bar - Milk Chocolate": "Chocolate",
    "Wonka Bar - Triple Dazzle Caramel": "Chocolate",
    "Laffy Taffy": "Sugar",
    "SweeTARTS": "Sugar",
    "Nerds": "Sugar",
    "Fun Dip": "Sugar",
    "Fizzy Lifting Drinks": "Other",
    "Everlasting Gobstopper": "Sugar",
    "Hair Toffee": "Sugar",
    "Lickable Wallpaper": "Other",
    "Wonka Gum": "Other",
    "Kazookles": "Other",
}

# Geographic centroids (lat, lon) for all 59 US states/DC and Canadian provinces in the dataset
STATE_COORDS = {
    # Canada
    "Alberta": (53.9333, -116.5765),
    "British Columbia": (53.7267, -127.6476),
    "Manitoba": (53.7609, -98.8139),
    "New Brunswick": (46.5653, -66.4619),
    "Newfoundland and Labrador": (53.1355, -57.6604),
    "Nova Scotia": (44.6820, -63.7443),
    "Ontario": (51.2538, -85.3232),
    "Prince Edward Island": (46.5107, -63.4168),
    "Quebec": (52.9399, -73.5491),
    "Saskatchewan": (52.9399, -106.4509),
    # US Atlantic
    "Connecticut": (41.6032, -73.0877),
    "Delaware": (38.9108, -75.5277),
    "District of Columbia": (38.9072, -77.0369),
    "Maine": (45.2538, -69.4455),
    "Maryland": (39.0458, -76.6413),
    "Massachusetts": (42.4072, -71.3824),
    "New Hampshire": (43.1939, -71.5724),
    "New Jersey": (40.0583, -74.4057),
    "New York": (42.1657, -74.9481),
    "Ohio": (40.4173, -82.9071),
    "Pennsylvania": (41.2033, -77.1945),
    "Rhode Island": (41.5801, -71.4774),
    "Vermont": (44.5588, -72.5778),
    "West Virginia": (38.5976, -80.4549),
    # US Gulf
    "Alabama": (32.3182, -86.9023),
    "Arkansas": (35.2010, -91.8318),
    "Florida": (27.6648, -81.5158),
    "Georgia": (32.1656, -82.9001),
    "Kentucky": (37.8393, -84.2700),
    "Louisiana": (30.9843, -91.9623),
    "Mississippi": (32.3547, -89.3985),
    "North Carolina": (35.7596, -79.0193),
    "South Carolina": (33.8361, -81.1637),
    "Tennessee": (35.5175, -86.5804),
    "Virginia": (37.4316, -78.6569),
    # US Interior
    "Illinois": (40.6331, -89.3985),
    "Indiana": (40.2672, -86.1349),
    "Iowa": (41.8780, -93.0977),
    "Kansas": (39.0119, -98.4842),
    "Michigan": (44.3148, -85.6024),
    "Minnesota": (46.7296, -94.6859),
    "Missouri": (37.9643, -91.8318),
    "Nebraska": (41.4925, -99.9018),
    "North Dakota": (47.5515, -101.0020),
    "Oklahoma": (35.0078, -97.0929),
    "South Dakota": (43.9695, -99.9018),
    "Texas": (31.9686, -99.9018),
    "Wisconsin": (43.7844, -88.7879),
    # US Pacific
    "Arizona": (34.0489, -111.0937),
    "California": (36.7783, -119.4179),
    "Colorado": (39.5501, -105.7821),
    "Idaho": (44.0682, -114.7420),
    "Montana": (46.8797, -110.3626),
    "Nevada": (38.8026, -116.4194),
    "New Mexico": (34.5199, -105.8701),
    "Oregon": (43.8041, -120.5542),
    "Utah": (39.3210, -111.0937),
    "Washington": (47.7511, -120.7401),
    "Wyoming": (43.0760, -107.2903),
}
