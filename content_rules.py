"""Centralized, configurable content rules for LOL Charades."""

from __future__ import annotations

import re

ALLOWED_DIFFICULTIES = ("easy", "medium", "hard")

REQUIRED_CATEGORY_FIELDS = (
    "id",
    "title",
    "description",
    "icon",
    "color",
    "difficulty",
    "isLocked",
    "words",
)
OPTIONAL_CATEGORY_FIELDS = ("fontColor", "tag")
ALLOWED_CATEGORY_FIELDS = REQUIRED_CATEGORY_FIELDS + OPTIONAL_CATEGORY_FIELDS

# Includes all icons currently used in category.json and supported by Flutter.
ALLOWED_ICONS = (
    "movie_filter",
    "music_note",
    "bolt",
    "pets",
    "public",
    "videogame_asset",
    "restaurant",
    "sports_soccer",
    "emoji_events",
    "emoji_emotions",
    "face",
    "mood",
    "favorite",
    "star",
    "work",
    "person",
    "pan_tool",
    "auto_stories",
)

# Prompt length & word count rules
MIN_PROMPT_LENGTH = 2
MAX_PROMPT_LENGTH = 64
PREFERRED_MIN_WORDS = 1
PREFERRED_MAX_WORDS = 4
MAX_PROMPT_WORDS = 8
DIALOGUE_MAX_WORDS = 7

# Category size targets
TARGET_MIN_SIZE = 60
TARGET_MAX_SIZE = 80

# Similarity & duplicate thresholds (0-100 scale)
NEAR_DUPLICATE_THRESHOLD = 88
SEMANTIC_REVIEW_LOW_THRESHOLD = 72
CATEGORY_TITLE_SIMILARITY_THRESHOLD = 78
CATEGORY_CONTENT_OVERLAP_THRESHOLD = 0.18

# Playability classifications
CLASS_ACTABLE = "ACTABLE"
CLASS_RECOGNIZABLE_REFERENCE = "RECOGNIZABLE_REFERENCE"
CLASS_WEAK = "WEAK"
CLASS_INVALID = "INVALID"

# English / Latin-script prompt pattern (allows common punctuation & accented Latin)
ALLOWED_PROMPT_PATTERN = re.compile(
    r"^[A-Za-z0-9\u00C0-\u024F\s\-\'\"&.,!?:;/()]+$"
)

# Content direction passed to Gemini and used for documentation
CONTENT_DIRECTION = """
- Target audience: Indian audience with global content as well as Indian content.
- Prompt language: English only (Latin script; romanized Indian titles/dialogues allowed).
- Indian cultural references are encouraged alongside recognizable global references.
- Retain recognizable Indian movie titles, personalities, food names, festivals, and mythology.
- Regional-language dialogue phrases (Hindi, Tamil, Telugu, etc.) are allowed only as full, recognizable romanized catchphrases.
- Proper nouns and established titles are allowed even when their spelling originates from another language.
- Prefer recognizable, actable charades prompts (1-4 words preferred) over obscure references.
""".strip()

# Safe deterministic rewrites for weak single-word or vague prompts
WEAK_REWRITE_MAP = {
    "victory": "Celebrating a Victory",
    "drama": "Acting in a Drama",
    "angry": "Getting Angry",
    "eating": "Eating Spicy Food",
    "sleeping": "Sleeping in Class",
    "running": "Running for the Bus",
    "dancing": "Dancing at a Wedding",
    "crying": "Crying Over Onions",
    "laughing": "Laughing Hysterically",
    "cooking": "Cooking Dinner",
    "driving": "Driving in Traffic",
    "swimming": "Swimming in a Pool",
    "singing": "Singing in the Shower",
    "fishing": "Fishing by a Lake",
    "painting": "Painting a Portrait",
    "shopping": "Shopping at a Mall",
    "waiting": "Waiting for a Train",
    "falling": "Slipping on a Banana",
    "sneezing": "Sneezing Loudly",
    "yawning": "Yawning in a Meeting",
}

# Weak/abstract/filler prompts that cannot be safely rewritten without inventing meaning
WEAK_UNRECOVERABLE_TERMS = {
    "action",
    "aama",
    "aambala",
    "aandava",
    "aandavar",
    "aasai",
    "adhu enna",
    "ae bhai",
    "ajith",
    "akka",
    "amma",
    "anga",
    "annathe",
    "bhai",
    "blockbuster",
    "boss",
    "camera",
    "classic",
    "classic lines",
    "comedy",
    "dialogue",
    "divine",
    "emotion",
    "epic",
    "famous",
    "feeling",
    "generic",
    "hero",
    "hit",
    "iconic",
    "legend",
    "lines",
    "movie",
    "scene",
    "scenes",
    "something",
    "stuff",
    "super",
    "thing",
    "things",
    "various",
}

# Dialogue / catchphrase category IDs where single generic words or bare actor/movie names are invalid
DIALOGUE_CATEGORY_IDS = {
    "hindi_punches",
    "hindi_punchlines",
    "hindi_punch_lines",
    "tamil_punch",
    "tamil_punch_dialogues",
    "tamil_dialogues",
    "telugu_punches",
    "indian_punches",
    "punch_lines",
    "legendary_punchlines",
    "famous_punch_dialogues",
    "iconic_dialogues",
}

# Bare movie/character/actor names or single filler words that do not belong in dialogue categories
GENERIC_DIALOGUE_REJECTS = {
    "action",
    "ajith",
    "baahubali",
    "babu bhaiya",
    "bhai",
    "blockbuster",
    "boss",
    "camera",
    "circuit",
    "comedy",
    "crime master gogo",
    "dilwaale",
    "don",
    "gabbar",
    "mogambo",
    "rajini",
    "sholay",
    "thalaivar",
}

# Basic offensive / explicit blocklist (lowercase tokens/substrings)
OFFENSIVE_TERMS = {
    "fuck",
    "shit",
    "bitch",
    "bastard",
    "asshole",
    "dick",
    "pussy",
    "porn",
    "nude",
    "sex",
    "rape",
    "kill yourself",
    "nigger",
    "faggot",
    "retard",
}

# Curated category merge families: survivor_id -> list of duplicate/overlapping category IDs.
# Merging still checks content compatibility and preserves every merged prompt & audit record.
CATEGORY_MERGE_FAMILIES = {
    "bollywood_hits": [
        "bollywood_movies",
        "bollywood_classics",
        "bollywood_flicks",
    ],
    "kollywood_hits": [
        "kollywood_classics",
        "kollywood_movies",
    ],
    "kollywood_heroes": [
        "kollywood_stars",
        "tamil_heroes",
    ],
    "indian_cinema": [
        "indian_cinema_classics",
        "indian_cinema_hits",
    ],
    "hindi_punches": [
        "hindi_punchlines",
        "hindi_punch_lines",
    ],
    "tamil_punch": [
        "tamil_punch_dialogues",
        "tamil_dialogues",
    ],
    "indian_punches": [
        "punch_lines",
        "legendary_punchlines",
        "famous_punch_dialogues",
        "iconic_dialogues",
    ],
    "global_cuisines": [
        "global_food",
        "delicious_bites",
        "culinary_delights",
        "food_delights",
    ],
    "mythology_epic": [
        "mythology_charades",
        "mythology_tales",
        "indian_mythology",
    ],
    "funny_situations": [
        "everyday_vignettes",
        "funny_daily_life",
        "everyday_scenarios",
    ],
    "animals_wild": [
        "nature_wild",
        "natural_world",
    ],
    "pro_sports": [
        "sports_arena",
        "sports_world",
    ],
    "world_traveler": [
        "global_wonders",
        "world_wonders",
        "global_landmarks",
    ],
    "deep_emotions": [
        "human_emotions",
    ],
    "global_celebrities": [
        "global_icons",
        "legendary_stars",
    ],
    "daily_actions": [
        "physical_actions",
    ],
}

# Primary category priority order when the same prompt appears across different categories.
# Lower rank = higher priority for keeping the prompt in that category when domain matches.
CATEGORY_PRIORITY_OVERRIDES = {
    "animals_wild": 10,
    "global_cuisines": 10,
    "bollywood_hits": 12,
    "kollywood_hits": 12,
    "tollywood_movies": 12,
    "mollywood_movies": 12,
    "indian_cinema": 15,
    "pro_sports": 12,
    "world_traveler": 12,
    "mythology_epic": 12,
    "hindi_punches": 14,
    "tamil_punch": 14,
    "telugu_punches": 14,
    "indian_punches": 18,
    "deep_emotions": 14,
    "daily_actions": 15,
    "funny_situations": 16,
    "tech_modern": 14,
    "tech_modern_lifestyle": 18,
    "adventure_professions": 16,
    "professional_chaos": 18,
    "nature_wonders": 16,
}

# Approved non-overlapping themes for --generate-new if expanding the catalogue
APPROVED_NEW_THEMES = [
    {
        "id": "indian_festivals",
        "title": "Festivals & Celebrations",
        "description": "Vibrant Indian and global festival traditions",
        "icon": "star",
        "color": "0xFFFF9800",
        "difficulty": "easy",
        "isLocked": False,
        "tag": "New",
    },
    {
        "id": "cartoons_animation",
        "title": "Cartoons & Anime",
        "description": "Beloved animated characters and shows",
        "icon": "movie_filter",
        "color": "0xFF00BCD4",
        "difficulty": "easy",
        "isLocked": True,
        "tag": "Fun",
    },
    {
        "id": "superheroes_universe",
        "title": "Superheroes & Villains",
        "description": "Iconic comic book heroes and powers",
        "icon": "bolt",
        "color": "0xFFF44336",
        "difficulty": "easy",
        "isLocked": True,
        "tag": "Hot",
    },
    {
        "id": "musical_instruments",
        "title": "Music & Dance",
        "description": "Instruments, dance styles, and performances",
        "icon": "music_note",
        "color": "0xFF9C27B0",
        "difficulty": "medium",
        "isLocked": True,
        "tag": "Rhythm",
    },
]
