"""
Configuration for MusicGen Dashboard
Model settings, paths, and constants
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Base paths
BASE_DIR = Path(__file__).parent.parent
ARCHIVE_DIR = BASE_DIR / "archive"
CACHE_DIR = BASE_DIR / "cache"
METADATA_FILE = ARCHIVE_DIR / "metadata.json"

# Ensure directories exist
ARCHIVE_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)


@dataclass
class ModelConfig:
    """Configuration for a MusicGen model variant"""
    name: str
    hf_id: str
    params: str
    max_duration: int  # seconds
    vram_gb: float
    description: str


# Model configurations with quality/duration tradeoffs
MUSICGEN_MODELS: Dict[str, ModelConfig] = {
    "large": ModelConfig(
        name="Large (Best Quality)",
        hf_id="facebook/musicgen-large",
        params="3.3B",
        max_duration=60,
        vram_gb=13.0,
        description="Highest quality, best for final productions"
    ),
    "medium": ModelConfig(
        name="Medium (Balanced)",
        hf_id="facebook/musicgen-medium",
        params="1.5B",
        max_duration=60,  # Reduced from 180 - generation spikes VRAM heavily
        vram_gb=6.0,
        description="Good quality, moderate duration"
    ),
    "small": ModelConfig(
        name="Small (Fast)",
        hf_id="facebook/musicgen-small",
        params="300M",
        max_duration=300,
        vram_gb=2.0,
        description="Quick drafts and experiments, longest duration"
    ),
}

# AudioGen for sound effects (uses same architecture)
AUDIOGEN_MODELS: Dict[str, ModelConfig] = {
    "medium": ModelConfig(
        name="AudioGen Medium",
        hf_id="facebook/audiogen-medium",
        params="1.5B",
        max_duration=30,
        vram_gb=6.0,
        description="Sound effects and ambient audio generation"
    ),
}

# Genre/style presets for quick prompting
MUSIC_PRESETS: Dict[str, str] = {
    "Electronic/EDM": "upbeat electronic dance music with synthesizers, driving beat, and energetic drops",
    "Lo-Fi Hip Hop": "lo-fi hip hop beats with vinyl crackle, mellow piano chords, and relaxed drums",
    "Orchestral/Cinematic": "epic orchestral music with strings, brass, and timpani, cinematic and dramatic",
    "Acoustic/Folk": "acoustic folk music with fingerpicked guitar, warm and intimate feeling",
    "Jazz": "smooth jazz with piano, upright bass, and brushed drums, sophisticated and relaxed",
    "Ambient/Chill": "ambient atmospheric music with soft pads, gentle textures, and ethereal sounds",
    "Rock": "energetic rock music with electric guitars, powerful drums, and driving bass",
    "Classical Piano": "classical piano piece, expressive and dynamic, with rich harmonies",
    "Synthwave/Retro": "synthwave music with retro synthesizers, arpeggios, and 80s electronic vibes",
    "World/Ethnic": "world music with traditional instruments, rhythmic percussion, and cultural influences",
}

# Sound effect presets for AudioGen
SOUND_PRESETS: Dict[str, str] = {
    "Nature/Weather": "thunderstorm with heavy rain, distant thunder, and wind",
    "Urban/City": "busy city street with traffic, car horns, and pedestrian chatter",
    "Mechanical": "industrial machinery sounds, metal clanking, and mechanical whirring",
    "Footsteps": "footsteps walking on wooden floor, creaking boards",
    "Water": "gentle stream flowing over rocks, peaceful water sounds",
    "Fire": "crackling campfire with popping embers and gentle flames",
    "Animals": "forest ambience with birds chirping and leaves rustling",
    "Sci-Fi": "futuristic spaceship engine hum with electronic beeps",
    "Horror": "creepy ambient sounds, distant whispers, and eerie atmosphere",
    "Office": "office background noise with keyboard typing and quiet murmurs",
}

# Default generation parameters
DEFAULT_PARAMS = {
    "duration": 10,
    "guidance_scale": 3.0,
    "temperature": 1.0,
    "top_k": 250,
    "top_p": 0.0,
}

# Token to seconds conversion (approximately 50 tokens per second at 32kHz)
TOKENS_PER_SECOND = 50

# Sample rate for output audio
SAMPLE_RATE = 32000

# Dashboard theme colors
THEME_COLORS = {
    "primary": "#7c3aed",      # Purple
    "secondary": "#3b82f6",    # Blue
    "background": "#1a1a2e",   # Dark blue-gray
    "surface": "#16213e",      # Slightly lighter
    "text": "#e4e4e7",         # Light gray
    "accent": "#22d3ee",       # Cyan accent
}
