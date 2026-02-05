"""
MusicGen Dashboard Core Module
"""
# CRITICAL: Import torch FIRST to avoid Windows DLL conflicts
import torch

from .config import (
    ARCHIVE_DIR,
    AUDIOGEN_MODELS,
    CACHE_DIR,
    DEFAULT_PARAMS,
    MUSIC_PRESETS,
    MUSICGEN_MODELS,
    SAMPLE_RATE,
    SOUND_PRESETS,
    THEME_COLORS,
    TOKENS_PER_SECOND,
)
from .archive import archive, ArchiveManager, AudioMetadata
from .generator import generator, AudioGenerator, GPUMonitor

__all__ = [
    # Config
    "ARCHIVE_DIR",
    "AUDIOGEN_MODELS",
    "CACHE_DIR",
    "DEFAULT_PARAMS",
    "MUSIC_PRESETS",
    "MUSICGEN_MODELS",
    "SAMPLE_RATE",
    "SOUND_PRESETS",
    "THEME_COLORS",
    "TOKENS_PER_SECOND",
    # Archive
    "archive",
    "ArchiveManager",
    "AudioMetadata",
    # Generator
    "generator",
    "AudioGenerator",
    "GPUMonitor",
]
