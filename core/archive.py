"""
Archive management for MusicGen Dashboard
Handles saving, loading, and organizing generated audio files
"""
import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import hashlib

from .config import ARCHIVE_DIR, METADATA_FILE


@dataclass
class AudioMetadata:
    """Metadata for a saved audio file"""
    id: str
    filename: str
    prompt: str
    model: str
    duration: float
    sample_rate: int
    created_at: str
    audio_type: str  # "music" or "sound"
    tags: List[str]
    favorite: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AudioMetadata":
        return cls(**data)


class ArchiveManager:
    """Manages the audio archive with JSON metadata"""

    def __init__(self, archive_dir: Path = ARCHIVE_DIR):
        self.archive_dir = archive_dir
        self.metadata_file = archive_dir / "metadata.json"
        self._ensure_dirs()
        self._load_metadata()

    def _ensure_dirs(self):
        """Create archive directories if they don't exist"""
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        (self.archive_dir / "music").mkdir(exist_ok=True)
        (self.archive_dir / "sounds").mkdir(exist_ok=True)

    def _load_metadata(self):
        """Load metadata from JSON file"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.items: Dict[str, AudioMetadata] = {
                        k: AudioMetadata.from_dict(v) for k, v in data.items()
                    }
            except (json.JSONDecodeError, KeyError):
                self.items = {}
        else:
            self.items = {}

    def _save_metadata(self):
        """Save metadata to JSON file"""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            data = {k: v.to_dict() for k, v in self.items.items()}
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _generate_id(self, prompt: str) -> str:
        """Generate a unique ID for an audio file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        hash_part = hashlib.md5(f"{prompt}{timestamp}".encode()).hexdigest()[:6]
        return f"{timestamp}_{hash_part}"

    def save(
        self,
        audio_path: str,
        prompt: str,
        model: str,
        duration: float,
        sample_rate: int,
        audio_type: str = "music",
        tags: Optional[List[str]] = None,
        custom_name: Optional[str] = None
    ) -> AudioMetadata:
        """
        Save an audio file to the archive

        Args:
            audio_path: Path to the temporary audio file
            prompt: The generation prompt
            model: Model used for generation
            duration: Duration in seconds
            sample_rate: Audio sample rate
            audio_type: "music" or "sound"
            tags: Optional list of tags
            custom_name: Optional custom filename (without extension)

        Returns:
            AudioMetadata for the saved file
        """
        # Generate unique ID and filename
        item_id = self._generate_id(prompt)

        if custom_name:
            # Sanitize custom name
            safe_name = "".join(c for c in custom_name if c.isalnum() or c in "._- ")
            filename = f"{safe_name}_{item_id[:6]}.wav"
        else:
            filename = f"{item_id}.wav"

        # Determine subdirectory
        subdir = "music" if audio_type == "music" else "sounds"
        dest_path = self.archive_dir / subdir / filename

        # Copy file to archive
        shutil.copy2(audio_path, dest_path)

        # Create metadata
        metadata = AudioMetadata(
            id=item_id,
            filename=str(dest_path.relative_to(self.archive_dir)),
            prompt=prompt,
            model=model,
            duration=duration,
            sample_rate=sample_rate,
            created_at=datetime.now().isoformat(),
            audio_type=audio_type,
            tags=tags or [],
            favorite=False,
            notes=""
        )

        # Save to index
        self.items[item_id] = metadata
        self._save_metadata()

        return metadata

    def delete(self, item_id: str) -> bool:
        """Delete an item from the archive"""
        if item_id not in self.items:
            return False

        metadata = self.items[item_id]
        file_path = self.archive_dir / metadata.filename

        # Delete file
        if file_path.exists():
            file_path.unlink()

        # Remove from index
        del self.items[item_id]
        self._save_metadata()

        return True

    def get(self, item_id: str) -> Optional[AudioMetadata]:
        """Get metadata for an item"""
        return self.items.get(item_id)

    def get_file_path(self, item_id: str) -> Optional[Path]:
        """Get the full file path for an item"""
        metadata = self.items.get(item_id)
        if metadata:
            return self.archive_dir / metadata.filename
        return None

    def list_all(
        self,
        audio_type: Optional[str] = None,
        favorites_only: bool = False,
        search_query: Optional[str] = None
    ) -> List[AudioMetadata]:
        """
        List items in the archive with optional filtering

        Args:
            audio_type: Filter by "music" or "sound"
            favorites_only: Only return favorites
            search_query: Search in prompts and tags

        Returns:
            List of AudioMetadata, sorted by creation date (newest first)
        """
        items = list(self.items.values())

        # Apply filters
        if audio_type:
            items = [i for i in items if i.audio_type == audio_type]

        if favorites_only:
            items = [i for i in items if i.favorite]

        if search_query:
            query = search_query.lower()
            items = [
                i for i in items
                if query in i.prompt.lower() or
                any(query in tag.lower() for tag in i.tags)
            ]

        # Sort by creation date (newest first)
        items.sort(key=lambda x: x.created_at, reverse=True)

        return items

    def toggle_favorite(self, item_id: str) -> bool:
        """Toggle favorite status for an item"""
        if item_id not in self.items:
            return False

        self.items[item_id].favorite = not self.items[item_id].favorite
        self._save_metadata()
        return self.items[item_id].favorite

    def update_notes(self, item_id: str, notes: str) -> bool:
        """Update notes for an item"""
        if item_id not in self.items:
            return False

        self.items[item_id].notes = notes
        self._save_metadata()
        return True

    def add_tags(self, item_id: str, tags: List[str]) -> bool:
        """Add tags to an item"""
        if item_id not in self.items:
            return False

        existing = set(self.items[item_id].tags)
        existing.update(tags)
        self.items[item_id].tags = list(existing)
        self._save_metadata()
        return True

    def get_stats(self) -> dict:
        """Get archive statistics"""
        music_items = [i for i in self.items.values() if i.audio_type == "music"]
        sound_items = [i for i in self.items.values() if i.audio_type == "sound"]

        total_duration = sum(i.duration for i in self.items.values())

        return {
            "total_items": len(self.items),
            "music_count": len(music_items),
            "sound_count": len(sound_items),
            "favorites_count": sum(1 for i in self.items.values() if i.favorite),
            "total_duration_seconds": total_duration,
            "total_duration_formatted": f"{int(total_duration // 60)}m {int(total_duration % 60)}s"
        }


# Global archive instance
archive = ArchiveManager()
