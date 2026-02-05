"""
Audio generation engine for MusicGen Dashboard
Handles model loading, generation, and GPU management

IMPORTANT: torch must be imported before scipy to avoid DLL conflicts on Windows
"""
import gc
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Generator, Optional, Tuple, Union

# CRITICAL: Import torch FIRST before scipy to avoid Windows DLL conflicts
import torch
import numpy as np
import scipy.io.wavfile as wavfile

from .config import (
    AUDIOGEN_MODELS,
    CACHE_DIR,
    DEFAULT_PARAMS,
    MUSICGEN_MODELS,
    SAMPLE_RATE,
    TOKENS_PER_SECOND,
    ModelConfig,
)

# Set environment variable for OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class GPUMonitor:
    """Monitor GPU memory usage"""

    @staticmethod
    def get_gpu_info() -> dict:
        """Get current GPU information"""
        if not torch.cuda.is_available():
            return {
                "available": False,
                "name": "No GPU",
                "total_gb": 0,
                "used_gb": 0,
                "free_gb": 0,
                "utilization": 0
            }

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        total = props.total_memory / (1024 ** 3)
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        free = total - reserved

        return {
            "available": True,
            "name": props.name,
            "total_gb": round(total, 1),
            "used_gb": round(allocated, 1),
            "reserved_gb": round(reserved, 1),
            "free_gb": round(free, 1),
            "utilization": round((reserved / total) * 100, 1)
        }

    @staticmethod
    def clear_cache():
        """Clear GPU cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()


class AudioGenerator:
    """
    Main audio generation class
    Handles MusicGen and AudioGen models with lazy loading
    """

    def __init__(self):
        self.current_model_key: Optional[str] = None
        self.current_model_type: Optional[str] = None  # "music" or "sound"
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _get_model_config(self, model_key: str, model_type: str) -> ModelConfig:
        """Get model configuration"""
        models = MUSICGEN_MODELS if model_type == "music" else AUDIOGEN_MODELS
        if model_key not in models:
            raise ValueError(f"Invalid model key: {model_key}. Available: {list(models.keys())}")
        return models[model_key]

    def load_model(
        self,
        model_key: str,
        model_type: str = "music",
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> bool:
        """
        Load a model (lazy loading with caching)

        Args:
            model_key: Key from MUSICGEN_MODELS or AUDIOGEN_MODELS
            model_type: "music" or "sound"
            progress_callback: Optional callback for progress updates

        Returns:
            True if model loaded successfully
        """
        # Check if already loaded
        if (self.current_model_key == model_key and
            self.current_model_type == model_type and
            self.model is not None):
            return True

        # Clear existing model
        if self.model is not None:
            if progress_callback:
                progress_callback(0.1, "Unloading previous model...")
            self.unload_model()

        try:
            config = self._get_model_config(model_key, model_type)

            if progress_callback:
                progress_callback(0.2, f"Loading {config.name}...")

            # Import here to avoid slow startup
            from transformers import AutoProcessor, MusicgenForConditionalGeneration

            if progress_callback:
                progress_callback(0.4, "Loading processor...")

            self.processor = AutoProcessor.from_pretrained(config.hf_id)

            if progress_callback:
                progress_callback(0.6, "Loading model weights...")

            self.model = MusicgenForConditionalGeneration.from_pretrained(config.hf_id)

            if progress_callback:
                progress_callback(0.8, f"Moving to {self.device}...")

            self.model = self.model.to(self.device)

            self.current_model_key = model_key
            self.current_model_type = model_type

            if progress_callback:
                progress_callback(1.0, "Model loaded!")

            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.processor = None
            return False

    def unload_model(self):
        """Unload the current model to free memory"""
        if self.model is not None:
            del self.model
            self.model = None

        if self.processor is not None:
            del self.processor
            self.processor = None

        self.current_model_key = None
        self.current_model_type = None

        GPUMonitor.clear_cache()

    def generate(
        self,
        prompt: str,
        duration: float = 10.0,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        top_k: int = 250,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Generate audio from a text prompt

        Args:
            prompt: Text description of the audio to generate
            duration: Duration in seconds
            guidance_scale: Classifier-free guidance scale (higher = more adherence to prompt)
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            progress_callback: Optional callback for progress updates (progress, message)

        Returns:
            Tuple of (file_path, error_message)
        """
        if self.model is None or self.processor is None:
            return None, "No model loaded. Please load a model first."

        try:
            if progress_callback:
                progress_callback(0.1, "Processing prompt...")

            # Prepare inputs
            inputs = self.processor(
                text=[prompt],
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # Calculate tokens needed
            max_new_tokens = int(duration * TOKENS_PER_SECOND)

            if progress_callback:
                progress_callback(0.2, f"Generating {duration}s of audio ({max_new_tokens} tokens)...")

            # Generate
            start_time = time.time()

            with torch.no_grad():
                audio_values = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    guidance_scale=guidance_scale,
                    temperature=temperature,
                    top_k=top_k,
                )

            generation_time = time.time() - start_time

            if progress_callback:
                progress_callback(0.8, "Processing audio...")

            # Get audio data
            audio_data = audio_values[0, 0].cpu().numpy()
            sample_rate = self.model.config.audio_encoder.sampling_rate

            # Save to temp file
            temp_path = CACHE_DIR / f"generated_{int(time.time())}.wav"
            wavfile.write(str(temp_path), rate=sample_rate, data=audio_data)

            actual_duration = len(audio_data) / sample_rate

            if progress_callback:
                progress_callback(
                    1.0,
                    f"Done! Generated {actual_duration:.1f}s in {generation_time:.1f}s"
                )

            return str(temp_path), None

        except Exception as e:
            error_msg = f"Generation error: {str(e)}"
            print(error_msg)
            return None, error_msg

    def generate_continuation(
        self,
        audio_path: str,
        prompt: str,
        continuation_duration: float = 10.0,
        guidance_scale: float = 3.0,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Generate a continuation of existing audio

        Args:
            audio_path: Path to the source audio file
            prompt: Text description for the continuation style
            continuation_duration: Duration to add in seconds
            guidance_scale: Classifier-free guidance scale
            progress_callback: Optional callback for progress updates

        Returns:
            Tuple of (file_path, error_message)
        """
        if self.model is None or self.processor is None:
            return None, "No model loaded. Please load a model first."

        try:
            if progress_callback:
                progress_callback(0.1, "Loading source audio...")

            # Load source audio with error handling
            try:
                import librosa
                source_audio, source_sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
            except Exception as e:
                error_msg = f"Failed to load audio file: {str(e)}"
                print(error_msg)
                return None, error_msg

            if progress_callback:
                progress_callback(0.2, "Preparing continuation...")

            # Prepare inputs with audio prompt
            inputs = self.processor(
                text=[prompt],
                audio=source_audio,
                sampling_rate=source_sr,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # Calculate tokens for continuation
            max_new_tokens = int(continuation_duration * TOKENS_PER_SECOND)

            if progress_callback:
                progress_callback(0.3, f"Generating {continuation_duration}s continuation...")

            start_time = time.time()

            with torch.no_grad():
                audio_values = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    guidance_scale=guidance_scale,
                )

            generation_time = time.time() - start_time

            if progress_callback:
                progress_callback(0.8, "Processing audio...")

            # Get audio data
            audio_data = audio_values[0, 0].cpu().numpy()
            sample_rate = self.model.config.audio_encoder.sampling_rate

            # Save to temp file
            temp_path = CACHE_DIR / f"continuation_{int(time.time())}.wav"
            wavfile.write(str(temp_path), rate=sample_rate, data=audio_data)

            actual_duration = len(audio_data) / sample_rate

            if progress_callback:
                progress_callback(
                    1.0,
                    f"Done! Generated {actual_duration:.1f}s continuation in {generation_time:.1f}s"
                )

            return str(temp_path), None

        except Exception as e:
            error_msg = f"Continuation error: {str(e)}"
            print(error_msg)
            return None, error_msg

    def get_model_info(self) -> dict:
        """Get information about the currently loaded model"""
        if self.current_model_key is None:
            return {"loaded": False, "name": "No model loaded"}

        config = self._get_model_config(self.current_model_key, self.current_model_type)
        return {
            "loaded": True,
            "key": self.current_model_key,
            "type": self.current_model_type,
            "name": config.name,
            "params": config.params,
            "max_duration": config.max_duration,
            "vram_gb": config.vram_gb,
        }


# Global generator instance
generator = AudioGenerator()
