"""
Audio generation engine for MusicGen Dashboard
Handles model loading, generation, and GPU management

IMPORTANT: torch must be imported before scipy to avoid DLL conflicts on Windows
"""
import gc
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Generator, Optional, Tuple, Union

# CRITICAL: Import torch FIRST before scipy to avoid Windows DLL conflicts
import torch
import numpy as np
import scipy.io.wavfile as wavfile
from pydub import AudioSegment

# Supported output formats
SUPPORTED_FORMATS = ["wav", "mp3", "ogg"]


class FlushingStreamHandler(logging.StreamHandler):
    """Stream handler that flushes after every emit"""
    def emit(self, record):
        super().emit(record)
        self.flush()


# Set up MAXIMUM verbose logging with immediate flush
logging.basicConfig(
    level=logging.DEBUG,  # DEBUG level for max verbosity
    format='%(asctime)s.%(msecs)03d | %(levelname)-5s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        FlushingStreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("MusicGen")
logger.setLevel(logging.DEBUG)

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None


def log_cuda_detailed():
    """Log detailed CUDA information"""
    try:
        if not torch.cuda.is_available():
            logger.warning("CUDA not available!")
            return

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)

        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        max_allocated = torch.cuda.max_memory_allocated(device)

        logger.debug(f"  CUDA Device: {props.name}")
        logger.debug(f"  Total VRAM: {props.total_memory / 1024**3:.2f} GB")
        logger.debug(f"  Allocated: {allocated / 1024**3:.3f} GB")
        logger.debug(f"  Reserved: {reserved / 1024**3:.3f} GB")
        logger.debug(f"  Max Allocated: {max_allocated / 1024**3:.3f} GB")
        logger.debug(f"  Free: {(props.total_memory - reserved) / 1024**3:.2f} GB")
    except Exception as e:
        logger.error(f"Error getting CUDA info: {e}")


def log_flush(msg: str, level: str = "INFO"):
    """Log a message and immediately flush"""
    if level == "DEBUG":
        logger.debug(msg)
    elif level == "WARNING":
        logger.warning(msg)
    elif level == "ERROR":
        logger.error(msg)
    else:
        logger.info(msg)
    sys.stdout.flush()
    sys.stderr.flush()


def convert_audio_format(wav_path: str, output_format: str, bitrate: str = "192k") -> str:
    """
    Convert a WAV file to another format (mp3, ogg)

    Args:
        wav_path: Path to the source WAV file
        output_format: Target format ('wav', 'mp3', 'ogg')
        bitrate: Bitrate for compressed formats (default: 192k)

    Returns:
        Path to the converted file
    """
    output_format = output_format.lower()

    if output_format not in SUPPORTED_FORMATS:
        log_flush(f"Unsupported format '{output_format}', using WAV", "WARNING")
        return wav_path

    if output_format == "wav":
        return wav_path

    log_flush(f"Converting to {output_format.upper()}...")

    try:
        # Load the WAV file
        audio = AudioSegment.from_wav(wav_path)

        # Create output path
        output_path = wav_path.replace(".wav", f".{output_format}")

        # Export with appropriate settings
        if output_format == "mp3":
            audio.export(output_path, format="mp3", bitrate=bitrate)
        elif output_format == "ogg":
            audio.export(output_path, format="ogg", codec="libvorbis", bitrate=bitrate)

        log_flush(f"Converted to {output_path}")

        # Remove the original WAV to save space
        try:
            os.remove(wav_path)
            log_flush(f"Removed temporary WAV file", "DEBUG")
        except:
            pass

        return output_path

    except Exception as e:
        log_flush(f"Format conversion failed: {e}", "ERROR")
        log_flush("Keeping WAV format", "WARNING")
        return wav_path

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
    """Monitor GPU memory usage with detailed logging"""

    @staticmethod
    def get_gpu_info() -> dict:
        """Get current GPU information"""
        log_flush("Getting GPU info...", "DEBUG")
        try:
            if not torch.cuda.is_available():
                log_flush("CUDA not available!", "WARNING")
                return {
                    "available": False,
                    "name": "No GPU",
                    "total_gb": 0,
                    "used_gb": 0,
                    "free_gb": 0,
                    "utilization": 0
                }

            device = torch.cuda.current_device()
            log_flush(f"Current CUDA device: {device}", "DEBUG")

            props = torch.cuda.get_device_properties(device)
            total = props.total_memory / (1024 ** 3)
            allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
            free = total - reserved

            result = {
                "available": True,
                "name": props.name,
                "total_gb": round(total, 2),
                "used_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "free_gb": round(free, 2),
                "utilization": round((reserved / total) * 100, 1)
            }
            log_flush(f"GPU info retrieved: {result}", "DEBUG")
            return result

        except Exception as e:
            log_flush(f"ERROR getting GPU info: {e}", "ERROR")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            return {
                "available": False,
                "name": f"Error: {e}",
                "total_gb": 0,
                "used_gb": 0,
                "free_gb": 0,
                "utilization": 0
            }

    @staticmethod
    def log_gpu_status(prefix: str = ""):
        """Log current GPU status with full details"""
        log_flush(f"{prefix}Checking GPU status...", "DEBUG")
        info = GPUMonitor.get_gpu_info()
        if info["available"]:
            log_flush(f"{prefix}GPU [{info['name']}]: {info['used_gb']:.2f}GB allocated / {info['reserved_gb']:.2f}GB reserved / {info['free_gb']:.2f}GB free / {info['total_gb']:.2f}GB total ({info['utilization']:.0f}%)")
        else:
            log_flush(f"{prefix}No GPU available: {info.get('name', 'unknown')}", "WARNING")
        log_cuda_detailed()

    @staticmethod
    def clear_cache():
        """Clear GPU cache with detailed logging"""
        if torch.cuda.is_available():
            log_flush(">>> CLEARING GPU CACHE <<<")
            try:
                before_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                before_reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                log_flush(f"Before: allocated={before_alloc:.3f}GB, reserved={before_reserved:.3f}GB", "DEBUG")

                log_flush("Running gc.collect()...", "DEBUG")
                gc.collect()

                log_flush("Running torch.cuda.empty_cache()...", "DEBUG")
                torch.cuda.empty_cache()

                after_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                after_reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                log_flush(f"After: allocated={after_alloc:.3f}GB, reserved={after_reserved:.3f}GB", "DEBUG")
                log_flush(f"GPU cache cleared: {before_alloc:.3f}GB -> {after_alloc:.3f}GB allocated, {before_reserved:.3f}GB -> {after_reserved:.3f}GB reserved")

            except Exception as e:
                log_flush(f"ERROR clearing cache: {e}", "ERROR")
                import traceback
                traceback.print_exc()
                sys.stdout.flush()

    @staticmethod
    def check_vram_available(required_gb: float) -> Tuple[bool, str]:
        """Check if enough VRAM is available for a model"""
        log_flush(f"Checking if {required_gb}GB VRAM is available...")
        info = GPUMonitor.get_gpu_info()
        if not info["available"]:
            return False, "No GPU available"

        # Add 2GB safety margin
        safe_required = required_gb + 2.0
        log_flush(f"Required: {required_gb}GB + 2GB safety = {safe_required}GB", "DEBUG")
        log_flush(f"Available: {info['free_gb']}GB free", "DEBUG")

        if info["free_gb"] < safe_required:
            msg = f"Insufficient VRAM: need {safe_required:.1f}GB (including 2GB safety margin), only {info['free_gb']:.1f}GB free"
            log_flush(msg, "WARNING")
            return False, msg

        log_flush(f"VRAM check PASSED: {info['free_gb']:.1f}GB free >= {safe_required:.1f}GB required")
        return True, "OK"


class AudioGenerator:
    """
    Main audio generation class
    Handles MusicGen and AudioGen models with lazy loading
    """

    def __init__(self):
        log_flush("AudioGenerator.__init__() called", "DEBUG")
        self.current_model_key: Optional[str] = None
        self.current_model_type: Optional[str] = None  # "music" or "sound"
        self.model = None
        self.processor = None

        log_flush("Checking CUDA availability...", "DEBUG")
        cuda_available = torch.cuda.is_available()
        self.device = "cuda" if cuda_available else "cpu"
        log_flush(f"CUDA available: {cuda_available}, using device: {self.device}")

        if cuda_available:
            log_flush(f"CUDA version: {torch.version.cuda}", "DEBUG")
            log_flush(f"PyTorch version: {torch.__version__}", "DEBUG")
            log_flush(f"CUDA device count: {torch.cuda.device_count()}", "DEBUG")
            GPUMonitor.log_gpu_status("INIT: ")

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
        log_flush("=" * 60)
        log_flush(f">>> LOAD MODEL REQUEST: {model_key} ({model_type}) <<<")
        log_flush("=" * 60)

        # Check if already loaded
        if (self.current_model_key == model_key and
            self.current_model_type == model_type and
            self.model is not None):
            log_flush("Model already loaded, skipping")
            return True

        try:
            config = self._get_model_config(model_key, model_type)
            log_flush(f"Model config: {config.name}")
            log_flush(f"  HuggingFace ID: {config.hf_id}")
            log_flush(f"  Parameters: {config.params}")
            log_flush(f"  Expected VRAM: ~{config.vram_gb}GB")
            log_flush(f"  Max duration: {config.max_duration}s")

            # SAFETY CHECK: Verify VRAM before loading
            log_flush("-" * 40)
            log_flush("STEP 1: VRAM Safety Check")
            log_flush("-" * 40)
            GPUMonitor.log_gpu_status("BEFORE LOAD: ")
            vram_ok, vram_msg = GPUMonitor.check_vram_available(config.vram_gb)
            if not vram_ok:
                log_flush(f"!!! ABORTING LOAD: {vram_msg} !!!", "ERROR")
                if progress_callback:
                    progress_callback(0, f"Error: {vram_msg}")
                return False

            # Clear existing model first
            if self.model is not None:
                log_flush("-" * 40)
                log_flush("STEP 2: Unloading previous model")
                log_flush("-" * 40)
                if progress_callback:
                    progress_callback(0.1, "Unloading previous model...")
                self.unload_model()
                GPUMonitor.log_gpu_status("AFTER UNLOAD: ")

            if progress_callback:
                progress_callback(0.2, f"Loading {config.name}...")

            # Import here to avoid slow startup
            log_flush("-" * 40)
            log_flush("STEP 3: Importing transformers")
            log_flush("-" * 40)
            log_flush("Importing transformers library (this may take a moment)...")
            from transformers import AutoProcessor, MusicgenForConditionalGeneration
            log_flush("Transformers imported OK")

            if progress_callback:
                progress_callback(0.3, "Loading processor...")

            log_flush("-" * 40)
            log_flush("STEP 4: Loading processor")
            log_flush("-" * 40)
            log_flush(f"Loading processor from {config.hf_id}...")
            self.processor = AutoProcessor.from_pretrained(config.hf_id)
            log_flush("Processor loaded OK")
            GPUMonitor.log_gpu_status("AFTER PROCESSOR: ")

            if progress_callback:
                progress_callback(0.5, "Loading model weights (this takes a while)...")

            log_flush("-" * 40)
            log_flush("STEP 5: Loading model weights to CPU")
            log_flush("-" * 40)
            log_flush(f"Loading model weights from {config.hf_id}...")
            log_flush(">>> This may take 1-2 minutes on first download <<<")
            log_flush(">>> Weights are loaded to CPU first, then moved to GPU <<<")

            load_start = time.time()
            self.model = MusicgenForConditionalGeneration.from_pretrained(config.hf_id)
            load_time = time.time() - load_start

            log_flush(f"Model weights loaded to CPU in {load_time:.1f}s")
            GPUMonitor.log_gpu_status("AFTER WEIGHTS LOAD (still on CPU): ")

            if progress_callback:
                progress_callback(0.8, f"Moving to {self.device}...")

            log_flush("-" * 40)
            log_flush("STEP 6: Moving model to GPU")
            log_flush("-" * 40)
            log_flush(f">>> CRITICAL: Moving model to {self.device} <<<")
            log_flush(">>> This is where CUDA errors typically occur <<<")

            try:
                move_start = time.time()
                log_flush("Calling model.to(device)...", "DEBUG")
                self.model = self.model.to(self.device)
                move_time = time.time() - move_start
                log_flush(f"Model moved to GPU successfully in {move_time:.1f}s!")
            except Exception as cuda_error:
                log_flush(f"!!! CUDA ERROR during model.to({self.device}): {cuda_error} !!!", "ERROR")
                import traceback
                traceback.print_exc()
                sys.stdout.flush()
                raise cuda_error

            GPUMonitor.log_gpu_status("AFTER GPU MOVE: ")

            self.current_model_key = model_key
            self.current_model_type = model_type

            if progress_callback:
                progress_callback(1.0, "Model loaded!")

            log_flush("=" * 60)
            log_flush(">>> MODEL LOAD COMPLETE - SUCCESS <<<")
            log_flush("=" * 60)
            return True

        except Exception as e:
            log_flush(f"!!! MODEL LOAD FAILED: {e} !!!", "ERROR")
            log_flush("Full traceback:", "ERROR")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            self.model = None
            self.processor = None
            GPUMonitor.clear_cache()
            return False

    def unload_model(self):
        """Unload the current model to free memory"""
        log_flush("=" * 40)
        log_flush(">>> UNLOADING MODEL <<<")
        log_flush("=" * 40)
        GPUMonitor.log_gpu_status("BEFORE UNLOAD: ")

        if self.model is not None:
            log_flush("Deleting model from memory...", "DEBUG")
            try:
                # Move to CPU first to free GPU memory
                log_flush("Moving model to CPU before deletion...", "DEBUG")
                self.model = self.model.to('cpu')
                GPUMonitor.log_gpu_status("AFTER CPU MOVE: ")
            except Exception as e:
                log_flush(f"Error moving to CPU (continuing): {e}", "WARNING")

            del self.model
            self.model = None
            log_flush("Model deleted from memory")
        else:
            log_flush("No model to delete", "DEBUG")

        if self.processor is not None:
            log_flush("Deleting processor...", "DEBUG")
            del self.processor
            self.processor = None
            log_flush("Processor deleted")
        else:
            log_flush("No processor to delete", "DEBUG")

        self.current_model_key = None
        self.current_model_type = None

        GPUMonitor.clear_cache()
        GPUMonitor.log_gpu_status("AFTER UNLOAD: ")
        log_flush("Model unload complete")

    def generate(
        self,
        prompt: str,
        duration: float = 10.0,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        top_k: int = 250,
        output_format: str = "wav",
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Generate audio from a text prompt

        Args:
            prompt: Text description of the audio to generate
            duration: Duration in seconds
            guidance_scale: Classifier-free guidance scale (higher = more adherence to prompt)
            output_format: Output format ('wav', 'mp3', 'ogg')
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            progress_callback: Optional callback for progress updates (progress, message)

        Returns:
            Tuple of (file_path, error_message)
        """
        log_flush("=" * 60)
        log_flush(">>> AUDIO GENERATION REQUEST <<<")
        log_flush("=" * 60)
        log_flush(f"Duration: {duration}s")
        log_flush(f"Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
        log_flush(f"Parameters: guidance={guidance_scale}, temp={temperature}, top_k={top_k}")

        if self.model is None or self.processor is None:
            log_flush("ERROR: No model loaded!", "ERROR")
            return None, "No model loaded. Please load a model first."

        # SAFETY: Force cleanup before starting generation
        log_flush("-" * 40)
        log_flush("PRE-GENERATION CLEANUP")
        log_flush("-" * 40)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        GPUMonitor.log_gpu_status("BEFORE GENERATE: ")

        # SAFETY: Estimate VRAM needed and check availability
        # Generation uses roughly: model_size + (duration * 0.15GB) for working memory
        # Add 4GB safety buffer for spikes
        model_config = self._get_model_config(self.current_model_key, self.current_model_type)
        estimated_generation_vram = model_config.vram_gb + (duration * 0.15) + 4.0
        gpu_info = GPUMonitor.get_gpu_info()

        log_flush(f"VRAM estimate: model={model_config.vram_gb}GB + generation~{duration * 0.15:.1f}GB + 4GB buffer = {estimated_generation_vram:.1f}GB needed")
        log_flush(f"VRAM available: {gpu_info['free_gb']:.1f}GB free, {gpu_info['total_gb']:.1f}GB total")

        if gpu_info['free_gb'] < estimated_generation_vram:
            error_msg = f"Not enough VRAM for {duration}s generation. Need ~{estimated_generation_vram:.1f}GB, only {gpu_info['free_gb']:.1f}GB free. Try shorter duration or smaller model."
            log_flush(f"!!! {error_msg} !!!", "ERROR")
            return None, error_msg

        log_flush("VRAM check PASSED - proceeding with generation")

        try:
            if progress_callback:
                progress_callback(0.1, "Processing prompt...")

            log_flush("-" * 40)
            log_flush("STEP 1: Processing prompt")
            log_flush("-" * 40)
            inputs = self.processor(
                text=[prompt],
                padding=True,
                return_tensors="pt",
            )
            log_flush(f"Inputs prepared, moving to {self.device}...", "DEBUG")
            inputs = inputs.to(self.device)
            log_flush("Inputs moved to device")
            GPUMonitor.log_gpu_status("AFTER INPUT PREP: ")

            # Calculate tokens needed
            max_new_tokens = int(duration * TOKENS_PER_SECOND)
            log_flush(f"Will generate {max_new_tokens} tokens for {duration}s audio")

            if progress_callback:
                progress_callback(0.2, f"Generating {duration}s of audio ({max_new_tokens} tokens)...")

            log_flush("-" * 40)
            log_flush("STEP 2: Running model.generate()")
            log_flush("-" * 40)
            log_flush(">>> GENERATION STARTING - This will take time <<<")
            start_time = time.time()

            try:
                with torch.no_grad():
                    log_flush("Entered torch.no_grad() context", "DEBUG")
                    audio_values = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        guidance_scale=guidance_scale,
                        temperature=temperature,
                        top_k=top_k,
                    )
            except Exception as gen_error:
                log_flush(f"!!! GENERATION ERROR: {gen_error} !!!", "ERROR")
                import traceback
                traceback.print_exc()
                sys.stdout.flush()

                # CRITICAL: Clean up on generation failure
                log_flush("Attempting emergency cleanup after generation error...")
                try:
                    # Try to delete inputs if they exist
                    if 'inputs' in dir():
                        del inputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    GPUMonitor.log_gpu_status("AFTER ERROR CLEANUP: ")
                except Exception as cleanup_error:
                    log_flush(f"Cleanup also failed: {cleanup_error}", "ERROR")

                raise gen_error

            generation_time = time.time() - start_time
            log_flush(f">>> GENERATION COMPLETE in {generation_time:.1f}s <<<")
            GPUMonitor.log_gpu_status("AFTER GENERATE: ")

            if progress_callback:
                progress_callback(0.8, "Processing audio...")

            log_flush("-" * 40)
            log_flush("STEP 3: Converting to audio file")
            log_flush("-" * 40)
            log_flush("Moving audio data to CPU...", "DEBUG")
            audio_data = audio_values[0, 0].cpu().numpy()
            sample_rate = self.model.config.audio_encoder.sampling_rate
            log_flush(f"Audio shape: {audio_data.shape}, sample_rate: {sample_rate}", "DEBUG")

            # CRITICAL: Free GPU memory from generation tensors
            log_flush("-" * 40)
            log_flush("STEP 4: Freeing GPU memory from generation")
            log_flush("-" * 40)
            GPUMonitor.log_gpu_status("BEFORE CLEANUP: ")

            # Delete the GPU tensors explicitly
            del audio_values
            del inputs
            log_flush("Deleted audio_values and inputs tensors", "DEBUG")

            # Force garbage collection and clear CUDA cache
            gc.collect()
            torch.cuda.empty_cache()
            log_flush("Ran gc.collect() and torch.cuda.empty_cache()", "DEBUG")

            # Synchronize to ensure all CUDA operations complete
            torch.cuda.synchronize()
            log_flush("CUDA synchronized", "DEBUG")

            GPUMonitor.log_gpu_status("AFTER CLEANUP: ")

            # Save to temp file (always WAV first, then convert if needed)
            temp_path = CACHE_DIR / f"generated_{int(time.time())}.wav"
            log_flush(f"Saving to {temp_path}...", "DEBUG")
            wavfile.write(str(temp_path), rate=sample_rate, data=audio_data)
            log_flush(f"Saved WAV to {temp_path}")

            # Convert to requested format if not WAV
            if output_format.lower() != "wav":
                if progress_callback:
                    progress_callback(0.9, f"Converting to {output_format.upper()}...")
                temp_path = convert_audio_format(str(temp_path), output_format)
            else:
                temp_path = str(temp_path)

            actual_duration = len(audio_data) / sample_rate

            if progress_callback:
                progress_callback(
                    1.0,
                    f"Done! Generated {actual_duration:.1f}s in {generation_time:.1f}s"
                )

            log_flush("=" * 60)
            log_flush(f">>> SUCCESS: {actual_duration:.1f}s audio in {generation_time:.1f}s <<<")
            log_flush("=" * 60)
            return str(temp_path), None

        except Exception as e:
            error_msg = f"Generation error: {str(e)}"
            log_flush(f"!!! {error_msg} !!!", "ERROR")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            GPUMonitor.clear_cache()
            return None, error_msg

    def generate_continuation(
        self,
        audio_path: str,
        prompt: str,
        continuation_duration: float = 10.0,
        guidance_scale: float = 3.0,
        output_format: str = "wav",
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Generate a continuation of existing audio

        Args:
            audio_path: Path to the source audio file
            output_format: Output format ('wav', 'mp3', 'ogg')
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

            # Get audio data - copy to CPU
            audio_data = audio_values[0, 0].cpu().numpy()
            sample_rate = self.model.config.audio_encoder.sampling_rate

            # CRITICAL: Free GPU memory from generation tensors
            log_flush("Freeing GPU memory from continuation generation...")
            GPUMonitor.log_gpu_status("BEFORE CLEANUP: ")

            del audio_values
            del inputs
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            GPUMonitor.log_gpu_status("AFTER CLEANUP: ")

            # Save to temp file (always WAV first, then convert if needed)
            temp_path = CACHE_DIR / f"continuation_{int(time.time())}.wav"
            wavfile.write(str(temp_path), rate=sample_rate, data=audio_data)

            # Convert to requested format if not WAV
            if output_format.lower() != "wav":
                if progress_callback:
                    progress_callback(0.9, f"Converting to {output_format.upper()}...")
                temp_path = convert_audio_format(str(temp_path), output_format)
            else:
                temp_path = str(temp_path)

            actual_duration = len(audio_data) / sample_rate

            if progress_callback:
                progress_callback(
                    1.0,
                    f"Done! Generated {actual_duration:.1f}s continuation in {generation_time:.1f}s"
                )

            return str(temp_path), None

        except Exception as e:
            error_msg = f"Continuation error: {str(e)}"
            log_flush(f"Continuation error: {e}", "ERROR")
            # Clean up on error too
            gc.collect()
            torch.cuda.empty_cache()
            return None, error_msg

    def cleanup_generation_memory(self):
        """
        Force cleanup of GPU memory after generation.
        Call this if memory seems stuck after generation.
        The model stays loaded - only intermediate tensors are cleared.
        """
        log_flush("=" * 40)
        log_flush(">>> FORCED MEMORY CLEANUP <<<")
        log_flush("=" * 40)
        GPUMonitor.log_gpu_status("BEFORE FORCED CLEANUP: ")

        # Run garbage collection first to release Python references
        log_flush("Running Python garbage collection...", "DEBUG")
        gc.collect()

        # Clear CUDA cache
        if torch.cuda.is_available():
            log_flush("Clearing CUDA cache...", "DEBUG")
            torch.cuda.empty_cache()

            # Synchronize to ensure cleanup completes
            torch.cuda.synchronize()

            # Reset peak memory stats for tracking
            torch.cuda.reset_peak_memory_stats()
            log_flush("Reset peak memory stats", "DEBUG")

        GPUMonitor.log_gpu_status("AFTER FORCED CLEANUP: ")
        log_flush("Forced cleanup complete")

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
