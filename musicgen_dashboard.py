"""
MusicGen Dashboard - AI Music & Sound Generation Studio
A Gradio-based interface for generating music and sound effects
"""
import os
import time
from pathlib import Path

# Set environment variable before any imports
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# CRITICAL: Import torch FIRST before any other libraries to avoid Windows DLL conflicts
import torch
import gradio as gr

from core import (
    ARCHIVE_DIR,
    AUDIOGEN_MODELS,
    DEFAULT_PARAMS,
    MUSIC_PRESETS,
    MUSICGEN_MODELS,
    SAMPLE_RATE,
    SOUND_PRESETS,
    THEME_COLORS,
    archive,
    generator,
    GPUMonitor,
)

# Custom CSS for dark theme
CUSTOM_CSS = """
/* Main theme */
.gradio-container {
    background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%) !important;
}

/* Headers */
h1, h2, h3 {
    color: #e4e4e7 !important;
}

/* Cards and groups */
.gr-group {
    background: rgba(30, 30, 50, 0.8) !important;
    border: 1px solid rgba(124, 58, 237, 0.3) !important;
    border-radius: 12px !important;
}

/* Buttons */
.gr-button-primary {
    background: linear-gradient(135deg, #7c3aed 0%, #3b82f6 100%) !important;
    border: none !important;
    font-weight: 600 !important;
}

.gr-button-primary:hover {
    background: linear-gradient(135deg, #8b5cf6 0%, #60a5fa 100%) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(124, 58, 237, 0.4) !important;
}

/* Audio player */
.gr-audio {
    border: 2px solid rgba(124, 58, 237, 0.4) !important;
    border-radius: 8px !important;
}

/* Tabs */
.gr-tab-nav {
    background: rgba(20, 20, 35, 0.9) !important;
    border-radius: 8px 8px 0 0 !important;
}

.gr-tab-nav button {
    color: #a1a1aa !important;
    font-weight: 500 !important;
}

.gr-tab-nav button.selected {
    color: #7c3aed !important;
    border-bottom: 2px solid #7c3aed !important;
}

/* Sliders */
.gr-slider input[type="range"] {
    accent-color: #7c3aed !important;
}

/* Text inputs */
.gr-textbox textarea, .gr-textbox input {
    background: rgba(20, 20, 35, 0.9) !important;
    border: 1px solid rgba(124, 58, 237, 0.3) !important;
    color: #e4e4e7 !important;
}

/* Progress bar */
.gr-progress-bar {
    background: linear-gradient(90deg, #7c3aed 0%, #3b82f6 100%) !important;
}

/* Status badge */
.status-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 16px;
    font-size: 12px;
    font-weight: 600;
}

.status-ready {
    background: rgba(34, 197, 94, 0.2);
    color: #22c55e;
    border: 1px solid rgba(34, 197, 94, 0.4);
}

.status-loading {
    background: rgba(234, 179, 8, 0.2);
    color: #eab308;
    border: 1px solid rgba(234, 179, 8, 0.4);
}

/* Archive cards */
.archive-card {
    background: rgba(30, 30, 50, 0.6);
    border-radius: 8px;
    padding: 12px;
    margin: 8px 0;
}

/* GPU monitor */
.gpu-monitor {
    background: rgba(20, 20, 35, 0.9);
    border: 1px solid rgba(124, 58, 237, 0.3);
    border-radius: 8px;
    padding: 12px;
    font-family: monospace;
}
"""


def get_gpu_status_html(detailed: bool = False):
    """Generate HTML for GPU status display"""
    info = GPUMonitor.get_gpu_info()
    if not info["available"]:
        return """
        <div class="gpu-monitor">
            <span style="color: #ef4444;">No GPU Available</span><br>
            Running on CPU (will be slow)
        </div>
        """

    # Color based on utilization
    if info["utilization"] < 50:
        color = "#22c55e"  # Green
        status = "Healthy"
        status_icon = "[OK]"
    elif info["utilization"] < 80:
        color = "#eab308"  # Yellow
        status = "Moderate"
        status_icon = "[!]"
    else:
        color = "#ef4444"  # Red
        status = "High Usage"
        status_icon = "[!!]"

    # Calculate model capacity warnings
    model_info = generator.get_model_info()
    free_gb = info["free_gb"]

    # Estimate what models can fit
    can_fit_large = free_gb >= 13
    can_fit_medium = free_gb >= 6
    can_fit_small = free_gb >= 2

    capacity_html = ""
    if detailed:
        capacity_html = f"""
        <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.1);">
            <div style="font-size: 11px; color: #a1a1aa; margin-bottom: 8px;">Model Capacity:</div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 11px;">
                <div style="padding: 6px; background: {'rgba(34,197,94,0.2)' if can_fit_large else 'rgba(239,68,68,0.2)'}; border-radius: 4px; text-align: center;">
                    <span style="color: {'#22c55e' if can_fit_large else '#ef4444'};">Large</span><br>
                    <span style="color: #71717a;">13GB</span>
                </div>
                <div style="padding: 6px; background: {'rgba(34,197,94,0.2)' if can_fit_medium else 'rgba(239,68,68,0.2)'}; border-radius: 4px; text-align: center;">
                    <span style="color: {'#22c55e' if can_fit_medium else '#ef4444'};">Medium</span><br>
                    <span style="color: #71717a;">6GB</span>
                </div>
                <div style="padding: 6px; background: {'rgba(34,197,94,0.2)' if can_fit_small else 'rgba(239,68,68,0.2)'}; border-radius: 4px; text-align: center;">
                    <span style="color: {'#22c55e' if can_fit_small else '#ef4444'};">Small</span><br>
                    <span style="color: #71717a;">2GB</span>
                </div>
            </div>
        </div>
        """

    return f"""
    <div class="gpu-monitor">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="color: #7c3aed; font-weight: bold;">{info['name']}</span>
            <span style="color: {color}; font-size: 12px;">{status_icon} {status}</span>
        </div>

        <div style="margin-top: 12px;">
            <div style="display: flex; justify-content: space-between; font-size: 11px; color: #a1a1aa; margin-bottom: 4px;">
                <span>VRAM Usage</span>
                <span>{info['utilization']:.0f}%</span>
            </div>
            <div style="background: rgba(255,255,255,0.1); border-radius: 4px; height: 12px; overflow: hidden;">
                <div style="width: {info['utilization']}%; height: 100%; background: linear-gradient(90deg, #7c3aed, {color}); transition: width 0.3s;"></div>
            </div>
        </div>

        <div style="margin-top: 12px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; text-align: center;">
            <div>
                <div style="font-size: 16px; font-weight: bold; color: #3b82f6;">{info['used_gb']:.1f}</div>
                <div style="font-size: 10px; color: #71717a;">Used GB</div>
            </div>
            <div>
                <div style="font-size: 16px; font-weight: bold; color: #22c55e;">{info['free_gb']:.1f}</div>
                <div style="font-size: 10px; color: #71717a;">Free GB</div>
            </div>
            <div>
                <div style="font-size: 16px; font-weight: bold; color: #7c3aed;">{info['total_gb']:.1f}</div>
                <div style="font-size: 10px; color: #71717a;">Total GB</div>
            </div>
        </div>
        {capacity_html}
    </div>
    """


def get_model_status_html():
    """Generate HTML for model status display"""
    info = generator.get_model_info()
    if not info["loaded"]:
        return """
        <div style="padding: 8px; background: rgba(239, 68, 68, 0.1); border-radius: 8px; border: 1px solid rgba(239, 68, 68, 0.3);">
            <span style="color: #ef4444;">⚪ No model loaded</span>
        </div>
        """

    return f"""
    <div style="padding: 8px; background: rgba(34, 197, 94, 0.1); border-radius: 8px; border: 1px solid rgba(34, 197, 94, 0.3);">
        <span style="color: #22c55e;">🟢 {info['name']}</span><br>
        <span style="font-size: 12px; color: #a1a1aa;">
            {info['params']} params | Max {info['max_duration']}s | ~{info['vram_gb']}GB VRAM
        </span>
    </div>
    """


def load_model(model_key: str, model_type: str, progress=gr.Progress()):
    """Load a model with progress tracking"""
    def callback(p, msg):
        progress(p, desc=msg)

    success = generator.load_model(model_key, model_type, progress_callback=callback)

    if success:
        return (
            get_model_status_html(),
            get_gpu_status_html(detailed=True),
            f"[OK] Loaded {MUSICGEN_MODELS[model_key].name}",
            gr.update(interactive=True),  # Enable generate button
            gr.update(maximum=MUSICGEN_MODELS[model_key].max_duration)  # Update duration slider
        )
    else:
        return (
            get_model_status_html(),
            get_gpu_status_html(detailed=True),
            "[ERR] Failed to load model",
            gr.update(interactive=False),
            gr.update()
        )


def generate_music(prompt: str, duration: float, output_format: str, guidance: float, temperature: float, progress=gr.Progress()):
    """Generate music from prompt"""
    if not prompt.strip():
        return None, "Please enter a prompt"

    def callback(p, msg):
        progress(p, desc=msg)

    audio_path, error = generator.generate(
        prompt=prompt,
        duration=duration,
        guidance_scale=guidance,
        temperature=temperature,
        output_format=output_format,
        progress_callback=callback
    )

    if error:
        return None, f"[ERR] {error}"

    return audio_path, f"[OK] Generated {duration}s of {output_format.upper()} audio"


def generate_sound(prompt: str, duration: float, output_format: str, guidance: float, progress=gr.Progress()):
    """Generate sound effect from prompt"""
    if not prompt.strip():
        return None, "Please enter a prompt"

    def callback(p, msg):
        progress(p, desc=msg)

    audio_path, error = generator.generate(
        prompt=prompt,
        duration=duration,
        guidance_scale=guidance,
        output_format=output_format,
        progress_callback=callback
    )

    if error:
        return None, f"[ERR] {error}"

    return audio_path, f"[OK] Generated {duration}s {output_format.upper()} sound effect"


def continue_audio(source_audio, prompt: str, duration: float, output_format: str, guidance: float, progress=gr.Progress()):
    """Continue/extend existing audio"""
    if source_audio is None:
        return None, "Please upload or select source audio"

    if not prompt.strip():
        return None, "Please enter a style prompt for continuation"

    def callback(p, msg):
        progress(p, desc=msg)

    audio_path, error = generator.generate_continuation(
        audio_path=source_audio,
        prompt=prompt,
        continuation_duration=duration,
        guidance_scale=guidance,
        output_format=output_format,
        progress_callback=callback
    )

    if error:
        return None, f"[ERR] {error}"

    return audio_path, f"[OK] Extended audio by {duration}s"


def save_to_archive(audio_path, prompt: str, custom_name: str, audio_type: str = "music"):
    """Save generated audio to archive"""
    if audio_path is None:
        return "[ERR] No audio to save", refresh_archive_list(audio_type)

    model_info = generator.get_model_info()
    model_name = model_info.get("name", "Unknown")

    # Get audio duration with error handling
    try:
        import scipy.io.wavfile as wavfile
        sr, data = wavfile.read(audio_path)
        duration = len(data) / sr
    except Exception as e:
        return f"[ERR] Failed to read audio file: {str(e)}", refresh_archive_list(audio_type)

    metadata = archive.save(
        audio_path=audio_path,
        prompt=prompt,
        model=model_name,
        duration=duration,
        sample_rate=sr,
        audio_type=audio_type,
        custom_name=custom_name if custom_name.strip() else None
    )

    return f"[OK] Saved as {metadata.filename}", refresh_archive_list(audio_type)


def refresh_archive_list(audio_type: str = None, search: str = "", favorites_only: bool = False):
    """Refresh the archive list display"""
    items = archive.list_all(
        audio_type=audio_type,
        favorites_only=favorites_only,
        search_query=search if search.strip() else None
    )

    if not items:
        return []

    # Return list of tuples (audio_path, label)
    result = []
    for item in items:
        path = archive.get_file_path(item.id)
        if path and path.exists():
            label = f"{item.prompt[:50]}..." if len(item.prompt) > 50 else item.prompt
            fav = "[*] " if item.favorite else ""
            result.append((str(path), f"{fav}{label}"))

    return result


def delete_from_archive(audio_path: str, audio_type: str):
    """Delete item from archive by path"""
    if not audio_path:
        return "No item selected", refresh_archive_list(audio_type)

    # Find item by path
    for item_id, item in archive.items.items():
        item_path = archive.get_file_path(item_id)
        if item_path and str(item_path) == audio_path:
            archive.delete(item_id)
            return "[OK] Deleted", refresh_archive_list(audio_type)

    return "[ERR] Item not found", refresh_archive_list(audio_type)


def apply_preset(preset_name: str, presets_dict: dict):
    """Apply a preset prompt"""
    if preset_name in presets_dict:
        return presets_dict[preset_name]
    return ""


def get_archive_stats():
    """Get archive statistics as HTML"""
    stats = archive.get_stats()
    return f"""
    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; text-align: center;">
        <div style="background: rgba(124, 58, 237, 0.1); padding: 12px; border-radius: 8px;">
            <div style="font-size: 24px; font-weight: bold; color: #7c3aed;">{stats['total_items']}</div>
            <div style="font-size: 12px; color: #a1a1aa;">Total Items</div>
        </div>
        <div style="background: rgba(59, 130, 246, 0.1); padding: 12px; border-radius: 8px;">
            <div style="font-size: 24px; font-weight: bold; color: #3b82f6;">{stats['music_count']}</div>
            <div style="font-size: 12px; color: #a1a1aa;">Music Tracks</div>
        </div>
        <div style="background: rgba(34, 211, 238, 0.1); padding: 12px; border-radius: 8px;">
            <div style="font-size: 24px; font-weight: bold; color: #22d3ee;">{stats['total_duration_formatted']}</div>
            <div style="font-size: 12px; color: #a1a1aa;">Total Duration</div>
        </div>
    </div>
    """


# Build the Gradio interface
def create_app():
    # Create theme
    theme = gr.themes.Base(
        primary_hue="purple",
        secondary_hue="blue",
        neutral_hue="slate",
    )

    with gr.Blocks(title="MusicGen Studio") as app:

        # Header
        gr.Markdown("""
        # MusicGen Studio
        ### AI-Powered Music & Sound Generation
        """)

        # Top status bar with detailed GPU info
        with gr.Row():
            with gr.Column(scale=2):
                model_status = gr.HTML(get_model_status_html())
            with gr.Column(scale=2):
                gpu_status = gr.HTML(get_gpu_status_html(detailed=True))
            with gr.Column(scale=1):
                with gr.Row():
                    refresh_gpu_btn = gr.Button("Refresh", variant="secondary", size="sm")
                    cleanup_gpu_btn = gr.Button("Cleanup VRAM", variant="stop", size="sm")

        # Main tabs
        with gr.Tabs() as tabs:

            # ===== TAB 1: MUSIC GENERATOR =====
            with gr.Tab("🎼 Music Generator", id="music"):
                with gr.Row():
                    # Left column - Controls
                    with gr.Column(scale=1):
                        gr.Markdown("### Generation Settings")

                        music_model = gr.Dropdown(
                            choices=[(v.name, k) for k, v in MUSICGEN_MODELS.items()],
                            value="small",  # Start with smallest model for safety
                            label="Model Quality",
                            info="Start with Small (safest), upgrade once working"
                        )

                        load_music_btn = gr.Button("🔄 Load Model", variant="secondary")

                        gr.Markdown("---")

                        music_preset = gr.Dropdown(
                            choices=list(MUSIC_PRESETS.keys()),
                            label="Quick Preset",
                            info="Select a genre preset"
                        )

                        music_prompt = gr.Textbox(
                            label="Describe your music",
                            placeholder="e.g., upbeat electronic dance music with synthesizers and a driving beat",
                            lines=3,
                        )

                        with gr.Row():
                            music_duration = gr.Slider(
                                minimum=5,
                                maximum=60,
                                value=15,
                                step=5,
                                label="Duration (seconds)",
                            )
                            music_format = gr.Dropdown(
                                choices=["wav", "mp3", "ogg"],
                                value="mp3",
                                label="Output Format",
                                info="MP3/OGG are smaller files"
                            )

                        with gr.Row():
                            music_guidance = gr.Slider(
                                minimum=1.0,
                                maximum=10.0,
                                value=3.0,
                                step=0.5,
                                label="Guidance",
                                info="Higher = more prompt adherence"
                            )
                            music_temp = gr.Slider(
                                minimum=0.5,
                                maximum=1.5,
                                value=1.0,
                                step=0.1,
                                label="Temperature",
                                info="Higher = more creative"
                            )

                        generate_music_btn = gr.Button(
                            "🎵 Generate Music",
                            variant="primary",
                            interactive=False
                        )

                    # Right column - Output
                    with gr.Column(scale=1):
                        gr.Markdown("### Generated Audio")

                        music_output = gr.Audio(
                            label="Output",
                            type="filepath",
                            interactive=False,
                            waveform_options={
                                "waveform_color": "#7c3aed",
                                "waveform_progress_color": "#3b82f6",
                            }
                        )

                        music_status = gr.Textbox(
                            label="Status",
                            interactive=False,
                            value="Load a model to begin"
                        )

                        gr.Markdown("### Save to Archive")
                        music_save_name = gr.Textbox(
                            label="Custom name (optional)",
                            placeholder="My awesome track"
                        )
                        save_music_btn = gr.Button("💾 Save to Archive", variant="secondary")
                        save_music_status = gr.Textbox(label="", interactive=False, visible=False)

            # ===== TAB 2: SOUND EFFECTS =====
            with gr.Tab("🔊 Sound Effects", id="sounds"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Sound Effect Settings")

                        gr.Markdown("""
                        > **Note:** Sound effects use the same model as music.
                        > For best results, use the Medium model.
                        """)

                        sound_preset = gr.Dropdown(
                            choices=list(SOUND_PRESETS.keys()),
                            label="Quick Preset",
                            info="Select a sound category"
                        )

                        sound_prompt = gr.Textbox(
                            label="Describe the sound",
                            placeholder="e.g., thunderstorm with heavy rain and distant thunder",
                            lines=3,
                        )

                        with gr.Row():
                            sound_duration = gr.Slider(
                                minimum=2,
                                maximum=30,
                                value=10,
                                step=2,
                                label="Duration (seconds)",
                            )
                            sound_format = gr.Dropdown(
                                choices=["wav", "mp3", "ogg"],
                                value="mp3",
                                label="Output Format",
                            )

                        sound_guidance = gr.Slider(
                            minimum=1.0,
                            maximum=10.0,
                            value=3.0,
                            step=0.5,
                            label="Guidance",
                        )

                        generate_sound_btn = gr.Button(
                            "🔊 Generate Sound",
                            variant="primary",
                            interactive=False
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Generated Sound")

                        sound_output = gr.Audio(
                            label="Output",
                            type="filepath",
                            interactive=False,
                            waveform_options={
                                "waveform_color": "#22d3ee",
                                "waveform_progress_color": "#3b82f6",
                            }
                        )

                        sound_status = gr.Textbox(
                            label="Status",
                            interactive=False,
                            value="Load a model first (Music Generator tab)"
                        )

                        gr.Markdown("### Save to Archive")
                        sound_save_name = gr.Textbox(
                            label="Custom name (optional)",
                            placeholder="Thunder effect"
                        )
                        save_sound_btn = gr.Button("💾 Save to Archive", variant="secondary")

            # ===== TAB 3: AUDIO CONTINUATION =====
            with gr.Tab("🔄 Continue Audio", id="continue"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Audio Continuation")
                        gr.Markdown("""
                        Upload audio or select from archive to extend it.
                        The AI will continue in the style you describe.
                        """)

                        continue_source = gr.Audio(
                            label="Source Audio",
                            type="filepath",
                        )

                        continue_prompt = gr.Textbox(
                            label="Continuation style",
                            placeholder="Continue with the same energy and style",
                            lines=2,
                        )

                        with gr.Row():
                            continue_duration = gr.Slider(
                                minimum=5,
                                maximum=30,
                                value=10,
                                step=5,
                                label="Duration to add (seconds)",
                            )
                            continue_format = gr.Dropdown(
                                choices=["wav", "mp3", "ogg"],
                                value="mp3",
                                label="Output Format",
                            )

                        continue_guidance = gr.Slider(
                            minimum=1.0,
                            maximum=10.0,
                            value=3.0,
                            step=0.5,
                            label="Guidance",
                        )

                        continue_btn = gr.Button(
                            "🔄 Extend Audio",
                            variant="primary",
                            interactive=False
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Extended Audio")

                        continue_output = gr.Audio(
                            label="Output",
                            type="filepath",
                            interactive=False,
                            waveform_options={
                                "waveform_color": "#22c55e",
                                "waveform_progress_color": "#3b82f6",
                            }
                        )

                        continue_status = gr.Textbox(
                            label="Status",
                            interactive=False,
                            value="Load a model first"
                        )

                        continue_save_name = gr.Textbox(
                            label="Custom name (optional)",
                            placeholder="Extended track"
                        )
                        save_continue_btn = gr.Button("💾 Save to Archive", variant="secondary")

            # ===== TAB 4: ARCHIVE =====
            with gr.Tab("📁 Archive", id="archive"):
                gr.Markdown("### Your Audio Library")

                archive_stats = gr.HTML(get_archive_stats())

                with gr.Row():
                    archive_search = gr.Textbox(
                        label="Search",
                        placeholder="Search prompts...",
                        scale=2
                    )
                    archive_type_filter = gr.Dropdown(
                        choices=[("All", None), ("Music", "music"), ("Sounds", "sound")],
                        value=None,
                        label="Filter by type",
                        scale=1
                    )
                    archive_favorites = gr.Checkbox(
                        label="Favorites only",
                        value=False
                    )
                    refresh_archive_btn = gr.Button("🔄 Refresh", scale=1)

                archive_list = gr.Dropdown(
                    choices=[],
                    label="Select audio",
                    interactive=True
                )

                archive_player = gr.Audio(
                    label="Preview",
                    type="filepath",
                    interactive=False,
                    waveform_options={
                        "waveform_color": "#7c3aed",
                        "waveform_progress_color": "#3b82f6",
                    }
                )

                with gr.Row():
                    archive_download_btn = gr.Button("⬇️ Download", variant="secondary")
                    archive_delete_btn = gr.Button("🗑️ Delete", variant="stop")

                archive_status = gr.Textbox(label="Status", interactive=False, visible=False)

        # ===== EVENT HANDLERS =====

        # GPU refresh
        refresh_gpu_btn.click(
            fn=lambda: get_gpu_status_html(detailed=True),
            outputs=[gpu_status]
        )

        # GPU cleanup
        def cleanup_and_refresh():
            generator.cleanup_generation_memory()
            return get_gpu_status_html(detailed=True)

        cleanup_gpu_btn.click(
            fn=cleanup_and_refresh,
            outputs=[gpu_status]
        )

        # Model loading
        load_music_btn.click(
            fn=load_model,
            inputs=[music_model, gr.State("music")],
            outputs=[model_status, gpu_status, music_status, generate_music_btn, music_duration]
        ).then(
            fn=lambda: gr.update(interactive=True),
            outputs=[generate_sound_btn]
        ).then(
            fn=lambda: gr.update(interactive=True),
            outputs=[continue_btn]
        )

        # Preset applications
        music_preset.change(
            fn=lambda x: apply_preset(x, MUSIC_PRESETS),
            inputs=[music_preset],
            outputs=[music_prompt]
        )

        sound_preset.change(
            fn=lambda x: apply_preset(x, SOUND_PRESETS),
            inputs=[sound_preset],
            outputs=[sound_prompt]
        )

        # Music generation
        generate_music_btn.click(
            fn=generate_music,
            inputs=[music_prompt, music_duration, music_format, music_guidance, music_temp],
            outputs=[music_output, music_status]
        ).then(
            fn=lambda: get_gpu_status_html(detailed=True),
            outputs=[gpu_status]
        )

        # Sound generation
        generate_sound_btn.click(
            fn=generate_sound,
            inputs=[sound_prompt, sound_duration, sound_format, sound_guidance],
            outputs=[sound_output, sound_status]
        ).then(
            fn=lambda: get_gpu_status_html(detailed=True),
            outputs=[gpu_status]
        )

        # Continuation
        continue_btn.click(
            fn=continue_audio,
            inputs=[continue_source, continue_prompt, continue_duration, continue_format, continue_guidance],
            outputs=[continue_output, continue_status]
        ).then(
            fn=lambda: get_gpu_status_html(detailed=True),
            outputs=[gpu_status]
        )

        # Save to archive
        save_music_btn.click(
            fn=lambda a, p, n: save_to_archive(a, p, n, "music"),
            inputs=[music_output, music_prompt, music_save_name],
            outputs=[music_status, archive_list]
        ).then(
            fn=get_archive_stats,
            outputs=[archive_stats]
        )

        save_sound_btn.click(
            fn=lambda a, p, n: save_to_archive(a, p, n, "sound"),
            inputs=[sound_output, sound_prompt, sound_save_name],
            outputs=[sound_status, archive_list]
        ).then(
            fn=get_archive_stats,
            outputs=[archive_stats]
        )

        save_continue_btn.click(
            fn=lambda a, p, n: save_to_archive(a, p, n, "music"),
            inputs=[continue_output, continue_prompt, continue_save_name],
            outputs=[continue_status, archive_list]
        ).then(
            fn=get_archive_stats,
            outputs=[archive_stats]
        )

        # Archive management
        def update_archive_display(type_filter, search, favs):
            items = refresh_archive_list(type_filter, search, favs)
            if items:
                choices = [(label, path) for path, label in items]
                return gr.update(choices=choices, value=None)
            return gr.update(choices=[], value=None)

        refresh_archive_btn.click(
            fn=update_archive_display,
            inputs=[archive_type_filter, archive_search, archive_favorites],
            outputs=[archive_list]
        ).then(
            fn=get_archive_stats,
            outputs=[archive_stats]
        )

        archive_search.change(
            fn=update_archive_display,
            inputs=[archive_type_filter, archive_search, archive_favorites],
            outputs=[archive_list]
        )

        archive_type_filter.change(
            fn=update_archive_display,
            inputs=[archive_type_filter, archive_search, archive_favorites],
            outputs=[archive_list]
        )

        archive_favorites.change(
            fn=update_archive_display,
            inputs=[archive_type_filter, archive_search, archive_favorites],
            outputs=[archive_list]
        )

        archive_list.change(
            fn=lambda x: x,
            inputs=[archive_list],
            outputs=[archive_player]
        )

        archive_delete_btn.click(
            fn=lambda path, t: delete_from_archive(path, t),
            inputs=[archive_list, archive_type_filter],
            outputs=[archive_status, archive_list]
        ).then(
            fn=get_archive_stats,
            outputs=[archive_stats]
        )

        # Load archive on tab change
        tabs.select(
            fn=lambda: update_archive_display(None, "", False),
            outputs=[archive_list]
        )

    return app


# Main entry point
if __name__ == "__main__":
    import sys

    # Force unbuffered output for real-time logging
    sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

    def log(msg):
        print(msg)
        sys.stdout.flush()

    log("=" * 60)
    log("MusicGen Studio - VERBOSE MODE")
    log("=" * 60)
    log("")
    log("All output will be logged in real-time.")
    log("Press Ctrl+C to stop the server at any time.")
    log("")

    # System info
    log("-" * 40)
    log("SYSTEM INFO")
    log("-" * 40)
    import torch
    log(f"Python: {sys.version}")
    log(f"PyTorch: {torch.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"CUDA version: {torch.version.cuda}")
        log(f"CUDA device count: {torch.cuda.device_count()}")

    log("")
    log("-" * 40)
    log("GPU STATUS")
    log("-" * 40)
    gpu_info = GPUMonitor.get_gpu_info()
    if gpu_info["available"]:
        log(f"[OK] GPU: {gpu_info['name']}")
        log(f"     Total VRAM: {gpu_info['total_gb']:.2f} GB")
        log(f"     Used VRAM: {gpu_info['used_gb']:.2f} GB")
        log(f"     Free VRAM: {gpu_info['free_gb']:.2f} GB")
    else:
        log("[WARN] No GPU detected - running on CPU (will be very slow)")

    log("")
    log("-" * 40)
    log("STARTING SERVER")
    log("-" * 40)
    log("Creating Gradio app...")

    try:
        app = create_app()
        log("Gradio app created successfully")
        log("")
        log("Launching server on http://127.0.0.1:7860")
        log("Opening browser...")
        log("")
        log("=" * 60)
        log("SERVER RUNNING - Watch logs below for GPU activity")
        log("=" * 60)
        log("")

        app.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            inbrowser=True,
            show_error=True,
        )
    except Exception as e:
        log(f"[ERROR] Failed to start server: {e}")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
