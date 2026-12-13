import os
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np
from PIL import Image

from parakeet_lipsync.audio_player import AudioPlayer
from parakeet_lipsync.exporters import (
    EXPORT_FORMATS,
    IMAGE_EXPORT,
    export_as,
    export_papagayo_images,
    export_text,
)
from parakeet_lipsync.models import RecognitionResult
from parakeet_lipsync.recognizer import PhonemeRecognizer
from parakeet_lipsync.shape_sets import (
    SHAPE_SET_LABELS,
    default_shape_set,
    get_shape_set,
)


class ParakeetApp:
    """Main application class for Parakeet Lipsync."""

    def __init__(self):
        self.audio_player = AudioPlayer()
        self.backend = "custom"          # "allosaurus" | "custom" (selected in UI)
        self._recognizers: dict = {}     # lazily created, cached per backend

        self.current_file: str | None = None
        self.lipsync_result: RecognitionResult | None = None
        self.fps: int = 24

        # Waveform data
        self.waveform_x: list = []
        self.waveform_y: list = []
        self.cursor_position: float = 0.0
        self._play_to_target: float | None = None  # Target for "play to cursor"

        # Zoom state
        self._zoom_level: int = 1  # 1 = fit all, 2 = 2x zoom, 4 = 4x zoom, etc.
        self._view_start: float = 0.0  # Start of visible range in seconds

        # Mouth shape textures, lazy-loaded per target set.
        self._mouth_textures: dict[str, dict[str, int]] = {}
        self._mouth_shapes_dir = Path(__file__).parent.parent.parent / "resources" / "mouthShapes"
        self._mouth_sets_dir = Path(__file__).parent.parent.parent / "resources" / "mouthSets"
        self.shape_set_key = default_shape_set().key
        self.export_format = "text"
        self.rhubarb_extended = "GHX"
        self._shape_label_to_key = {v: k for k, v in SHAPE_SET_LABELS.items()}
        self._format_label_to_key = {v[0]: k for k, v in EXPORT_FORMATS.items()}
        self._export_item_tags: list[str] = []
        self._texture_registry_tag = "mouth_texture_registry"

        # UI element tags
        self.file_label_tag = "file_label"
        self.waveform_plot_tag = "waveform_plot"
        self.waveform_series_tag = "waveform_series"
        self.cursor_line_tag = "cursor_line"
        self.output_text_tag = "output_text"
        self.fps_input_tag = "fps_input"
        self.process_btn_tag = "process_btn"
        self.play_btn_tag = "play_btn"

        # Set up audio player callbacks
        self.audio_player.set_position_callback(self._on_position_update)
        self.audio_player.set_finished_callback(self._on_playback_finished)

    def _get_recognizer(self, name: str):
        """Lazily create and cache the recognizer for a backend.

        ``name`` "custom" -> WhisperCTCRecognizer, else Allosaurus. Importing the
        custom backend may raise (missing 'model' extra); the caller handles the
        fallback to Allosaurus.
        """
        if name not in self._recognizers:
            if name == "custom":
                from parakeet_lipsync.whisper_recognizer import WhisperCTCRecognizer
                self._recognizers[name] = WhisperCTCRecognizer()
            else:
                self._recognizers[name] = PhonemeRecognizer()
        return self._recognizers[name]

    def run(self):
        """Run the application."""
        dpg.create_context()
        with dpg.texture_registry(show=False, tag=self._texture_registry_tag):
            pass
        self._ensure_mouth_textures(self.shape_set_key)
        self._setup_ui()
        self._setup_theme()

        dpg.create_viewport(title="Parakeet Lipsync", width=1000, height=700)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        dpg.start_dearpygui()
        dpg.destroy_context()

    def _setup_theme(self):
        """Set up the stock application theme."""
        with dpg.theme() as global_theme, dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 10)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 6)
        dpg.bind_theme(global_theme)

    def _ensure_mouth_textures(self, set_key: str) -> None:
        """Load (once) the mouth images for a target shape set.

        Missing target images fall back to the canonical Preston image for that
        viseme, then to ``rest``. This lets a set ship only the shapes it needs.
        """
        if set_key in self._mouth_textures:
            return
        shape_set = get_shape_set(set_key)
        reverse = shape_set.reverse_map()
        textures: dict[str, int] = {}
        for shape in shape_set.shapes:
            image_path = shape_set.image_dir / f"{shape}{shape_set.image_ext}"
            if not image_path.exists():
                fallback = reverse.get(shape, "rest")
                image_path = self._mouth_shapes_dir / f"{fallback}.jpg"
            if not image_path.exists():
                image_path = self._mouth_shapes_dir / "rest.jpg"
            if not image_path.exists():
                continue
            img = Image.open(image_path).convert("RGBA")
            width, height = img.size
            img_data = (np.array(img).astype(np.float32) / 255.0).flatten().tolist()
            textures[shape] = dpg.add_static_texture(
                width=width,
                height=height,
                default_value=img_data,
                tag=f"mouth_{set_key}_{shape}",
                parent=self._texture_registry_tag,
            )
        if "rest" not in textures and textures:
            textures["rest"] = next(iter(textures.values()))
        self._mouth_textures[set_key] = textures

    def _setup_ui(self):
        """Set up the user interface."""
        # File dialog for opening audio
        with dpg.file_dialog(
                directory_selector=False,
                show=False,
                callback=self._on_file_selected,
                tag="file_dialog",
                width=600,
                height=400
        ):
            dpg.add_file_extension(".wav", color=(0, 255, 0, 255))
            dpg.add_file_extension(".mp3", color=(0, 255, 255, 255))
            dpg.add_file_extension(".*")

        # Generic export dialog (extension suggestions include every text target)
        with dpg.file_dialog(
                directory_selector=False,
                show=False,
                callback=self._on_save_export,
                tag="save_export_dialog",
                width=600,
                height=400,
                default_filename="lipsync_output.txt"
        ):
            for ext in sorted({ext for _, ext in EXPORT_FORMATS.values() if ext}):
                dpg.add_file_extension(ext, color=(255, 215, 0, 255))
            dpg.add_file_extension(".*")

        # Papagayo image-sequence target writes into a directory.
        with dpg.file_dialog(
                directory_selector=True,
                show=False,
                callback=self._on_export_images_dir,
                tag="export_images_dialog",
                width=600,
                height=400,
        ):
            dpg.add_file_extension(".*")

        # Register keyboard shortcuts
        with dpg.handler_registry():
            dpg.add_key_press_handler(dpg.mvKey_O, callback=self._shortcut_open)
            dpg.add_key_press_handler(dpg.mvKey_S, callback=self._shortcut_save)
            dpg.add_key_press_handler(dpg.mvKey_Spacebar, callback=self._shortcut_play_pause)
            dpg.add_key_press_handler(dpg.mvKey_Add, callback=self._shortcut_zoom_in)
            dpg.add_key_press_handler(dpg.mvKey_Subtract, callback=self._shortcut_zoom_out)
            dpg.add_key_press_handler(dpg.mvKey_0, callback=self._shortcut_zoom_fit)

        # Main window
        with dpg.window(tag="main_window"):
            # Menu bar
            with dpg.menu_bar():
                with dpg.menu(label="File"):
                    dpg.add_menu_item(
                        label="Open Audio (Ctrl+O)",
                        callback=lambda: dpg.show_item("file_dialog")
                    )
                    dpg.add_separator()
                    dpg.add_menu_item(
                        label="Save Output (Ctrl+S)",
                        callback=self._open_export_dialog,
                        tag="save_menu_item",
                        enabled=False
                    )
                    with dpg.menu(label="Export"):
                        for key, (label, _ext) in EXPORT_FORMATS.items():
                            tag = f"export_item_{key}"
                            dpg.add_menu_item(
                                label=label,
                                callback=self._export_menu_item,
                                user_data=key,
                                tag=tag,
                                enabled=False,
                            )
                            self._export_item_tags.append(tag)
                        dpg.add_separator()
                        dpg.add_menu_item(
                            label=IMAGE_EXPORT[0],
                            callback=self._export_images_menu,
                            tag="export_images_item",
                            enabled=False,
                        )
                        self._export_item_tags.append("export_images_item")
                    dpg.add_separator()
                    dpg.add_menu_item(label="Exit", callback=lambda: dpg.stop_dearpygui())

                with dpg.menu(label="Help"):
                    dpg.add_menu_item(label="About", callback=self._show_about)

            # Top controls row
            with dpg.group(horizontal=True):
                dpg.add_text("FPS:")
                dpg.add_input_int(
                    tag=self.fps_input_tag,
                    default_value=24,
                    min_value=12,
                    max_value=60,
                    width=80,
                    callback=self._on_fps_changed
                )
                dpg.add_spacer(width=20)
                dpg.add_text("Model:")
                dpg.add_combo(
                    ("Allosaurus", "Custom"),
                    default_value="Custom",
                    width=120,
                    tag="backend_combo",
                    callback=self._on_backend_changed,
                )
                dpg.add_spacer(width=20)
                dpg.add_text("No audio loaded. Press Ctrl+O to open.", tag=self.file_label_tag)

            # Shape / export controls
            with dpg.group(horizontal=True):
                dpg.add_text("Shapes:")
                dpg.add_combo(
                    tuple(SHAPE_SET_LABELS.values()),
                    default_value=SHAPE_SET_LABELS[self.shape_set_key],
                    width=160,
                    tag="shape_set_combo",
                    callback=self._on_shape_set_changed,
                )
                dpg.add_spacer(width=20)
                dpg.add_text("Format:")
                dpg.add_combo(
                    tuple(label for label, _ext in EXPORT_FORMATS.values()),
                    default_value=EXPORT_FORMATS["text"][0],
                    width=208,
                    tag="export_format_combo",
                    callback=self._on_export_format_changed,
                )
                dpg.add_spacer(width=20)
                dpg.add_text("Rhubarb:")
                dpg.add_combo(
                    ("GHX", "GH", "GX", "HX", "G", "H", "X", "none"),
                    default_value=self.rhubarb_extended,
                    width=70,
                    tag="rhubarb_extended_combo",
                    callback=self._on_rhubarb_extended_changed,
                )

            dpg.add_spacer(height=10)

            # Waveform plot
            with dpg.plot(
                    tag=self.waveform_plot_tag,
                    height=150,
                    width=-1,
                    no_menus=True,
                    no_box_select=True,
            ):
                dpg.add_plot_axis(
                    dpg.mvXAxis,
                    label="Time (s)",
                    tag="waveform_x_axis",
                    no_tick_marks=False,
                )
                dpg.add_plot_axis(
                    dpg.mvYAxis,
                    label="",
                    tag="waveform_y_axis",
                    no_tick_labels=True,
                    lock_min=True,
                    lock_max=True,
                )
                dpg.set_axis_limits("waveform_y_axis", -1.1, 1.1)

                dpg.add_line_series(
                    [0], [0],
                    parent="waveform_y_axis",
                    tag=self.waveform_series_tag
                )
                dpg.add_vline_series(
                    [0],
                    parent="waveform_y_axis",
                    tag=self.cursor_line_tag
                )

            with dpg.item_handler_registry(tag="plot_handler"):
                dpg.add_item_clicked_handler(
                    button=dpg.mvMouseButton_Left,
                    callback=self._on_waveform_click,
                )
            dpg.bind_item_handler_registry(self.waveform_plot_tag, "plot_handler")

            dpg.add_slider_float(
                tag="waveform_scroll",
                default_value=0,
                min_value=0,
                max_value=1,
                width=-1,
                callback=self._on_scroll_changed,
                format="",
                enabled=False
            )

            # Zoom controls
            with dpg.group(horizontal=True):
                dpg.add_button(label="-", callback=self._on_zoom_out, width=30)
                dpg.add_text("Zoom:", color=(150, 150, 150))
                dpg.add_text("1x", tag="zoom_level_text")
                dpg.add_button(label="+", callback=self._on_zoom_in, width=30)
                dpg.add_spacer(width=10)
                dpg.add_button(label="Fit All (0)", callback=self._on_zoom_fit, width=80)
                dpg.add_spacer(width=20)
                dpg.add_text("Keys: +/- zoom, 0 fit  |  Click to seek  |  Drag slider to scroll", color=(120, 120, 120))

            dpg.add_spacer(height=10)

            # Playback controls
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Play",
                    tag=self.play_btn_tag,
                    callback=self._on_play_pause,
                    width=80,
                    enabled=False
                )
                dpg.add_button(
                    label="Stop",
                    callback=self._on_stop,
                    width=80,
                    enabled=False,
                    tag="stop_btn"
                )
                dpg.add_button(
                    label="Play to Cursor",
                    callback=self._on_play_to_cursor,
                    width=120,
                    enabled=False,
                    tag="play_to_btn"
                )
                dpg.add_button(
                    label="Play from Cursor",
                    callback=self._on_play_from_cursor,
                    width=120,
                    enabled=False,
                    tag="play_from_btn"
                )
                dpg.add_spacer(width=20)
                dpg.add_text("0:00.00 / 0:00.00", tag="time_display")

            dpg.add_spacer(height=10)

            # Process button
            dpg.add_button(
                label="Process Audio",
                tag=self.process_btn_tag,
                callback=self._on_process,
                width=-1,
                height=40,
                enabled=False
            )

            dpg.add_spacer(height=10)

            # Output section: text area on left, mouth shape on right
            dpg.add_text("Output:")
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    tag=self.output_text_tag,
                    multiline=True,
                    readonly=True,
                    width=-200,
                    height=-1,
                    default_value="Load an audio file and click 'Process Audio' to generate lipsync data."
                )

                with dpg.child_window(width=-1, height=-1, border=True, tag="mouth_shape_panel"):
                    dpg.add_text("Mouth Shape", color=(150, 150, 150))
                    dpg.add_separator()
                    dpg.add_spacer(height=10)
                    textures = self._mouth_textures.get(self.shape_set_key, {})
                    if "rest" in textures:
                        dpg.add_image(
                            textures["rest"],
                            tag="mouth_shape_image",
                            width=150,
                            height=150
                        )
                    dpg.add_spacer(height=5)
                    dpg.add_text(
                        "rest",
                        tag="mouth_shape_name",
                        color=(100, 200, 255)
                    )
                    dpg.add_text(
                        "Not processed",
                        tag="mouth_shape_time",
                        color=(150, 150, 150)
                    )

    def _on_file_selected(self, sender, app_data):
        """Handle file selection."""
        if app_data and "file_path_name" in app_data:
            file_path = app_data["file_path_name"]
            self._load_audio(file_path)

    def _load_audio(self, file_path: str):
        """Load audio file and update UI."""
        try:
            samples, sample_rate = self.audio_player.load(file_path)
            self.current_file = file_path
            self.cursor_position = 0.0

            # Clear previous lipsync data
            self.lipsync_result = None
            self._set_export_items_enabled(False)
            dpg.configure_item("save_menu_item", enabled=False)
            self._set_mouth_shape_image("rest")
            dpg.set_value("mouth_shape_name", "rest")
            dpg.set_value("mouth_shape_time", "Not processed")

            # Reset zoom
            self._zoom_level = 1
            self._view_start = 0.0
            dpg.set_value("zoom_level_text", "1x")
            dpg.configure_item("waveform_scroll", enabled=False)
            dpg.set_value("waveform_scroll", 0)

            # Update file label
            filename = os.path.basename(file_path)
            dpg.set_value(self.file_label_tag, f"Loaded: {filename}")

            # Generate waveform data (downsample for display)
            self._update_waveform(samples, sample_rate)

            # Enable controls
            dpg.configure_item(self.process_btn_tag, enabled=True)
            dpg.configure_item(self.play_btn_tag, enabled=True)
            dpg.configure_item("stop_btn", enabled=True)
            dpg.configure_item("play_to_btn", enabled=True)
            dpg.configure_item("play_from_btn", enabled=True)

            # Update time display
            self._update_time_display()

            print(f"Loaded: {file_path}")
        except Exception as e:  # noqa: BLE001 - surfaced to the UI
            print(f"Error loading audio: {e}")
            dpg.set_value(self.file_label_tag, f"Error loading file: {e}")

    def _update_waveform(self, samples: np.ndarray, sample_rate: int):
        """Update waveform display."""
        duration = len(samples) / sample_rate

        # Downsample for display (target ~2000 points)
        target_points = 2000
        step = max(1, len(samples) // target_points)

        # Use peak values for better visualization
        num_points = len(samples) // step
        self.waveform_x = []
        self.waveform_y = []

        for i in range(num_points):
            start_idx = i * step
            end_idx = min(start_idx + step, len(samples))
            segment = samples[start_idx:end_idx]

            t = (start_idx / sample_rate)
            peak = np.max(np.abs(segment)) if len(segment) > 0 else 0

            # Add positive and negative peaks for waveform shape
            self.waveform_x.extend([t, t])
            self.waveform_y.extend([-peak, peak])

        # Update plot
        dpg.set_value(self.waveform_series_tag, [self.waveform_x, self.waveform_y])
        dpg.set_axis_limits("waveform_x_axis", 0, duration)
        dpg.fit_axis_data("waveform_x_axis")

    def _on_waveform_click(self, sender, app_data):
        """Handle waveform click for seeking."""
        if self.audio_player.duration <= 0:
            return

        # Get mouse position relative to plot
        mouse_pos = dpg.get_plot_mouse_pos()
        if mouse_pos:
            click_time = mouse_pos[0]
            click_time = max(0, min(click_time, self.audio_player.duration))

            self.cursor_position = click_time
            self.audio_player.seek(click_time)
            self._update_cursor()
            self._update_time_display()

    def _update_cursor(self):
        """Update cursor position on waveform."""
        dpg.set_value(self.cursor_line_tag, [[self.cursor_position], []])

    def _update_time_display(self, position: float | None = None):
        """Update time display label."""
        current = position if position is not None else self.cursor_position
        total = self.audio_player.duration

        current_str = f"{int(current // 60)}:{current % 60:05.2f}"
        total_str = f"{int(total // 60)}:{total % 60:05.2f}"
        dpg.set_value("time_display", f"{current_str} / {total_str}")

    def _on_position_update(self, position: float):
        """Handle position update from audio player."""
        # Don't update cursor when in "play to" mode - show target instead
        if self._play_to_target is None:
            self.cursor_position = position
            self._update_cursor()
        self._update_time_display(position)
        self._update_mouth_shape_display(position)

    def _on_playback_finished(self):
        """Handle playback finished."""
        # If we were in "play to" mode, move cursor to the target position
        if self._play_to_target is not None:
            self.cursor_position = self._play_to_target
            self._update_cursor()
            self._play_to_target = None
        dpg.configure_item(self.play_btn_tag, label="Play")

    def _on_play_pause(self):
        """Toggle playback."""
        if self.audio_player.is_playing:
            self.audio_player.pause()
            self._play_to_target = None
            dpg.configure_item(self.play_btn_tag, label="Play")
        else:
            self.audio_player.play()
            dpg.configure_item(self.play_btn_tag, label="Pause")

    def _on_stop(self):
        """Stop playback and reset."""
        self.audio_player.stop()
        self.audio_player.current_position = 0
        self.cursor_position = 0.0
        self._play_to_target = None
        self._update_cursor()
        self._update_time_display()
        dpg.configure_item(self.play_btn_tag, label="Play")

    def _on_play_to_cursor(self):
        """Play from start to cursor position."""
        if self.cursor_position > 0:
            self._play_to_target = self.cursor_position  # Remember target
            self.audio_player.play_to(self.cursor_position)
            dpg.configure_item(self.play_btn_tag, label="Pause")

    def _on_play_from_cursor(self):
        """Play from cursor position to end."""
        self._play_to_target = None  # Clear any "play to" target
        self.audio_player.play_from(self.cursor_position)
        dpg.configure_item(self.play_btn_tag, label="Pause")

    def _on_zoom_in(self):
        """Zoom in on the waveform (show less time, more detail)."""
        if self.audio_player.duration <= 0:
            return

        # Max zoom: 16x
        if self._zoom_level >= 16:
            return

        self._zoom_level *= 2
        self._update_zoom_view()

    def _on_zoom_out(self):
        """Zoom out on the waveform (show more time, less detail)."""
        if self.audio_player.duration <= 0:
            return

        # Min zoom: 1x (fit all)
        if self._zoom_level <= 1:
            return

        self._zoom_level //= 2
        self._update_zoom_view()

    def _on_zoom_fit(self):
        """Fit the entire waveform in view."""
        if self.audio_player.duration <= 0:
            return

        self._zoom_level = 1
        self._view_start = 0.0
        self._update_zoom_view()

    def _on_scroll_changed(self, sender, app_data):
        """Handle scroll slider change."""
        if self.audio_player.duration <= 0 or self._zoom_level <= 1:
            return

        # Calculate view start based on scroll position
        view_duration = self.audio_player.duration / self._zoom_level
        max_start = self.audio_player.duration - view_duration
        self._view_start = app_data * max_start

        self._apply_zoom_limits()

    def _update_zoom_view(self):
        """Update the view based on current zoom level and scroll position."""
        if self.audio_player.duration <= 0:
            return

        duration = self.audio_player.duration
        view_duration = duration / self._zoom_level

        # Update zoom level text
        dpg.set_value("zoom_level_text", f"{self._zoom_level}x")

        # Enable/disable scroll slider based on zoom
        if self._zoom_level > 1:
            dpg.configure_item("waveform_scroll", enabled=True)
            # Update slider max based on zoom level
            max_start = duration - view_duration
            if max_start > 0:
                scroll_pos = self._view_start / max_start
                scroll_pos = max(0, min(1, scroll_pos))
                dpg.set_value("waveform_scroll", scroll_pos)
        else:
            dpg.configure_item("waveform_scroll", enabled=False)
            dpg.set_value("waveform_scroll", 0)
            self._view_start = 0.0

        # Clamp view_start
        max_start = max(0, duration - view_duration)
        self._view_start = max(0, min(self._view_start, max_start))

        self._apply_zoom_limits()

    def _apply_zoom_limits(self):
        """Apply the current zoom limits to the plot axis."""
        if self.audio_player.duration <= 0:
            return

        view_duration = self.audio_player.duration / self._zoom_level
        view_end = self._view_start + view_duration

        dpg.set_axis_limits("waveform_x_axis", self._view_start, view_end)

    def _on_fps_changed(self, sender, app_data):
        """Handle FPS change."""
        self.fps = app_data

    def _on_backend_changed(self, sender, app_data):
        """Handle model backend selection from the dropdown."""
        self.backend = "custom" if app_data == "Custom" else "allosaurus"
        print(f"Backend set to: {self.backend}")

    def _on_shape_set_changed(self, sender, app_data):
        key = self._shape_label_to_key.get(app_data)
        if not key:
            return
        self.shape_set_key = key
        self._ensure_mouth_textures(key)
        self._update_mouth_shape_display(self.cursor_position)
        if self.lipsync_result:
            dpg.set_value(
                self.output_text_tag,
                export_text(self.lipsync_result, get_shape_set(key)),
            )
        print(f"Shape set: {app_data}")

    def _on_export_format_changed(self, sender, app_data):
        self.export_format = self._format_label_to_key.get(app_data, "text")

    def _on_rhubarb_extended_changed(self, sender, app_data):
        self.rhubarb_extended = "" if app_data == "none" else app_data

    def _set_export_items_enabled(self, enabled: bool) -> None:
        for tag in self._export_item_tags:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, enabled=enabled)

    def _default_export_name(self, fmt: str) -> str:
        ext = EXPORT_FORMATS.get(fmt, ("", ".txt"))[1]
        stem = Path(self.current_file).stem if self.current_file else "lipsync_output"
        return f"{stem}{ext}"

    def _open_export_dialog(self, sender=None, app_data=None, user_data=None):
        if not self.lipsync_result:
            return
        if self.export_format == "papagayo_images":
            dpg.show_item("export_images_dialog")
            return
        fmt = self.export_format
        dpg.configure_item("save_export_dialog", default_filename=self._default_export_name(fmt))
        dpg.show_item("save_export_dialog")

    def _export_menu_item(self, sender, app_data, user_data):
        fmt = user_data
        if fmt not in EXPORT_FORMATS:
            return
        self.export_format = fmt
        dpg.set_value("export_format_combo", EXPORT_FORMATS[fmt][0])
        self._open_export_dialog()

    def _export_images_menu(self, sender, app_data, user_data=None):
        if not self.lipsync_result:
            return
        self.export_format = "papagayo_images"
        dpg.show_item("export_images_dialog")

    def _on_save_export(self, sender, app_data):
        """Write the currently selected export format."""
        if not app_data or "file_path_name" not in app_data or not self.lipsync_result:
            return
        fmt = self.export_format
        if fmt not in EXPORT_FORMATS:
            return
        file_path = Path(app_data["file_path_name"])
        ext = EXPORT_FORMATS[fmt][1]
        if ext and file_path.suffix.lower() != ext:
            file_path = file_path.with_suffix(ext)
        shape_set = get_shape_set(self.shape_set_key)
        sound_file = str(Path(self.current_file).resolve()) if self.current_file else ""
        try:
            text = export_as(
                fmt,
                self.lipsync_result,
                shape_set,
                sound_file=sound_file,
                fps=self.fps,
                rhubarb_extended=self.rhubarb_extended,
                name=file_path.stem,
            )
            file_path.write_text(text, encoding="utf-8")
            print(f"Exported {fmt} -> {file_path}")
        except Exception as e:  # noqa: BLE001 - surfaced to the UI
            print(f"Error exporting file: {e}")

    def _on_export_images_dir(self, sender, app_data):
        if not self.lipsync_result:
            return
        dir_path = app_data.get("file_path_name") or app_data.get("current_path")
        if not dir_path:
            return
        try:
            written = export_papagayo_images(
                self.lipsync_result,
                get_shape_set(self.shape_set_key),
                dir_path,
                self.fps,
            )
            print(f"Exported {len(written)} mouth images -> {dir_path}")
        except Exception as e:  # noqa: BLE001 - surfaced to the UI
            print(f"Error exporting images: {e}")

    def _on_process(self):
        """Process audio for phoneme recognition.

        Uses the backend chosen in the dropdown. When "Custom" is selected and the
        Whisper-CTC model fails (missing extra/checkpoint or a runtime error), it
        falls back to Allosaurus automatically.
        """
        if not self.current_file:
            return

        dpg.configure_item(self.process_btn_tag, enabled=False, label="Processing...")
        dpg.set_value(self.output_text_tag, "Processing audio... Please wait.")

        def on_complete(result: RecognitionResult):
            self.lipsync_result = result
            dpg.set_value(
                self.output_text_tag,
                export_text(result, get_shape_set(self.shape_set_key)),
            )
            dpg.configure_item(self.process_btn_tag, enabled=True, label="Process Audio")
            dpg.configure_item("save_menu_item", enabled=True)
            self._set_export_items_enabled(True)
            print(f"Processing complete. Found {len(result)} phoneme steps.")

        def on_error(error: Exception):
            dpg.set_value(self.output_text_tag, f"Error: {error}")
            dpg.configure_item(self.process_btn_tag, enabled=True, label="Process Audio")
            print(f"Processing error: {error}")

        def run(name: str, fallback: bool):
            try:
                recognizer = self._get_recognizer(name)
            except Exception as e:  # noqa: BLE001 - surfaced to the UI  # e.g. custom backend not importable
                handle_failure(e, fallback)
                return
            on_err = (lambda e: handle_failure(e, fallback=True)) if fallback else on_error
            recognizer.recognize_async(self.current_file, on_complete, on_err)

        def handle_failure(error: Exception, fallback: bool):
            if fallback:
                print(f"Custom model unavailable ({error}); falling back to Allosaurus.")
                dpg.set_value(
                    self.output_text_tag,
                    f"Custom model unavailable ({error}).\nFalling back to Allosaurus...",
                )
                run("allosaurus", fallback=False)
            else:
                on_error(error)

        run("custom", fallback=True) if self.backend == "custom" else run("allosaurus", fallback=False)

    def _is_ctrl_down(self) -> bool:
        """Check if either Ctrl key is pressed."""
        return dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)

    def _shortcut_open(self, sender, app_data):
        """Handle Ctrl+O shortcut."""
        if self._is_ctrl_down():
            dpg.show_item("file_dialog")

    def _shortcut_save(self, sender, app_data):
        """Handle Ctrl+S shortcut."""
        if self._is_ctrl_down() and self.lipsync_result:
            self._open_export_dialog()

    def _shortcut_play_pause(self, sender, app_data):
        """Handle Space shortcut for play/pause."""
        if self.current_file:
            self._on_play_pause()

    def _shortcut_zoom_in(self, sender, app_data):
        """Handle + shortcut for zoom in."""
        if self.current_file:
            self._on_zoom_in()

    def _shortcut_zoom_out(self, sender, app_data):
        """Handle - shortcut for zoom out."""
        if self.current_file:
            self._on_zoom_out()

    def _shortcut_zoom_fit(self, sender, app_data):
        """Handle 0 shortcut for fit all."""
        if self.current_file:
            self._on_zoom_fit()

    def _update_mouth_shape_display(self, position: float) -> None:
        """Update the mouth shape display widget."""
        if not self.lipsync_result or self.lipsync_result.is_empty:
            self._set_mouth_shape_image("rest")
            dpg.set_value("mouth_shape_name", "rest")
            dpg.set_value("mouth_shape_time", "Not processed")
            return

        step = self.lipsync_result.get_shape_at(position)
        if step:
            target = get_shape_set(self.shape_set_key).map(step.mouth_shape)
            self._set_mouth_shape_image(step.mouth_shape)
            label = target if target == step.mouth_shape else f"{target} ({step.mouth_shape})"
            dpg.set_value("mouth_shape_name", label)
            dpg.set_value("mouth_shape_time", f"{step.start_time:.2f}s - {step.end_time:.2f}s")
        else:
            self._set_mouth_shape_image("rest")
            dpg.set_value("mouth_shape_name", "rest")
            dpg.set_value("mouth_shape_time", "")

    def _set_mouth_shape_image(self, shape: str) -> None:
        """Set the mouth shape image to the current target set's shape."""
        shape_set = get_shape_set(self.shape_set_key)
        target = shape_set.map(shape)
        self._ensure_mouth_textures(self.shape_set_key)
        textures = self._mouth_textures.get(self.shape_set_key, {})
        texture_id = textures.get(target) or textures.get("rest")
        if texture_id is None:
            return
        if dpg.does_item_exist("mouth_shape_image"):
            dpg.configure_item("mouth_shape_image", texture_tag=texture_id)

    def _show_about(self):
        """Show about dialog."""
        with dpg.window(label="About", modal=True, width=300, height=150, no_resize=True):
            dpg.add_text("Parakeet Lipsync")
            dpg.add_text("Version 0.1.0")
            dpg.add_spacer(height=10)
            dpg.add_text("A lip-syncing application using")
            dpg.add_text("phoneme recognition with Allosaurus.")
            dpg.add_spacer(height=10)
            dpg.add_button(label="Close", callback=lambda s, a, u: dpg.delete_item(u), user_data=dpg.last_container())
