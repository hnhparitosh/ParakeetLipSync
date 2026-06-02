import os
from pathlib import Path
from typing import Optional

import dearpygui.dearpygui as dpg
import numpy as np
from PIL import Image

from parakeet_lipsync.audio_player import AudioPlayer
from parakeet_lipsync.models import RecognitionResult
from parakeet_lipsync.recognizer import PhonemeRecognizer


class ParakeetApp:
    """Main application class for Parakeet Lipsync."""

    def __init__(self):
        self.audio_player = AudioPlayer()
        self.backend = "allosaurus"      # "allosaurus" | "custom" (selected in UI)
        self._recognizers: dict = {}     # lazily created, cached per backend

        self.current_file: Optional[str] = None
        self.lipsync_result: Optional[RecognitionResult] = None
        self.fps: int = 24

        # Waveform data
        self.waveform_x: list = []
        self.waveform_y: list = []
        self.cursor_position: float = 0.0
        self._play_to_target: Optional[float] = None  # Target for "play to cursor"

        # Zoom state
        self._zoom_level: int = 1  # 1 = fit all, 2 = 2x zoom, 4 = 4x zoom, etc.
        self._view_start: float = 0.0  # Start of visible range in seconds

        # Mouth shape textures
        self._mouth_textures: dict[str, int] = {}
        self._mouth_shapes_dir = Path(__file__).parent.parent.parent / "resources" / "mouthShapes"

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
        self._load_mouth_textures()
        self._setup_ui()
        self._setup_theme()

        dpg.create_viewport(title="Parakeet Lipsync", width=1000, height=700)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        dpg.start_dearpygui()
        dpg.destroy_context()

    def _load_mouth_textures(self):
        """Load mouth shape images as textures."""
        mouth_shapes = ["AI", "E", "FV", "L", "MBP", "O", "U", "WQ", "etc", "rest", "N"]

        with dpg.texture_registry(show=False):
            for shape in mouth_shapes:
                image_path = self._mouth_shapes_dir / f"{shape}.jpg"
                if image_path.exists():
                    # Load image with PIL
                    img = Image.open(image_path).convert("RGBA")
                    width, height = img.size

                    # Convert to flat list of floats (0-1 range)
                    img_data = np.array(img).astype(np.float32) / 255.0
                    img_data = img_data.flatten().tolist()

                    # Create texture
                    texture_id = dpg.add_static_texture(
                        width=width,
                        height=height,
                        default_value=img_data,
                        tag=f"texture_{shape}"
                    )
                    self._mouth_textures[shape] = texture_id

        # Use 'rest' as fallback for missing shapes
        if "rest" in self._mouth_textures:
            for shape in mouth_shapes:
                if shape not in self._mouth_textures:
                    self._mouth_textures[shape] = self._mouth_textures["rest"]

    def _setup_theme(self):
        """Set up application theme."""
        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 10)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 6)
        dpg.bind_theme(global_theme)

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

        # Save file dialogs
        with dpg.file_dialog(
                directory_selector=False,
                show=False,
                callback=self._on_save_text,
                tag="save_text_dialog",
                width=600,
                height=400,
                default_filename="lipsync_output.txt"
        ):
            dpg.add_file_extension(".txt", color=(255, 255, 0, 255))

        with dpg.file_dialog(
                directory_selector=False,
                show=False,
                callback=self._on_save_moho,
                tag="save_moho_dialog",
                width=600,
                height=400,
                default_filename="lipsync_output.dat"
        ):
            dpg.add_file_extension(".dat", color=(255, 128, 0, 255))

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
                        callback=lambda: dpg.show_item("save_text_dialog"),
                        tag="save_menu_item",
                        enabled=False
                    )
                    dpg.add_menu_item(
                        label="Export Moho Timesheet",
                        callback=lambda: dpg.show_item("save_moho_dialog"),
                        tag="export_menu_item",
                        enabled=False
                    )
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
                    default_value="Allosaurus",
                    width=120,
                    tag="backend_combo",
                    callback=self._on_backend_changed,
                )
                dpg.add_spacer(width=20)
                dpg.add_text("No audio loaded. Press Ctrl+O to open.", tag=self.file_label_tag)

            dpg.add_spacer(height=10)

            # Waveform plot
            with dpg.plot(
                    tag=self.waveform_plot_tag,
                    height=150,
                    width=-1,
                    no_menus=True,
                    no_box_select=True,
            ):
                # X axis
                dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag="waveform_x_axis", no_tick_marks=False)

                # Y axis - locked
                dpg.add_plot_axis(
                    dpg.mvYAxis, label="", tag="waveform_y_axis",
                    no_tick_labels=True,
                    lock_min=True,
                    lock_max=True
                )
                dpg.set_axis_limits("waveform_y_axis", -1.1, 1.1)

                # Placeholder waveform
                dpg.add_line_series(
                    [0], [0],
                    parent="waveform_y_axis",
                    tag=self.waveform_series_tag
                )
                # Cursor line
                dpg.add_vline_series(
                    [0],
                    parent="waveform_y_axis",
                    tag=self.cursor_line_tag
                )

            # Set up plot click handler for seeking (left click)
            with dpg.item_handler_registry(tag="plot_handler"):
                dpg.add_item_clicked_handler(button=dpg.mvMouseButton_Left, callback=self._on_waveform_click)
            dpg.bind_item_handler_registry(self.waveform_plot_tag, "plot_handler")

            # Horizontal scroll slider (for panning when zoomed)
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
                # Text area (takes most of the width)
                dpg.add_input_text(
                    tag=self.output_text_tag,
                    multiline=True,
                    readonly=True,
                    width=-200,
                    height=-1,
                    default_value="Load an audio file and click 'Process Audio' to generate lipsync data."
                )

                # Mouth shape display panel
                with dpg.child_window(width=-1, height=-1, border=True, tag="mouth_shape_panel"):
                    dpg.add_text("Mouth Shape", color=(150, 150, 150))
                    dpg.add_separator()
                    dpg.add_spacer(height=10)
                    # Mouth shape image
                    if "rest" in self._mouth_textures:
                        dpg.add_image(
                            self._mouth_textures["rest"],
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
        except Exception as e:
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

    def _update_time_display(self, position: Optional[float] = None):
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
            dpg.set_value(self.output_text_tag, result.to_string())
            dpg.configure_item(self.process_btn_tag, enabled=True, label="Process Audio")
            dpg.configure_item("save_menu_item", enabled=True)
            dpg.configure_item("export_menu_item", enabled=True)
            print(f"Processing complete. Found {len(result)} phoneme steps.")

        def on_error(error: Exception):
            dpg.set_value(self.output_text_tag, f"Error: {error}")
            dpg.configure_item(self.process_btn_tag, enabled=True, label="Process Audio")
            print(f"Processing error: {error}")

        def run(name: str, fallback: bool):
            try:
                recognizer = self._get_recognizer(name)
            except Exception as e:  # e.g. custom backend not importable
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

    def _on_save_text(self, sender, app_data):
        """Save lipsync output as text file."""
        if app_data and "file_path_name" in app_data and self.lipsync_result:
            file_path = app_data["file_path_name"]
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(self.lipsync_result.to_string())
                print(f"Saved to: {file_path}")
            except Exception as e:
                print(f"Error saving file: {e}")

    def _on_save_moho(self, sender, app_data):
        """Export lipsync data as Moho timesheet."""
        if app_data and "file_path_name" in app_data and self.lipsync_result:
            file_path = app_data["file_path_name"]
            try:
                moho_data = self.lipsync_result.export_as_moho_timesheet(self.fps)
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(moho_data)
                print(f"Exported to: {file_path}")
            except Exception as e:
                print(f"Error exporting file: {e}")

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
            dpg.show_item("save_text_dialog")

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
            self._set_mouth_shape_image(step.mouth_shape)
            dpg.set_value("mouth_shape_name", step.mouth_shape)
            dpg.set_value("mouth_shape_time", f"{step.start_time:.2f}s - {step.end_time:.2f}s")
        else:
            self._set_mouth_shape_image("rest")
            dpg.set_value("mouth_shape_name", "rest")
            dpg.set_value("mouth_shape_time", "")

    def _set_mouth_shape_image(self, shape: str) -> None:
        """Set the mouth shape image to the given shape."""
        if shape in self._mouth_textures:
            texture_id = self._mouth_textures[shape]
        elif "rest" in self._mouth_textures:
            texture_id = self._mouth_textures["rest"]
        else:
            return

        # Update the image texture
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
