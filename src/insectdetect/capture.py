"""Capture detection-triggered images and save model/tracker metadata from OAK camera.

Source:   https://github.com/maxsitt/insect-detect
License:  GNU GPLv3 (https://choosealicense.com/licenses/gpl-3.0/)
Author:   Maximilian Sittinger (https://github.com/maxsitt)
Docs:     https://maxsitt.github.io/insect-detect-docs/

Usage:
    Run with 'uv run capture' from the insect-detect directory ('cd insect-detect').
    Configure settings via 'configs/config.yaml' (select active config in 'config_selector.yaml').

Recording Session Flow:
    1. Initialize power manager (Witty Pi 4 L3V7 or PiJuice Zero) if enabled.
    2. Check preconditions: disk space and battery charge must meet thresholds (else: shutdown).
    3. Create timestamped session directory and save config + OAK pipeline schema snapshots.
    4. Run OAK object detection + tracking pipeline on downscaled frames.
    5. Synchronize tracker output with high-resolution frames.
    6. Capture high-resolution frames on detection triggers and/or timelapse intervals.
    7. Save MJPEG-encoded frames and corresponding metadata (.csv) to session directory.
    8. Process captured images in real-time (crop bboxes, draw overlays) if enabled.
    9. Archive data and optionally upload to cloud storage if enabled.

Stop Conditions:
    - Configured recording session duration exceeded.
    - External shutdown trigger (e.g. button press).
    - Free disk space drops below threshold.
    - OAK chip temperature exceeds threshold.
    - Battery charge level drops below threshold more than twice.
    - OAK connection lost and not recovered within the reconnect timeout.

Recording Duration:
    Automatically adjusted based on current battery charge level (high/medium/low).
    Falls back to default duration if power management is disabled.
"""

import csv
import json
import logging
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import depthai as dai
import psutil
from gpiozero import LED

from insectdetect.config import AppConfig, load_config_selector, load_config_yaml, sanitize_config
from insectdetect.constants import (
    ARCHIVE_PATH,
    CONFIGS_PATH,
    DATA_PATH,
    FOCUS_CORRECTION_MAX_INTERVAL,
    HOSTNAME,
    IMAGE_DRAIN_TIMEOUT,
    LOGS_PATH,
    OAK_RECONNECT_TIMEOUT,
)
from insectdetect.data import archive_data, upload_data
from insectdetect.focus import FocusController, load_manual_focus
from insectdetect.metrics import configure_logger, save_metrics, save_session_info
from insectdetect.oak import (
    create_pipeline,
    deletterbox_bbox,
    get_chip_temp,
    send_camctrl,
    stop_pipeline,
)
from insectdetect.postprocess import process_images
from insectdetect.power import PowerManagerState, init_power_manager

# Initialize logger for this module
logger = logging.getLogger(__name__)


@dataclass
class RecordingContext:
    """Context object holding all state and resources for a single recording session."""
    session_path: Path
    metadata_path: Path
    timelapse_path: Path
    session_id: int
    session_dur: float
    pwr: PowerManagerState
    pipeline: dai.Pipeline
    q_sync: dai.MessageQueue
    q_syslog: dai.MessageQueue
    q_camctrl: dai.InputQueue
    frame_size: tuple[int, int]
    nn_input_size: tuple[int, int]
    sensor_roi: tuple[int, int, int, int]
    labels: list[str]
    focus: FocusController


@dataclass
class RecordingResult:
    """Final system state and stop reason flags at the end of a recording session."""
    session_start: datetime | None = None
    session_end: datetime | None = None
    disk_free: int = 0
    chargelevel: int | str | None = None
    temp_oak: int = 0
    stopped_by_shutdown: bool = False
    stopped_by_disk: bool = False
    stopped_by_temp: bool = False
    stopped_by_charge: bool = False
    stopped_by_pipeline: bool = False


def _start_led(config: AppConfig) -> LED | None:
    """Initialize and start LED to indicate recording session is running.

    Retries initialization for up to 2 seconds to allow for GPIO availability
    delays at startup. Returns None if LED is disabled or initialization fails.

    Args:
        config: AppConfig containing all configuration settings.

    Returns:
        Active LED instance if successfully initialized, None otherwise.
    """
    if not config.led.enabled:
        return None
    for _ in range(20):
        try:
            led = LED(config.led.gpio_pin)
            led.on()
            return led
        except Exception:
            time.sleep(0.1)
    logger.warning("Could not initialize LED on GPIO pin %s", config.led.gpio_pin)
    return None


def _check_preconditions(config: AppConfig, pwr: PowerManagerState, disk_free: int) -> None:
    """Shut down Raspberry Pi if disk space or battery charge is too low to start recording session.

    Args:
        config:    AppConfig containing all configuration settings.
        pwr:       PowerManagerState with charge level and threshold.
        disk_free: Current free disk space in MB.
    """
    if disk_free < config.storage.disk_min:
        logger.warning("Shut down without recording due to low disk space: %s MB", disk_free)
        subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)
        sys.exit(0)
    elif pwr.enabled:
        charge_too_low = (
            pwr.chargelevel_start == "NA"
            or (isinstance(pwr.chargelevel_start, int)
                and pwr.chargelevel_start < config.powermanager.charge_min)
        )
        if charge_too_low:
            logger.warning("Shut down without recording due to low charge level: %s%%",
                           pwr.chargelevel_start)
            subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)
            sys.exit(0)


def _get_session_dur(config: AppConfig, pwr: PowerManagerState) -> float:
    """Determine the recording session duration based on the current battery charge level.

    If power management is disabled or battery charge cannot be read,
    the configured default recording session duration is used.

    Charge level thresholds:
    - >= 70% or USB_C_IN: high duration
    - 50-69%:             medium duration
    - 30-49%:             low duration

    Args:
        config: AppConfig containing all configuration settings.
        pwr:    PowerManagerState with current charge level.

    Returns:
        Recording session duration in seconds.
    """
    if pwr.enabled:
        if pwr.chargelevel_start == "USB_C_IN" or (
            isinstance(pwr.chargelevel_start, int) and pwr.chargelevel_start >= 70
        ):
            return config.recording.duration.battery.high * 60
        if isinstance(pwr.chargelevel_start, int) and pwr.chargelevel_start >= 50:
            return config.recording.duration.battery.medium * 60
        if isinstance(pwr.chargelevel_start, int) and pwr.chargelevel_start >= 30:
            return config.recording.duration.battery.low * 60
    return config.recording.duration.default * 60


def _create_session_dir(data_path: Path) -> tuple[Path, Path, Path, int]:
    """Create timestamped directory for this recording session.

    The session ID is read from a persistent file and incremented on each run.

    Args:
        data_path: Root data directory where session folders are created.

    Returns:
        Tuple of (session_path, metadata_path, timelapse_path, session_id).
    """
    session_id_file = data_path / "last_session_id.txt"
    session_id = int(session_id_file.read_text(encoding="utf-8")) + 1 if session_id_file.exists() else 1
    session_id_file.write_text(str(session_id), encoding="utf-8")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # noqa: DTZ005
    session_path = data_path / timestamp[:10] / timestamp
    session_path.mkdir(parents=True, exist_ok=True)
    metadata_path = session_path / f"{timestamp}_metadata.csv"
    timelapse_path = session_path / "timelapse"
    timelapse_path.mkdir(exist_ok=True)

    logger.info("Recording session directory created: %s", session_path)
    return session_path, metadata_path, timelapse_path, session_id


def _save_config_snapshot(session_path: Path, config_active: str, config: AppConfig) -> None:
    """Save a sanitized JSON snapshot (passwords masked) of the active config.

    Args:
        session_path:  Recording session directory where the config snapshot is saved.
        config_active: Filename of the active config (e.g. 'config.yaml').
        config:        AppConfig containing all configuration settings.
    """
    config_snapshot_path = session_path / f"{session_path.name}_{Path(config_active).stem}.json"
    json.dump(sanitize_config(config), config_snapshot_path.open("w", encoding="utf-8"), indent=2)


def _save_pipeline_schema(session_path: Path, pipeline: dai.Pipeline) -> None:
    """Save a JSON snapshot of the OAK pipeline schema.

    Args:
        session_path: Recording session directory where the schema snapshot is saved.
        pipeline:     Fully built and started depthai Pipeline to serialize.
    """
    schema_path = session_path / f"{session_path.name}_pipeline_schema.json"
    json.dump(pipeline.serializeToJson(False), schema_path.open("w", encoding="utf-8"), indent=2)


def _start_metrics_thread(
    stop_event: threading.Event,
    interval: float,
    initial_delay: float,
    session_path: Path,
    device_id: str,
    session_id: int,
    q_syslog: dai.MessageQueue,
    get_power_info: Callable[[], dict[str, object]] | None
) -> threading.Thread:
    """Start a background thread that saves system metrics at a fixed interval.

    The thread waits for the initial delay before the first call, then calls
    save_metrics() repeatedly at the configured interval until stop_event is set.
    Uses stop_event.wait() instead of time.sleep() so the thread wakes up
    immediately when stop_event is set, avoiding shutdown delays.

    Args:
        stop_event:     Event that signals the thread to stop.
        interval:       Interval in seconds between save_metrics() calls.
        initial_delay:  Delay in seconds before the first save_metrics() call.
        session_path:   Recording session directory where the log file is written.
        device_id:      Camera trap ID (hostname).
        session_id:     Incrementing recording session counter.
        q_syslog:       depthai output queue for SystemInformation messages.
        get_power_info: Optional callable returning a dict of power metrics.

    Returns:
        Started daemon thread running the metrics saving loop.
    """
    def _metrics_loop() -> None:
        stop_event.wait(timeout=initial_delay)
        while not stop_event.is_set():
            save_metrics(session_path, device_id, session_id, q_syslog, get_power_info)
            stop_event.wait(timeout=interval)

    thread = threading.Thread(target=_metrics_loop, name="MetricsLogger", daemon=True)
    thread.start()
    return thread


def _save_encoded_frame(
    frame: dai.ImgFrame,
    session_path: Path,
    timelapse_path: Path,
    file_stem: str,
    trigger: Literal["detection", "timelapse"] = "detection"
) -> None:
    """Save MJPEG-encoded frame to .jpg file.

    Args:
        frame:          depthai.ImgFrame message (type: BITSTREAM).
        session_path:   Path to directory where detection-triggered frames are saved.
        timelapse_path: Path to directory where timelapse-triggered frames are saved.
        file_stem:      Filename stem (without extension) for the saved .jpg file.
        trigger:        Capture trigger type ('detection' or 'timelapse').
    """
    if trigger == "timelapse":
        img_path = timelapse_path / f"{file_stem}_timelapse.jpg"
    else:
        img_path = session_path / f"{file_stem}.jpg"
    with open(img_path, "wb", buffering=1024 * 1024) as jpg:
        frame.getData().tofile(jpg)


def _run_recording(
    ctx: RecordingContext,
    config: AppConfig,
    disk_free: int
) -> RecordingResult:
    """Run the main recording loop and return a RecordingResult with stop reason flags.

    Starts the OAK pipeline, optionally starts metrics logging and image processing
    threads, then runs the frame capture loop until a stop condition is met.
    Cleans up all resources and writes the session summary on exit.

    Args:
        ctx:       RecordingContext with all session state and resources.
        config:    AppConfig containing all configuration settings.
        disk_free: Initial free disk space in MB (measured before session start).

    Returns:
        RecordingResult with stop reason flags and final system state.
    """
    result = RecordingResult()
    result.session_start = datetime.now()  # noqa: DTZ005  fallback, reset once recording starts

    metrics_thread: threading.Thread | None = None
    metrics_stop = threading.Event()
    processing_thread: threading.Thread | None = None
    processing_stop = threading.Event()
    processing_abort = threading.Event()
    metadata_queue: queue.Queue[tuple[list[dict[str, object]], Future[None]]] | None = None

    save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FrameSaver")
    last_save_future: Future[None] | None = None

    def _log_save_result(fut: Future[None]) -> None:
        """Log any exception raised during frame save operations."""
        try:
            fut.result()
        except Exception:
            logger.exception("Failed to save frame")

    try:
        with open(ctx.metadata_path, "a", buffering=1, encoding="utf-8") as metadata_file:

            # Write header to metadata .csv file
            metadata_writer = csv.DictWriter(metadata_file, fieldnames=[
                "device_id", "session_id", "timestamp", "label", "confidence",
                "track_id", "track_status", "x_min", "y_min", "x_max", "y_max",
                "lens_position", "iso_sensitivity", "exposure_time", "filename"
            ])
            metadata_writer.writeheader()

            # Start optional system metrics logging thread
            if config.metrics.enabled:
                metrics_thread = _start_metrics_thread(
                    stop_event=metrics_stop,
                    interval=config.metrics.interval,
                    initial_delay=4.0,
                    session_path=ctx.session_path,
                    device_id=HOSTNAME,
                    session_id=ctx.session_id,
                    q_syslog=ctx.q_syslog,
                    get_power_info=ctx.pwr.get_power_info
                )

            # Start optional image post-processing thread
            if config.processing.crop.enabled or config.processing.overlay.enabled:
                metadata_queue = queue.Queue()
                processing_thread = threading.Thread(
                    target=process_images,
                    args=(metadata_queue, ctx.session_path, config, processing_stop, processing_abort),
                    name="ImageProcessor",
                    daemon=False
                )
                processing_thread.start()

            # Start OAK pipeline and save pipeline schema snapshot
            ctx.pipeline.start()
            _save_pipeline_schema(ctx.session_path, ctx.pipeline)

            # Ensure camera runs in continuous auto focus mode if manual focus is not enabled
            # Workaround to avoid focus issues if setAutoFocusRegion() was used in initial camera control
            if config.camera.focus.mode != "manual":
                af_ctrl = dai.CameraControl().setAutoFocusMode(dai.CameraControl.AutoFocusMode.CONTINUOUS_VIDEO)
                send_camctrl(ctx.q_camctrl, af_ctrl)

            # Give auto focus/exposure/whitebalance some time to stabilize
            time.sleep(2)

            # Anchor the focus and apply the temperature correction before recording starts
            if ctx.focus.enabled:
                focus_start = time.monotonic()
                ctx.focus.set_up_session(ctx.q_sync, ctx.q_camctrl, ctx.q_syslog)
                logger.info("Manual focus setup took %.1f s", time.monotonic() - focus_start)

            # Log recording session start with initial system state
            if ctx.pwr.enabled:
                logger.info(
                    "Recording session %s started | Duration: %s min | Free disk space: %s MB | Charge level: %s%%",
                    ctx.session_id, round(ctx.session_dur / 60), disk_free, ctx.pwr.chargelevel_start
                )
            else:
                logger.info(
                    "Recording session %s started | Duration: %s min | Free disk space: %s MB",
                    ctx.session_id, round(ctx.session_dur / 60), disk_free
                )

            # Initialize variables for capture/check events at start of recording session
            det_interval = config.recording.interval.detection
            tl_interval = config.recording.interval.timelapse
            filter_stale_tracklets = config.tracking.filter_stale_tracklets
            ae_region = config.detection.ae_region.enabled
            ae_region_active = False
            last_ae_time: float = 0.0
            disk_min = config.storage.disk_min
            disk_check = config.storage.disk_check
            temp_oak_max = config.oak.temp_max
            temp_oak_check = config.oak.temp_check
            focus_check = (min(temp_oak_check, FOCUS_CORRECTION_MAX_INTERVAL)
                           if ctx.focus.enabled else temp_oak_check)
            charge_min = config.powermanager.charge_min
            charge_check = config.powermanager.charge_check
            temp_initial = get_chip_temp(ctx.q_syslog)
            result.disk_free = disk_free
            result.temp_oak = round(temp_initial) if temp_initial is not None else 0
            result.chargelevel = ctx.pwr.chargelevel_start if ctx.pwr.enabled else None
            result.session_start = datetime.now()  # noqa: DTZ005
            start_time = time.monotonic()
            last_capture = start_time - tl_interval  # trigger first timelapse capture immediately
            next_capture = start_time + det_interval
            last_disk_check = start_time
            last_temp_oak_check = start_time
            last_focus_check = start_time
            last_charge_check = start_time
            chargelevels: list[int | str | None] = []
            last_det_snapshot: dict[int, tuple[float, float, float, float, float]] = {}
            pipeline_closed_since: float | None = None

            # Run recording session as long as all conditions are met
            while (
                time.monotonic() < start_time + ctx.session_dur
                and not ctx.pwr.external_shutdown.is_set()
                and result.disk_free > disk_min
                and result.temp_oak < temp_oak_max
                and len(chargelevels) < 3
            ):
                frame = track = None
                triggered_capture = timelapse_capture = track_active = False
                current_time = time.monotonic()

                if ctx.q_sync.isClosed():
                    # Wait for OAK reconnection if the queue was closed
                    if pipeline_closed_since is None:
                        pipeline_closed_since = current_time
                        logger.warning(
                            "OAK connection lost, waiting up to %s seconds for reconnection",
                            OAK_RECONNECT_TIMEOUT
                        )
                    elif current_time - pipeline_closed_since >= OAK_RECONNECT_TIMEOUT:
                        result.stopped_by_pipeline = True
                        break
                else:
                    pipeline_closed_since = None

                    # Determine whether to capture image based on current time and configured intervals
                    triggered_capture = current_time >= next_capture
                    timelapse_capture = current_time >= last_capture + tl_interval

                    if triggered_capture or timelapse_capture:
                        # Get latest synchronized frame and tracker output from OAK device
                        try:
                            group = cast(dai.MessageGroup | None, ctx.q_sync.tryGet())
                            if group is not None:
                                frame = cast(dai.ImgFrame | None, group["frames"])
                                track = cast(dai.Tracklets | None, group["tracks"])
                        except Exception:
                            logger.exception("Error getting synced frame/tracks from q_sync")

                if frame is not None:
                    timestamp = datetime.now()  # noqa: DTZ005
                    timestamp_iso = timestamp.isoformat()
                    timestamp_str = timestamp.strftime("%Y-%m-%d_%H-%M-%S-%f")
                    file_stem = f"{HOSTNAME}_{timestamp_str}"
                    lens_pos: int = frame.getLensPosition()
                    iso_sens: int = frame.getSensitivity()
                    exp_time: float = frame.getExposureTime().total_seconds() * 1000
                    frame_metadata: list[dict[str, object]] = []
                    save_future: Future[None] | None = None

                    if track is not None:
                        tracklet_id_max = -1
                        bbox_max: tuple[float, float, float, float] | None = None

                        for tracklet in track.tracklets:
                            # Only process active tracklets (not "LOST" or "REMOVED")
                            tracklet_status = tracklet.status.name
                            if tracklet_status in {"TRACKED", "NEW"}:
                                tracklet_id: int = tracklet.id
                                det = tracklet.srcImgDetection

                                if filter_stale_tracklets:
                                    det_snapshot = (det.xmin, det.ymin, det.xmax, det.ymax,
                                                    det.confidence)
                                    if last_det_snapshot.get(tracklet_id) == det_snapshot:
                                        continue  # srcImgDetection frozen, skip stale tracklet
                                    last_det_snapshot[tracklet_id] = det_snapshot

                                track_active = True
                                bbox_raw: tuple[float, float, float, float] = (
                                    max(0.0, min(1.0, det.xmin)),
                                    max(0.0, min(1.0, det.ymin)),
                                    max(0.0, min(1.0, det.xmax)),
                                    max(0.0, min(1.0, det.ymax))
                                )
                                # De-letterbox bbox from NN-normalized space to frame-normalized space
                                bbox = deletterbox_bbox(
                                    bbox_raw,
                                    ctx.frame_size[0], ctx.frame_size[1],
                                    ctx.nn_input_size[0], ctx.nn_input_size[1]
                                )

                                # Save metadata from camera and tracker + model output to .csv
                                metadata: dict[str, object] = {
                                    "device_id": HOSTNAME,
                                    "session_id": ctx.session_id,
                                    "timestamp": timestamp_iso,
                                    "label": ctx.labels[det.label],
                                    "confidence": round(det.confidence, 2),
                                    "track_id": tracklet_id,
                                    "track_status": tracklet_status,
                                    "x_min": round(bbox[0], 4),
                                    "y_min": round(bbox[1], 4),
                                    "x_max": round(bbox[2], 4),
                                    "y_max": round(bbox[3], 4),
                                    "lens_position": lens_pos,
                                    "iso_sensitivity": iso_sens,
                                    "exposure_time": round(exp_time, 2),
                                    "filename": f"{file_stem}.jpg"
                                }
                                metadata_writer.writerow(metadata)
                                frame_metadata.append(metadata)

                                # Track most recent active tracking ID and its bounding box
                                if tracklet_status == "TRACKED" and tracklet_id > tracklet_id_max:
                                    tracklet_id_max = tracklet_id
                                    bbox_max = bbox

                        if ae_region:
                            if bbox_max:
                                ae_time = time.monotonic()
                                if ae_time - last_ae_time >= 1.0:
                                    # Set AE region to bbox of most recent active tracking ID (capped to 1 Hz)
                                    # Map bbox (frame-normalized) to sensor-space coordinates
                                    roi_x, roi_y, roi_w, roi_h = ctx.sensor_roi
                                    rect_bbox: tuple[int, int, int, int] = (
                                        max(1, round(roi_x + bbox_max[0] * roi_w)),
                                        max(1, round(roi_y + bbox_max[1] * roi_h)),
                                        max(10, round((bbox_max[2] - bbox_max[0]) * roi_w)),
                                        max(10, round((bbox_max[3] - bbox_max[1]) * roi_h))
                                    )
                                    exp_ctrl = dai.CameraControl().setAutoExposureRegion(*rect_bbox)
                                    send_camctrl(ctx.q_camctrl, exp_ctrl)
                                    ae_region_active = True
                                    last_ae_time = ae_time
                            elif ae_region_active:
                                # Reset AE region to full visible FOV in sensor space if no active tracking ID
                                exp_ctrl = dai.CameraControl().setAutoExposureRegion(*ctx.sensor_roi)
                                send_camctrl(ctx.q_camctrl, exp_ctrl)
                                ae_region_active = False
                                last_ae_time = 0.0

                    if track_active or timelapse_capture:
                        # Save MJPEG-encoded frame to .jpg in a separate thread
                        trigger = "detection" if track_active else "timelapse"
                        save_future = save_executor.submit(
                            _save_encoded_frame,
                            frame, ctx.session_path, ctx.timelapse_path, file_stem, trigger
                        )
                        save_future.add_done_callback(_log_save_result)
                        last_save_future = save_future
                        last_capture = current_time
                        next_capture = current_time + det_interval

                    # Put latest frame metadata and save future in the queue for the image processing thread
                    if metadata_queue is not None and frame_metadata and save_future is not None:
                        metadata_queue.put_nowait((frame_metadata, save_future))

                # Update free disk space (MB) at configured interval
                if current_time >= last_disk_check + disk_check:
                    result.disk_free = round(psutil.disk_usage("/").free / 1048576)
                    last_disk_check = current_time

                # Update OAK chip temperature at configured interval
                if current_time >= last_focus_check + focus_check:
                    temp_now = get_chip_temp(ctx.q_syslog)
                    if current_time >= last_temp_oak_check + temp_oak_check:
                        result.temp_oak = round(temp_now) if temp_now is not None else result.temp_oak
                        last_temp_oak_check = current_time
                    # Apply manual focus correction based on current chip temperature if enabled
                    if ctx.focus.enabled:
                        ctx.focus.apply_correction(ctx.q_camctrl, temp_now)
                    last_focus_check = current_time

                # Update charge level at configured interval and add to list if below threshold
                if ctx.pwr.enabled and current_time >= last_charge_check + charge_check:
                    result.chargelevel = ctx.pwr.get_chargelevel()
                    charge_too_low = (
                        result.chargelevel == "NA"
                        or (isinstance(result.chargelevel, int)
                            and result.chargelevel < charge_min)
                    )
                    if charge_too_low:
                        chargelevels.append(result.chargelevel)
                    last_charge_check = current_time

                # Sleep briefly to avoid busy-waiting (max. 20 FPS)
                time.sleep(0.05)

            # Determine stop reason and log recording session end
            result.stopped_by_shutdown = ctx.pwr.external_shutdown.is_set()
            result.stopped_by_disk = result.disk_free < disk_min
            result.stopped_by_temp = result.temp_oak >= temp_oak_max
            result.stopped_by_charge = ctx.pwr.enabled and len(chargelevels) >= 3
            _log_recording_end(ctx, result)

    except KeyboardInterrupt:
        # Skip the graceful post-processing drain entirely on a manual Ctrl+C stop
        processing_abort.set()
        raise
    except Exception:
        logger.exception("Error during recording session %s", ctx.session_id)
    finally:
        result.session_end = datetime.now()  # noqa: DTZ005

        # Persist the working anchor and the session end, which gates the sweep of the next session
        if config.camera.focus.mode == "manual":
            ctx.focus.persist(session_end=result.session_end)

        # Stop background metrics logger and wait for thread to finish
        metrics_stop.set()
        if metrics_thread is not None:
            metrics_thread.join(timeout=5.0)
            if metrics_thread.is_alive():
                logger.warning("Metrics logger thread did not finish within 5 seconds")

        # Stop OAK pipeline and close device
        stop_pipeline(ctx.pipeline)

        # Wait (bounded) for the frame-save executor to finish pending writes, then shut it down
        if last_save_future is not None:
            try:
                last_save_future.result(timeout=5.0)
            except TimeoutError:
                logger.warning("Frame-save executor did not finish within 5 seconds")
            except Exception:
                pass  # already logged via the done_callback
        save_executor.shutdown(wait=False, cancel_futures=True)

        # Write recording session summary to .csv file
        save_session_info(
            DATA_PATH, ctx.session_path, HOSTNAME, ctx.session_id,
            result.session_start, result.session_end,
            ctx.pwr.chargelevel_start, result.chargelevel
        )

        # Remove timelapse directory if no frames were saved
        if ctx.timelapse_path.exists() and not next(ctx.timelapse_path.iterdir(), None):
            ctx.timelapse_path.rmdir()

        # Signal stop to image processing thread and wait for it to finish
        if processing_thread is not None:
            processing_stop.set()
            # Abort image processing on external shutdown (also skip the drain if it is running)
            drain_deadline = time.monotonic() + IMAGE_DRAIN_TIMEOUT + 5.0
            while processing_thread.is_alive() and time.monotonic() < drain_deadline:
                if ctx.pwr.external_shutdown.is_set():
                    processing_abort.set()
                processing_thread.join(timeout=0.5)
            if processing_thread.is_alive():
                logger.warning("Image processing thread did not stop within timeout")

    return result


def _log_recording_end(ctx: RecordingContext, result: RecordingResult) -> None:
    """Log a summary message at the end of the recording session.

    Logs a warning for each early-stop condition, or an info message with
    duration and final system state if the session completed normally.

    Args:
        ctx:    RecordingContext with session ID, duration and power management state.
        result: RecordingResult with stop reason flags and final system state.
    """
    if result.stopped_by_shutdown:
        logger.warning("Recording session %s stopped early by external trigger", ctx.session_id)
    elif result.stopped_by_disk:
        logger.warning("Recording session %s stopped early due to low disk space: %s MB",
                       ctx.session_id, result.disk_free)
    elif result.stopped_by_temp:
        logger.warning("Recording session %s stopped early due to high OAK chip temperature: %s °C",
                       ctx.session_id, result.temp_oak)
    elif result.stopped_by_charge:
        logger.warning("Recording session %s stopped early due to low charge level: %s%%",
                       ctx.session_id, result.chargelevel)
    elif result.stopped_by_pipeline:
        logger.warning("Recording session %s stopped early: OAK connection lost and not recovered "
                       "within %s seconds", ctx.session_id, OAK_RECONNECT_TIMEOUT)
    elif ctx.pwr.enabled:
        logger.info(
            "Recording session %s finished | Duration: %s min | Free disk space: %s MB | Charge level: %s%%",
            ctx.session_id, round(ctx.session_dur / 60), result.disk_free, result.chargelevel
        )
    else:
        logger.info(
            "Recording session %s finished | Duration: %s min | Free disk space: %s MB",
            ctx.session_id, round(ctx.session_dur / 60), result.disk_free
        )


def _archive_and_upload(
    ctx: RecordingContext,
    result: RecordingResult,
    config: AppConfig
) -> None:
    """Copy captured data to archive directory and optionally upload after recording session.

    Only the current recording session is archived and uploaded if not stopped
    early due to external trigger, low disk space, or low battery charge.
    An additional charge level check is performed before archiving to ensure
    sufficient battery remains (at least charge_min + 10%) when not on USB power.
    Archiving is always performed when upload is enabled (requires archived data).

    Args:
        ctx:    RecordingContext with data path, device ID and power management state.
        result: RecordingResult with stop reason flags and final system state.
        config: AppConfig containing all configuration settings.
    """
    if not (config.storage.archive.enabled or config.storage.upload.enabled):
        return

    if result.stopped_by_shutdown:
        logger.warning("Skipped archiving/uploading: recording session was stopped by external trigger")
        return
    if result.stopped_by_disk:
        logger.warning("Skipped archiving/uploading: recording session was stopped due to low disk space: %s MB",
                       result.disk_free)
        return
    if result.stopped_by_charge:
        logger.warning("Skipped archiving/uploading: recording session was stopped due to low charge level: %s%%",
                       result.chargelevel)
        return

    power_ok = not ctx.pwr.enabled or (
        result.chargelevel == "USB_C_IN"
        or (isinstance(result.chargelevel, int)
            and result.chargelevel > config.powermanager.charge_min + 10)
    )
    if not power_ok:
        logger.warning("Skipped archiving/uploading: charge level too low for safe archiving: %s%%",
                       result.chargelevel)
        return

    try:
        if archive_data(ctx.session_path, config.storage.archive.disk_low):
            logger.info("Archiving of data finished: %s", ARCHIVE_PATH)
        else:
            logger.error("Archiving of data finished with errors: %s", ARCHIVE_PATH)
        if config.storage.upload.enabled:
            if upload_data(ctx.session_path, config.storage.upload.remote,
                           config.storage.upload.content):
                logger.info("Uploading of data finished: %s", config.storage.upload.remote)
            else:
                logger.error("Uploading of data finished with errors - see rclone.log")
    except Exception:
        logger.exception("Error during archiving/uploading of data")


def main() -> None:
    """Run a recording session."""
    session_id: int | None = None

    # Create data and logs directories if they don't exist
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    LOGS_PATH.mkdir(parents=True, exist_ok=True)

    # Configure logging (write logs to file)
    configure_logger(Path(__file__).stem)
    logger.info("-------- Capture Logger initialized --------")

    # Load active configuration file
    config_selector = load_config_selector()
    config_active = config_selector.config_active
    config = load_config_yaml(CONFIGS_PATH / config_active)
    logger.info("Configuration '%s' loaded successfully", config_active)

    # Initialize power manager (Witty Pi 4 L3V7 or PiJuice Zero)
    pwr = PowerManagerState.disabled()
    if config.powermanager.enabled:
        try:
            pwr = init_power_manager(config.powermanager.model)
        except Exception:
            logger.exception("Error during initialization of power manager: power management disabled")

    # Shut down early if disk space or battery charge is too low to start recording session
    disk_free = round(psutil.disk_usage("/").free / 1048576)
    _check_preconditions(config, pwr, disk_free)

    # Determine recording session duration based on battery charge level (or use default)
    session_dur = _get_session_dur(config, pwr)

    # Turn on LED to indicate recording session is running
    led = _start_led(config)

    try:
        # Create timestamped session directory
        session_path, metadata_path, timelapse_path, session_id = _create_session_dir(DATA_PATH)

        # Save sanitized config snapshot
        _save_config_snapshot(session_path, config_active, config)

        # Initialize focus controller (load manual focus file if available)
        focus = FocusController(config, load_manual_focus())

        # Create OAK camera pipeline and get output queues
        (pipeline, q_sync, q_syslog, q_camctrl,
         frame_size, nn_input_size, sensor_roi, labels) = create_pipeline(
            config, stream=False, lens_pos=focus.applied_pos
        )

        # Bundle all session state into a single context object
        ctx = RecordingContext(
            session_path=session_path,
            metadata_path=metadata_path,
            timelapse_path=timelapse_path,
            session_id=session_id,
            session_dur=session_dur,
            pwr=pwr,
            pipeline=pipeline,
            q_sync=q_sync,
            q_syslog=q_syslog,
            q_camctrl=q_camctrl,
            frame_size=frame_size,
            nn_input_size=nn_input_size,
            sensor_roi=sensor_roi,
            labels=labels,
            focus=focus
        )

        # Start recording session
        result = _run_recording(ctx, config, disk_free)
        _archive_and_upload(ctx, result, config)

    except KeyboardInterrupt:
        logger.warning("Recording session %s stopped by Ctrl+C", session_id)
    except Exception:
        logger.exception("Error running recording session %s", session_id)
    finally:
        if led:
            led.off()

        # Optionally shut down Raspberry Pi after recording session
        if not pwr.external_shutdown.is_set() and config.recording.shutdown.enabled:
            subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)


if __name__ == "__main__":
    main()
