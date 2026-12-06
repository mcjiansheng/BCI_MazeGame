"""EEG data sources for LK-Mini, OpenBCI GUI LSL, replay and tests.

Hardware-specific packages are imported lazily. This lets preprocessing,
training and automated tests run on machines without BrainFlow or pylsl.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Sequence

import numpy as np

from bci_maze.stopping import defer_stop

from .timing import StreamTimingGuard


LEGACY_CHANNEL_NAMES = ("FC3", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")
DEFAULT_CHANNEL_NAMES = LEGACY_CHANNEL_NAMES + (
    "Fz", "FC1", "FCz", "FC2", "C5", "C6", "CP1", "CP2",
)
DEFAULT_CHANNEL_INDICES = tuple(range(len(DEFAULT_CHANNEL_NAMES)))
CHANNEL_CODES = "12345678QWERTYUI"
RATE_COMMANDS = {250: "~6", 500: "~5", 1000: "~4"}
GAIN_CODES = {1: 0, 2: 1, 4: 2, 6: 3, 8: 4, 12: 5, 24: 6}
# Capture continuity tolerance for jittery LSL sender stamps.
LSL_MAX_GAP_SECONDS = 0.1
# A package-counter jump on a live stream opens a new segment. This many jumps
# inside the window indicate a corrupted session and request a rebuild.
SEQUENCE_GAP_LIMIT = 3
SEQUENCE_GAP_WINDOW_SECONDS = 10.0


def _lsl_max_sample_gap(value: float) -> float:
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError("LSL max_sample_gap must be finite and positive")
    return float(value)


def _validate_channel_selection(
    channel_indices: Sequence[int], channel_names: Sequence[str]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    indices = tuple(int(value) for value in channel_indices)
    names = tuple(str(value) for value in channel_names)
    if not indices or len(indices) != len(names):
        raise ValueError("channel_indices and channel_names must be non-empty and equal length")
    if len(set(indices)) != len(indices) or any(index < 0 for index in indices):
        raise ValueError("channel_indices must be unique non-negative integers")
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError("channel_names must be unique non-empty strings")
    return indices, names


@dataclass(frozen=True)
class EEGChunk:
    """EEG in microvolts, shaped channels x samples, with optional raw transport stamps."""

    data: np.ndarray
    monotonic_timestamps: np.ndarray
    received_timestamps: np.ndarray | None = None
    segment_id: int = 0

    def __post_init__(self) -> None:
        data = np.asarray(self.data, dtype=np.float64)
        timestamps = np.asarray(self.monotonic_timestamps, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError("EEG data must be channels x samples")
        if timestamps.ndim != 1 or timestamps.size != data.shape[1]:
            raise ValueError("One timestamp is required per EEG sample")
        if not isinstance(self.segment_id, (int, np.integer)) or self.segment_id < 0:
            raise ValueError("segment_id must be a non-negative integer")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "monotonic_timestamps", timestamps)
        if self.received_timestamps is not None:
            received = np.asarray(self.received_timestamps, dtype=np.float64)
            if received.shape != timestamps.shape:
                raise ValueError("One raw transport timestamp is required per EEG sample")
            object.__setattr__(self, "received_timestamps", received)


class _SourceAlreadyStarted(RuntimeError):
    """A rejected second start does not transfer ownership of the active session."""


class EEGSource(ABC):
    """Common interface used by device check, collection and online inference."""

    sample_rate: int
    channel_names: tuple[str, ...]
    segment_id: int = 0
    # Sources opt in when they validate external timing or generate it themselves.
    validates_timing = False

    @property
    def recovering(self) -> bool:
        return False

    @property
    def connection_state(self) -> str:
        return "streaming"

    @property
    def recovery_stats(self) -> dict:
        return {}

    @property
    def recovery_events(self) -> list[dict]:
        return []

    @abstractmethod
    def start(self) -> None:
        """Open the source and start streaming."""

    @abstractmethod
    def read(self, timeout: float = 0.25) -> EEGChunk:
        """Return newly available data or an empty chunk."""

    @abstractmethod
    def stop(self) -> None:
        """Stop streaming and release all resources."""

    def __enter__(self) -> "EEGSource":
        try:
            self.start()
            return self
        except _SourceAlreadyStarted:
            raise
        except BaseException:
            try:
                self.stop()
            except BaseException:
                pass  # Keep the startup error.
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.stop()

    @property
    def exhausted(self) -> bool:
        """Whether a finite source has no more samples to return."""
        return False


def build_channel_command(
    channel_index: int,
    gain: int = 24,
    *,
    power_down: bool = False,
    bias: bool = True,
    srb2: bool = True,
    srb1: bool = False,
) -> str:
    """Build the Cyton+Daisy channel command documented by LK-Mini."""

    if not 0 <= channel_index < 16:
        raise ValueError("channel_index must be between 0 and 15")
    if gain not in GAIN_CODES:
        raise ValueError(f"Unsupported gain {gain}; choose from {tuple(GAIN_CODES)}")
    code = CHANNEL_CODES[channel_index]
    parameters = (
        f"{int(power_down)}{GAIN_CODES[gain]}0"
        f"{int(bias)}{int(srb2)}{int(srb1)}"
    )
    return f"x{code}{parameters}X"


def build_all_channel_commands(active_channels: Sequence[int], gain: int = 24) -> str:
    active = set(active_channels)
    if any(channel < 0 or channel >= 16 for channel in active):
        raise ValueError("active channel indices must be between 0 and 15")
    return "".join(
        build_channel_command(channel, gain, power_down=channel not in active)
        for channel in range(16)
    )


def build_impedance_command(channel_index: int, p_input: bool = True, n_input: bool = False) -> str:
    if not 0 <= channel_index < 16:
        raise ValueError("channel_index must be between 0 and 15")
    return f"z{CHANNEL_CODES[channel_index]}{int(p_input)}{int(n_input)}Z"


class EEGTransportError(RuntimeError):
    """An interrupted transport or device sequence requires a new session."""


def _config_integer(value, name: str) -> int:
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer") from error
    if isinstance(value, (bool, np.bool_)) or (not isinstance(value, str) and value != integer):
        raise ValueError(f"{name} must be an integer")
    return integer


def _brainflow_config(
    *,
    ip_address: str = "192.168.4.1",
    ip_port: int = 12345,
    sample_rate: int = 250,
    channel_indices: Sequence[int] = DEFAULT_CHANNEL_INDICES,
    channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
    gain: int = 24,
    timeout: int = 5,
) -> dict:
    rate = _config_integer(sample_rate, "sample rate")
    if isinstance(sample_rate, str) or rate not in RATE_COMMANDS:
        raise ValueError(f"Unsupported sample rate: {sample_rate}")
    indices, names = _validate_channel_selection(channel_indices, channel_names)
    if any(index >= 16 for index in indices):
        raise ValueError("LK-Mini channel indices must be between 0 and 15")
    port = _config_integer(ip_port, "ip_port")
    if not 1 <= port <= 65535:
        raise ValueError("ip_port must be between 1 and 65535")
    configured_gain = _config_integer(gain, "gain")
    if configured_gain not in GAIN_CODES:
        raise ValueError(f"Unsupported gain {gain}; choose from {tuple(GAIN_CODES)}")
    device_timeout = _config_integer(timeout, "timeout")
    if device_timeout <= 0:
        raise ValueError("timeout must be positive")
    return dict(ip_address=ip_address, ip_port=port, sample_rate=rate,
                channel_indices=indices, channel_names=names, gain=configured_gain, timeout=device_timeout)


class BrainFlowSource(EEGSource):
    """Direct BrainFlow connection to LK-Mini as a Cyton+Daisy Wi-Fi board."""

    validates_timing = True

    def __init__(self, **session_parameters):
        self.__dict__.update(_brainflow_config(**session_parameters))
        self._board = None
        self._brainflow_eeg_channels: list[int] = []
        self._timestamp_channel: int | None = None
        self._package_channel: int | None = None
        self._previous_package: int | None = None
        self._sample_position = 0
        self._sample_origin: float | None = None
        self._pending_chunks: deque[EEGChunk] = deque()
        self._sequence_gap_times: deque[float] = deque(maxlen=SEQUENCE_GAP_LIMIT)
        self.sequence_gaps = 0

    def start(self) -> None:
        if self._board is not None:
            raise _SourceAlreadyStarted("BrainFlow session is already started")
        try:
            from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
        except ImportError as exception:
            raise RuntimeError("BrainFlow is not installed; run pip install brainflow") from exception

        params = BrainFlowInputParams()
        params.ip_address = self.ip_address
        params.ip_port = self.ip_port
        params.timeout = self.timeout
        board_id = BoardIds.CYTON_DAISY_WIFI_BOARD.value
        board = BoardShim(board_id, params)
        prepared_here = False
        try:
            with defer_stop():
                board.prepare_session()
                prepared_here = True
            board.config_board(RATE_COMMANDS[self.sample_rate])
            time.sleep(0.25)
            board.config_board(build_all_channel_commands(self.channel_indices, self.gain))
            time.sleep(0.25)
            eeg_channels = list(BoardShim.get_eeg_channels(board_id))
            timestamp_channel = int(BoardShim.get_timestamp_channel(board_id))
            package_channel = int(BoardShim.get_package_num_channel(board_id))
            if max(self.channel_indices) >= len(eeg_channels):
                raise RuntimeError(
                    f"BrainFlow reports {len(eeg_channels)} EEG channels, "
                    f"but channel {max(self.channel_indices) + 1} was requested"
                )
            board.start_stream(45000)
            board.get_board_data()
            self._brainflow_eeg_channels = eeg_channels
            self._timestamp_channel = timestamp_channel
            self._package_channel = package_channel
            self._previous_package = None
            self._sample_position = 0
            self._sample_origin = None
            self._pending_chunks.clear()
            self._sequence_gap_times.clear()
            self.segment_id = 0
            self.sequence_gaps = 0
            self._board = board
        except BaseException:
            # Cleanup must not replace the original initialization exception.
            try:
                with defer_stop():
                    self._board = None
                    if prepared_here and board.is_prepared():
                        board.release_session()
            except BaseException:
                pass
            raise

    def read(self, timeout: float = 0.25) -> EEGChunk:
        if self._board is None:
            raise RuntimeError("Source has not been started")
        if self._pending_chunks:
            return self._next_pending()
        deadline = time.monotonic() + timeout
        while True:
            board_data = self._board.get_board_data()
            if board_data.shape[1]:
                self._queue_board_data(board_data)
                return self._next_pending()
            if time.monotonic() >= deadline:
                return EEGChunk(
                    np.empty((len(self.channel_names), 0)), np.empty(0, dtype=np.float64),
                    segment_id=self.segment_id,
                )
            time.sleep(0.005)

    def _next_pending(self) -> EEGChunk:
        chunk = self._pending_chunks.popleft()
        self.segment_id = chunk.segment_id
        return chunk

    def _queue_board_data(self, board_data: np.ndarray) -> None:
        rows = [self._brainflow_eeg_channels[index] for index in self.channel_indices]
        # BrainFlow 5.22.2 tracks configured channel gains and returns microvolts.
        data = np.asarray(board_data[rows, :], dtype=np.float64)
        received = np.asarray(board_data[self._timestamp_channel, :], dtype=np.float64)
        packages = np.asarray(board_data[self._package_channel, :])
        if (not np.isfinite(packages).all() or np.any(packages != np.floor(packages))
                or np.any((packages < 0) | (packages > 255))):
            raise EEGTransportError("Invalid LK-Mini package counters")
        packages = packages.astype(np.int64)
        has_previous = self._previous_package is not None
        sequence = np.r_[self._previous_package, packages] if has_previous else packages
        # Index of the first sample after each counter jump.
        jumps = set((np.flatnonzero(np.diff(sequence) % 256 != 1) + (not has_previous)).tolist())
        self._previous_package = int(packages[-1])
        now = time.monotonic()
        total = data.shape[1]
        segment = self.segment_id
        bounds = sorted(jumps | {0, total})
        for start, stop in zip(bounds, bounds[1:]):
            if start in jumps:
                # The stream continues after lost samples: keep the session and
                # restart the sample clock, so no window spans the missing data.
                self._sequence_gap_times.append(now)
                self.sequence_gaps += 1
                if (len(self._sequence_gap_times) == SEQUENCE_GAP_LIMIT
                        and now - self._sequence_gap_times[0] <= SEQUENCE_GAP_WINDOW_SECONDS):
                    raise EEGTransportError(
                        "LK-Mini package discontinuity repeated: a new session is required"
                    )
                segment += 1
                previous_end = self._sample_origin + (self._sample_position - 1) / self.sample_rate
                self._sample_origin = max(
                    now - (total - start - 1) / self.sample_rate, previous_end + 1 / self.sample_rate
                )
                self._sample_position = 0
            # Wi-Fi timestamps describe burst reception, not ADC sampling.
            if self._sample_origin is None:
                self._sample_origin = now - (total - 1) / self.sample_rate
            timestamps = self._sample_origin + (
                self._sample_position + np.arange(stop - start)
            ) / self.sample_rate
            self._sample_position += stop - start
            self._pending_chunks.append(
                EEGChunk(data[:, start:stop], timestamps, received[start:stop], segment)
            )

    @defer_stop()
    def stop(self) -> None:
        board, self._board = self._board, None
        self._timestamp_channel = None
        self._pending_chunks.clear()
        if board is None:
            return
        try:
            board.stop_stream()
        except Exception:
            pass
        finally:
            try:
                if board.is_prepared():
                    board.release_session()
            except Exception:
                pass


class LSLSource(EEGSource):
    """Subscribe to an OpenBCI GUI LSL time-series stream."""

    validates_timing = True

    def __init__(
        self,
        *,
        stream_type: str = "EEG",
        stream_name: str | None = None,
        sample_rate: int = 250,
        channel_indices: Sequence[int] = DEFAULT_CHANNEL_INDICES,
        channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
        resolve_timeout: float = 10.0,
        max_sample_gap: float = LSL_MAX_GAP_SECONDS,
    ):
        indices, names = _validate_channel_selection(channel_indices, channel_names)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if resolve_timeout <= 0:
            raise ValueError("resolve_timeout must be positive")
        self.stream_type = stream_type
        self.stream_name = stream_name
        self.sample_rate = int(sample_rate)
        self.channel_indices = indices
        self.channel_names = names
        self.resolve_timeout = float(resolve_timeout)
        self.max_sample_gap = _lsl_max_sample_gap(max_sample_gap)
        self._inlet = None
        self._pending_chunks: deque[EEGChunk] = deque()

    def start(self) -> None:
        if self._inlet is not None:
            raise _SourceAlreadyStarted("LSL source is already started")
        try:
            from pylsl import StreamInlet, local_clock, resolve_byprop
        except ImportError as exception:
            raise RuntimeError("pylsl is not installed; run pip install pylsl") from exception

        property_name = "name" if self.stream_name else "type"
        property_value = self.stream_name or self.stream_type
        streams = resolve_byprop(property_name, property_value, timeout=self.resolve_timeout)
        if not streams:
            raise RuntimeError(f"No LSL stream found with {property_name}={property_value!r}")
        inlet = StreamInlet(streams[0], max_buflen=30, recover=True)
        info = inlet.info(timeout=2.0)
        nominal_rate = int(round(info.nominal_srate())) if info.nominal_srate() else self.sample_rate
        if nominal_rate != self.sample_rate:
            raise RuntimeError(
                f"LSL stream is {nominal_rate} Hz but --sample-rate is {self.sample_rate} Hz"
            )
        if max(self.channel_indices) >= info.channel_count():
            raise RuntimeError(
                f"LSL stream has {info.channel_count()} channels, "
                f"but channel {max(self.channel_indices) + 1} was requested"
            )
        correction = inlet.time_correction(timeout=2.0)
        before = time.monotonic()
        lsl_now = local_clock()
        local_midpoint = (before + time.monotonic()) / 2
        self._clock_offset = local_midpoint - lsl_now + correction
        if not np.isfinite(self._clock_offset):
            raise RuntimeError("LSL clock synchronization returned a non-finite offset")
        # Keep one offset for the session so correction updates cannot reorder samples.
        self._timing = StreamTimingGuard()
        self.segment_id = 0
        self._inlet = inlet

    def read(self, timeout: float = 0.25) -> EEGChunk:
        if self._inlet is None:
            raise RuntimeError("Source has not been started")
        if not self._pending_chunks:
            samples, lsl_timestamps = self._inlet.pull_chunk(timeout=timeout)
            if not samples:
                return EEGChunk(np.empty((len(self.channel_names), 0)), np.empty(0),
                                segment_id=self.segment_id)
            data = np.asarray(samples, dtype=np.float64).T[list(self.channel_indices), :]
            raw = np.asarray(lsl_timestamps, dtype=np.float64)
            if raw.shape != (data.shape[1],):
                raise ValueError("One LSL timestamp is required per EEG sample")
            timestamps = raw + self._clock_offset
            has_previous = self._timing.previous is not None
            intervals = self._timing.check(timestamps)
            boundaries = np.flatnonzero(intervals > self.max_sample_gap) + (not has_previous)
            ends = [0, *boundaries.tolist(), timestamps.size]
            for index, (start, stop) in enumerate(zip(ends, ends[1:])):
                if start < stop:
                    self._pending_chunks.append(EEGChunk(
                        data[:, start:stop], timestamps[start:stop], raw[start:stop],
                        self.segment_id + index,
                    ))
        chunk = self._pending_chunks.popleft()
        self.segment_id = chunk.segment_id
        return chunk

    @defer_stop()
    def stop(self) -> None:
        self._inlet = None
        self._pending_chunks.clear()


class ReplaySource(EEGSource):
    """Replay a recorded NPZ through the same online code path."""

    validates_timing = True

    def __init__(self, path: str | Path, *, realtime: bool = True, chunk_samples: int = 25,
                 selected_channels: Sequence[str] | None = None):
        self.path = Path(path)
        self.realtime = realtime
        self.selected_channels = tuple(selected_channels) if selected_channels is not None else None
        self.chunk_samples = int(chunk_samples)
        if self.chunk_samples <= 0:
            raise ValueError("chunk_samples must be positive")
        self.sample_rate = 0
        self.channel_names = ()
        self._data: np.ndarray | None = None
        self._recorded_timestamps: np.ndarray | None = None
        self._timing: StreamTimingGuard | None = None
        self._segment_ids: np.ndarray | None = None
        self._position = 0
        self._stream_start = 0.0
        self._waiting_for_segment = False

    def start(self) -> None:
        with np.load(self.path, allow_pickle=False) as loaded:
            key = "continuous" if "continuous" in loaded.files else "data"
            data = np.asarray(loaded[key], dtype=np.float64)
            sample_rate = int(np.asarray(loaded["sample_rate"]).item())
            channel_names = tuple(str(value) for value in loaded["channel_names"].tolist())
            recorded_timestamps = (
                np.asarray(loaded["timestamps"], dtype=np.float64)
                if "timestamps" in loaded.files else None
            )
            segment_ids = np.asarray(loaded["segment_ids"]) if "segment_ids" in loaded.files else None
            lsl_max_gap = None
            if recorded_timestamps is not None and "metadata_json" in loaded.files:
                try:
                    metadata = json.loads(loaded["metadata_json"].item())
                except (ValueError, TypeError):
                    # Legacy files can carry optional metadata unrelated to timing.
                    metadata = None
                if isinstance(metadata, dict):
                    configuration = metadata.get("configuration")
                    if isinstance(configuration, dict) and configuration.get("backend") == "lsl":
                        lsl_max_gap = _lsl_max_sample_gap(
                            configuration.get("lsl_max_sample_gap_seconds", LSL_MAX_GAP_SECONDS)
                        )
        if data.ndim != 2 or data.shape[0] != len(channel_names):
            raise ValueError("Replay data must be channels x samples with matching names")
        if sample_rate <= 0 or not channel_names or len(set(channel_names)) != len(channel_names):
            raise ValueError("Replay metadata must contain a positive rate and unique channels")
        if self.selected_channels is not None:
            missing = [name for name in self.selected_channels if name not in channel_names]
            if missing:
                raise ValueError(f"Replay does not contain requested channels: {', '.join(missing)}")
            data = data[[channel_names.index(name) for name in self.selected_channels]]
            channel_names = self.selected_channels
        if recorded_timestamps is not None and recorded_timestamps.shape != (data.shape[1],):
            raise ValueError("Replay timestamps must match the recorded samples")
        if segment_ids is not None and (
            segment_ids.shape != (data.shape[1],) or not np.issubdtype(segment_ids.dtype, np.integer)
            or np.any(segment_ids < 0) or np.any(np.diff(segment_ids.astype(np.int64)) < 0)
        ):
            raise ValueError("Replay segment_ids must be non-negative increasing integers, one per sample")
        self._data = data
        self._segment_ids = segment_ids
        self.segment_id = int(segment_ids[0]) if segment_ids is not None and segment_ids.size else 0
        self._recorded_timestamps = recorded_timestamps
        self._timing = (
            StreamTimingGuard(None if lsl_max_gap is not None else sample_rate, max_gap=lsl_max_gap)
            if recorded_timestamps is not None else None
        )
        self.sample_rate = sample_rate
        self.channel_names = channel_names
        self._position = 0
        self._stream_start = time.monotonic()
        self._waiting_for_segment = False

    def read(self, timeout: float = 0.25) -> EEGChunk:
        if self._data is None:
            raise RuntimeError("Source has not been started")
        if self._position >= self._data.shape[1]:
            time.sleep(min(timeout, 0.02))
            return EEGChunk(np.empty((len(self.channel_names), 0)), np.empty(0), segment_id=self.segment_id)
        start = self._position
        stop = min(start + self.chunk_samples, self._data.shape[1])
        segment = self.segment_id
        if self._segment_ids is not None:
            segment = int(self._segment_ids[start])
            boundaries = np.flatnonzero(self._segment_ids[start:stop] != segment)
            if boundaries.size:
                stop = start + int(boundaries[0])
        if self._recorded_timestamps is not None:
            timestamps = self._stream_start + (
                self._recorded_timestamps[start:stop] - self._recorded_timestamps[0]
            )
        else:
            timestamps = self._stream_start + np.arange(start, stop, dtype=np.float64) / self.sample_rate
        if self.realtime:
            emit_at = float(timestamps[-1])
            if not np.isfinite(emit_at):
                raise ValueError("Replay timestamps must be finite")
            delay = emit_at - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, timeout))
                if time.monotonic() < emit_at:
                    self._waiting_for_segment = segment != self.segment_id
                    return EEGChunk(np.empty((len(self.channel_names), 0)), np.empty(0), segment_id=self.segment_id)
        if self._timing is not None:
            if segment != self.segment_id:
                self._timing.previous = None
            self._timing.check(timestamps)
        self._position = stop
        self.segment_id = segment
        self._waiting_for_segment = False
        return EEGChunk(self._data[:, start:stop], timestamps, segment_id=segment)

    def stop(self) -> None:
        self._data = None
        self._recorded_timestamps = None
        self._segment_ids = None
        self._waiting_for_segment = False

    @property
    def recovering(self) -> bool:
        return self._waiting_for_segment

    @property
    def exhausted(self) -> bool:
        return self._data is not None and self._position >= self._data.shape[1]


class SyntheticSource(EEGSource):
    """Deterministic EEG-like source for UI development without a participant."""

    validates_timing = True

    def __init__(
        self,
        *,
        sample_rate: int = 250,
        channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
        chunk_samples: int = 25,
        realtime: bool = True,
        seed: int = 42,
    ):
        self.sample_rate = int(sample_rate)
        self.channel_names = tuple(channel_names)
        self.chunk_samples = int(chunk_samples)
        if self.sample_rate <= 0 or self.chunk_samples <= 0:
            raise ValueError("sample_rate and chunk_samples must be positive")
        if not self.channel_names or len(set(self.channel_names)) != len(self.channel_names):
            raise ValueError("channel_names must be non-empty and unique")
        self.realtime = realtime
        self._rng = np.random.default_rng(seed)
        self._sample_index = 0
        self._next_emit = 0.0
        self._running = False
        self._stream_start = 0.0

    def start(self) -> None:
        self._sample_index = 0
        self._next_emit = time.monotonic()
        self._stream_start = self._next_emit
        self._running = True

    def read(self, timeout: float = 0.25) -> EEGChunk:
        if not self._running:
            raise RuntimeError("Source has not been started")
        if self.realtime:
            delay = self._next_emit - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, timeout))
                if time.monotonic() < self._next_emit:
                    return EEGChunk(np.empty((len(self.channel_names), 0)), np.empty(0))
        start = self._sample_index
        indices = start + np.arange(self.chunk_samples)
        seconds = indices / self.sample_rate
        data = []
        for channel in range(len(self.channel_names)):
            mu = (8.0 + channel * 0.35) * np.sin(2 * np.pi * (10.0 + 0.2 * channel) * seconds)
            beta = 2.5 * np.sin(2 * np.pi * 20.0 * seconds + channel * 0.3)
            drift = 5.0 * np.sin(2 * np.pi * 0.2 * seconds)
            noise = self._rng.normal(0.0, 3.0, self.chunk_samples)
            data.append(mu + beta + drift + noise)
        self._sample_index += self.chunk_samples
        self._next_emit = time.monotonic() + self.chunk_samples / self.sample_rate
        array = np.asarray(data, dtype=np.float64)
        timestamps = self._stream_start + indices.astype(np.float64) / self.sample_rate
        return EEGChunk(array, timestamps)

    def stop(self) -> None:
        self._running = False


def create_source(
    backend: str,
    *,
    sample_rate: int = 250,
    channel_indices: Sequence[int] = DEFAULT_CHANNEL_INDICES,
    channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
    ip_address: str = "192.168.4.1",
    ip_port: int = 12345,
    gain: int = 24,
    lsl_name: str | None = None,
    replay_path: str | Path | None = None,
    replay_channel_names: Sequence[str] | None = None,
    realtime: bool = True,
    auto_reconnect: bool = True,
    connect_timeout: float = 12.0,
    no_data_timeout: float = 3.0,
    max_retries: int = 0,
    retry_delay: float = 0.5,
    max_retry_delay: float = 3.0,
    shutdown_timeout: float = 4.0,
    device_timeout: int = 5,
) -> EEGSource:
    normalized = backend.lower()
    if normalized == "brainflow":
        session_parameters = dict(
            ip_address=ip_address,
            ip_port=ip_port,
            sample_rate=sample_rate,
            channel_indices=channel_indices,
            channel_names=channel_names,
            gain=gain,
            timeout=device_timeout,
        )
        if not auto_reconnect:
            return BrainFlowSource(**session_parameters)
        from .recovery import RecoveringBrainFlowSource
        return RecoveringBrainFlowSource(
            session_parameters=session_parameters,
            connect_timeout=connect_timeout,
            no_data_timeout=no_data_timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            max_retry_delay=max_retry_delay,
            shutdown_timeout=shutdown_timeout,
        )
    if normalized == "lsl":
        return LSLSource(
            stream_name=lsl_name,
            sample_rate=sample_rate,
            channel_indices=channel_indices,
            channel_names=channel_names,
        )
    if normalized == "replay":
        if replay_path is None:
            raise ValueError("replay backend requires replay_path")
        return ReplaySource(replay_path, realtime=realtime, selected_channels=replay_channel_names)
    if normalized == "synthetic":
        return SyntheticSource(
            sample_rate=sample_rate,
            channel_names=channel_names,
            realtime=realtime,
        )
    raise ValueError(f"Unknown EEG backend: {backend}")
