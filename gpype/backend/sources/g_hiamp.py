from __future__ import annotations

import functools
import time
from typing import Optional

import numpy as np

from ...common._private import channels, driver_usage
from ...common.constants import Constants
from .base import favourite
from .base.amplifier_source import (
    AmplifierSource,
    apply_channel_units,
    as_whole_number,
    channel_selection_of,
    channel_types_of,
    check_channel_types,
    driver_selection,
    opens_no_device,
    unopened_shape,
)

#: Default output port identifier
PORT_OUT = Constants.Defaults.PORT_OUT
#: Default input port identifier
PORT_IN = Constants.Defaults.PORT_IN


class GHIamp(AmplifierSource):
    """g.HIamp biosignal amplifier over USB, through the g.tec Device Service.

    Acquires as many channels as the amplifier has, up to 256, at rates
    from 256 Hz to 38.4 kHz. Beside them it can add a digital input that
    carries the 16 trigger lines in one channel; its sample counter takes
    the place of the first channel acquired rather than adding one. Like
    every amplifier node it stamps each block with the time it reached
    this computer, attests the device as genuine g.tec hardware, and
    offers OSCAR artifact removal (``enable_oscar``), a choice of
    channels (``channel_selection``) and channel types for electrodes
    that measure something other than EEG (``channel_types``).
    """

    #: See AmplifierSource.FAVOURITE_KIND.
    FAVOURITE_KIND = "GHIamp"

    # One channel appended after the device's own, carrying the
    # instant each block was first seen on this host.
    #
    # The stamp rides in band because it has to survive a Link. The
    # Sync at the end of this chain builds the master-timeline
    # relation from (position, instant) pairs, and under EDGE/SERVER
    # residency that Sync runs in the server process, where reading a
    # clock measures when the frame finished crossing the network
    # rather than when the amplifier delivered it. Sync consumes the
    # channel again, so nothing downstream sees a wider frame.
    #
    # Declared on the port and not in the configuration, unlike
    # Core-8's, and so is the digital input: a GDS configuration's
    # channel_count is the number handed to the driver, which is what
    # every document since 4.0.0 records under that key (D-CORE-67).
    NUM_TIMELINE_CHANNELS = 1

    class Configuration(AmplifierSource.Configuration):
        """Configuration class for g.HIamp amplifier parameters."""

        class Keys(AmplifierSource.Configuration.Keys):
            """Configuration key constants for the g.HIamp amplifier."""

            #: Configuration key for enabling the digital trigger input
            ENABLE_DI = "enable_di"
            #: Configuration key for enabling counter channel
            ENABLE_COUNTER = "enable_counter"

        class OptionalKeys(AmplifierSource.Configuration.OptionalKeys):
            """Configuration keys that may legitimately be absent."""

            #: The serial of the unit that opened, wherever one did. A
            #: process that opens no device -- a server, or a replay --
            #: keeps None, which means what it meant to the author: the
            #: unit opened last time, or the only one.
            SERIAL = "serial"

    def __init__(
        self,
        serial: str = None,
        sampling_rate: float = None,
        channel_selection: Optional[list] = None,
        frame_size: int = None,
        enable_di: bool = None,
        enable_counter: bool = None,
        enable_oscar: bool = False,
        edge_id: Optional[str] = None,
        channel_types: Optional[dict] = None,
        channel_count: int = None,
        **kwargs,
    ):
        """Initialize g.HIamp amplifier interface.

        Args:
            serial: Device serial number. If None, the unit opened last
                time where it is free, else the only free one;
                several are refused as ambiguous.
            sampling_rate: Sampling frequency in Hz.
            channel_selection: EEG channels to acquire, 0-based and
                ascending. Defaults to every channel the device has.
                The device may refuse a selection that is not
                contiguous, or too many channels, at some rates.
            frame_size: Samples per data frame (NumberOfScans).
            enable_di: Enable digital trigger input channel.
            enable_counter: Enable the sample counter, which replaces
                the first channel acquired rather than adding one. That
                channel is then marked auxiliary.
            enable_oscar: Run OSCAR artifact removal on this stream.
            edge_id: Which edge runs this node, matched against the
                edge process's --edge-id. None, the default, is every
                edge; ignored when the pipeline is not distributed.
            channel_types: What acquired channels measure where it is
                not EEG, keyed by a type from Constants.ChannelTypes or
                by 'trigger' or 'auxiliary', e.g. ``{"ecg": [28],
                "emg": [29, 30]}``. Channel numbers as in
                channel_selection. Channels not named are EEG.
            channel_count: Deprecated; the first N channels, i.e.
                ``channel_selection=range(N)``.
            **kwargs: Additional parameters for AmplifierSource.

        Raises:
            RuntimeError: If GDS library unavailable or device init fails.
            ValueError: If the sampling rate or frame size is not a
                whole number, if the channel selection is not valid, or
                if channel_types has an unknown key, names a channel
                twice, one not acquired, or the counter's.
        """
        # No platform guard, deliberately. The refusal that stood here
        # said the driver was Windows-only, and it had outlived the
        # limitation: gtec_gds 1.6.0 publishes cp310-cp314 wheels for
        # Linux (x86_64) and macOS (x86_64 and arm64) as well as Windows
        # -- verified by wheel tag on 2026-09-05 and recorded in
        # pyproject.toml, where the same check found a stale win32 marker
        # had been silently excluding GDS from every non-Windows install.
        #
        # So a user on Linux was told g.HIamp was unsupported on a
        # platform its driver ships for. The import below stays lazy: a
        # missing driver is still a missing driver, and it must not break
        # `import gpype` or the node catalogue.

        # A restored configuration binds these named parameters in
        # the per-port list form they were stored as, and they are
        # handed straight to the native driver below, which expects
        # numbers.
        channel_count = self.scalar(channel_count)
        frame_size = self.scalar(frame_size)
        sampling_rate = self.scalar(sampling_rate)

        # The driver stores these in integer struct fields and cffi
        # refuses a float, while the driver's own check passes one:
        # it tests `rate not in {256: 8, ...}` and 256.0 hashes
        # equal to 256, so the failure surfaces later as an
        # unattributed 'an integer is required'. Any computed rate
        # is a float in Python 3 -- 4800 / 4 is 1200.0.
        sampling_rate = as_whole_number(sampling_rate, "sampling_rate")
        frame_size = as_whole_number(frame_size, "frame_size")
        channel_count = as_whole_number(channel_count, "channel_count")
        selection = channel_selection_of(channel_selection, channel_count)
        # Before the device is opened; what needs the acquired channels
        # is checked once they are known, below.
        channel_types = channel_types_of(channel_types)

        if opens_no_device(edge_id):
            # **This process does not open the amplifier**: a server,
            # another edge's process, or a replay. See GUSBamp: the shape
            # comes from the arguments (unopened_shape), an unset flag
            # takes the value the driver gives None, and the serial stays
            # as given.
            channel_count = None if selection is None else len(selection)
            sampling_rate, channel_count, frame_size = unopened_shape(
                self, sampling_rate, channel_count, frame_size
            )
            self._device = None
            self._device_factory = None
            enable_di = bool(enable_di)
            enable_counter = bool(enable_counter)
        else:
            # Import gtec_gds only when actually needed (lazy import)
            try:
                import gtec_gds as gds

                # The driver refuses to construct a handle until the
                # local usage key is registered.
                driver_usage.register()
            except ImportError as e:
                raise RuntimeError(
                    f"GDS library not available: {e}. "
                    "This may be expected in CI environments where the "
                    "GDS library is not installed."
                ) from e

            # No serial given: the favourite where it is free, else the one
            # free g.HIamp, else refused (D-NODE-77). None listed leaves the
            # choice, and the report of absence, to the driver.
            if serial is None:
                serial = self._choose_serial(
                    favourite.gds_available("DEVICE_TYPE_GHIAMP")
                )

            open_kwargs = dict(
                serial=serial,
                sampling_rate=sampling_rate,
                channel_selection=selection,
                frame_size=frame_size,
                enable_di=enable_di,
                enable_counter=enable_counter,
            )
            self._device = gds.GHIamp(**open_kwargs)

            # Update parameters with actual device configuration
            serial = self._device.serial_number
            self._remember_serial(serial)
            # Pinned to the unit that actually opened, so a bench with
            # two amplifiers of this model reopens the same one after a
            # stop(). See AmplifierSource._reopen_device. The channels
            # are pinned too, read back because the driver resolves
            # None to every channel the device has: the port is as
            # wide as the first open.
            selection = driver_selection(self._device)
            open_kwargs["serial"] = serial
            open_kwargs["channel_selection"] = selection
            self._device_factory = functools.partial(gds.GHIamp, **open_kwargs)
            channel_count = len(selection)
            frame_size = self._device.frame_size
            enable_di = self._device.enable_di
            enable_counter = self._device.enable_counter

        # channel_count stays the acquired count; setup() appends the
        # digital input on the port. enable_counter replaces the first
        # channel acquired with counter data rather than adding one (see
        # _counter_of); setup() marks it auxiliary, and channel_types may
        # not name it.
        check_channel_types(
            channel_types,
            selection,
            self._counter_of(selection, enable_counter),
            self._device,
        )

        # Set up data callback for real-time streaming
        if self._device is not None:
            self._device.set_data_callback(self._data_callback)

        # Initialize parent AmplifierSource with final configuration
        #
        # The serial is the one the device reported, not the one that was
        # asked for, and it is stored: a configuration restored without it
        # opens the favourite or the only free unit, which can be a
        # different device from the one the session was recorded with.
        # That substitution leaves no trace in the data, and attestation
        # binds a signature to the serial the handle reports, so the
        # verdict would be about the wrong device too.
        super().__init__(
            enable_oscar=enable_oscar,
            serial=serial,
            sampling_rate=sampling_rate,
            channel_count=channel_count,
            channel_selection=selection,
            frame_size=frame_size,
            enable_di=enable_di,
            enable_counter=enable_counter,
            edge_id=edge_id,
            channel_types=channel_types,
            **kwargs,
        )

    @staticmethod
    def _counter_of(selection, enable_counter) -> Optional[int]:
        """The channel the counter replaces: the first one acquired.

        The GDS header (``GDSClientAPI_gHIamp.h``, ``CounterEnabled``):
        "a sample counter is applied to the very first channel that is
        selected for acquisition. The actually applied signal on that
        channel is disregarded then." gtec_gds's ``IndexAfter`` places
        it in the first column for any selection.

        Args:
            selection: The device channels acquired, or None.
            enable_counter: Whether the counter is on.

        Returns:
            The first channel acquired where the counter is on, else
            None.
        """
        if enable_counter and selection:
            return selection[0]
        return None

    def _counter_channel(self) -> Optional[int]:
        """See AmplifierSource._counter_channel."""
        return self._counter_of(
            self.config.get(self.Configuration.OptionalKeys.CHANNEL_SELECTION),
            self.config.get(self.Configuration.Keys.ENABLE_COUNTER),
        )

    def channel_units(self) -> Optional[list]:
        """One 'uV' per EEG channel (vendor/gds-headers's
        ``GDSClientAPI_gHIamp.h``: ``GDS_GHIAMP_SCALING.Offset`` is in
        uV), None for the counter where it is on, None for the digital
        input when enabled, and None for the arrival stamp."""
        n_eeg = self.scalar(self.config[self.Configuration.Keys.CHANNEL_COUNT])
        trigger = int(bool(self.config[self.Configuration.Keys.ENABLE_DI]))
        return (
            self._measured_units(n_eeg, "uV")
            + [None] * trigger
            + [None] * self.NUM_TIMELINE_CHANNELS
        )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Mark the digital input as a trigger, and stamp beside it.

        The digital input is the only channel appended after the measured
        ones, so its position is unambiguous. Saying it is a trigger is
        what keeps a filter off it: a bandpass turns an edge into a
        decaying oscillation, and nothing about the result announces that
        it was ever an event.

        The configuration counts the channels handed to the driver, so
        the digital input is added here, on the port, and the arrival
        stamp after it.

        Enabling the counter replaces the first measured channel rather
        than appending one, so it stays inside the measured block, and
        that column is auxiliary.

        The measured channels take their roles and types from
        ``channel_types`` (``AmplifierSource.channel_description``).

        Args:
            data: Input data arrays (empty for source nodes).
            port_context_in: Input port contexts (empty for source nodes).

        Returns:
            Output port contexts describing the channel layout.
        """
        port_context_out = super().setup(data, port_context_in)
        trigger = int(bool(self.config[self.Configuration.Keys.ENABLE_DI]))
        stamped = self.NUM_TIMELINE_CHANNELS
        appended = [Constants.ChannelRoles.TRIGGER] * trigger
        appended += [Constants.ChannelRoles.TIMESTAMP] * stamped
        units = self.channel_units()
        for context in port_context_out.values():
            n_eeg = channels.channel_count(context)
            context[Constants.Keys.CHANNEL_COUNT] = n_eeg + trigger + stamped
            # Roles only. Naming the stamp would mean naming the
            # measured channels too, and an amplifier that reports no
            # montage has no names to give them; the stamp is found by
            # role, never by position or name.
            context.update(self.channel_description(n_eeg, appended))
            apply_channel_units(context, units)
        return port_context_out

    def start(self) -> None:
        """Start g.HIamp data acquisition.

        Initiates hardware data streaming and activates the amplifier for
        real-time EEG data processing.
        """
        # Start hardware data acquisition
        self._reopen_device()
        self._device.start()
        # Start parent source processing
        super().start()
        # The driver's own thread can die mid-run; see
        # AmplifierSource._start_stream_watch.
        self._start_stream_watch()

    def stop(self):
        """Stop g.HIamp data acquisition and cleanup resources.

        Stops hardware streaming and ensures proper shutdown of amplifier
        connection.
        """
        # Stop the parent first, then release the exclusive handle.
        super().stop()
        self._release_device()

    def _data_callback(self, data: np.ndarray):
        """Stamp one block of g.HIamp data and forward it.

        Callback invoked by GDS library when new EEG data is available.
        Forwards data through g.Pype pipeline using cycle mechanism.

        Args:
            data: Raw EEG data with shape (frame_size, channel_count).
        """
        # First sight: the earliest instant this block exists on the
        # host, taken before it is widened, queued or scheduled.
        # channels.stamp_clock(), because Sync compares the stamp
        # against its own reading of that same clock.
        # One value for the whole block -- the block cannot exist
        # until its last sample has been acquired, which is the sample
        # Sync reads it back from.
        arrival = channels.wrap_time(channels.stamp_clock())
        stamp = np.full(
            (data.shape[0], self.NUM_TIMELINE_CHANNELS),
            arrival,
            dtype=Constants.DATA_TYPE,
        )
        # Forward data through the pipeline using the input port
        self.cycle(data={PORT_IN: np.hstack((data, stamp))})

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Process one step of data through g.HIamp source.

        Args:
            data: Input data dictionary with PORT_IN key containing EEG data.

        Returns:
            Output data dictionary with PORT_OUT key containing EEG data.
        """
        # Pass through data from input to output port
        return {PORT_OUT: data[PORT_IN]}
