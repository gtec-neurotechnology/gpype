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

#: Channel groups on a g.USBamp: four groups of four channels.
GROUP_COUNT = 4


def _as_group_flags(value, name: str):
    """Return exactly one boolean per channel group.

    Args:
        value: Sequence of flags, one per group, or None to leave the
            choice to the driver -- which writes all-False, i.e. no
            common ground and no common reference. It does *not* preserve
            whatever the device had.
        name: Parameter name, for the error message.

    Returns:
        A list of GROUP_COUNT bools, or None.

    Raises:
        ValueError: If the sequence does not have one entry per group.
    """
    if value is None:
        return None
    flags = [bool(flag) for flag in value]
    if len(flags) != GROUP_COUNT:
        raise ValueError(
            f"{name} needs one entry per channel group, i.e. "
            f"{GROUP_COUNT}, got {len(flags)}. A shorter list is accepted "
            f"by the driver but leaves the remaining groups on their "
            f"previous setting, which the recording does not show."
        )
    return flags


class GUSBamp(AmplifierSource):
    """g.USBamp biosignal amplifier over USB, through the g.tec Device Service.

    Acquires 16 channels in four groups of four, each group on its own
    ground and reference or on the common ones, at rates from 32 Hz to
    38.4 kHz; an 8-channel unit runs at 128, 256 or 512 Hz. A channel
    can be derived bipolar against another, and the digital trigger
    input is appended as one more channel; the sample counter takes the
    place of channel 16 rather than adding one. Like every amplifier node
    it stamps each block with the time it reached this computer, attests
    the device as genuine g.tec hardware, and offers OSCAR artifact
    removal (``enable_oscar``), a choice of channels
    (``channel_selection``) and channel types for electrodes that
    measure something other than EEG (``channel_types``).
    """

    #: See AmplifierSource.FAVOURITE_KIND.
    FAVOURITE_KIND = "GUSBamp"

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
    # Core-8's, and so is the trigger: a GDS configuration's
    # channel_count is the number handed to the driver, which is what
    # every document since 4.0.0 records under that key. Widening it
    # would ask the amplifier for more acquisition channels, on this
    # build or on a 4.0.x one reading the document (D-CORE-67).
    NUM_TIMELINE_CHANNELS = 1

    #: The device channel ``enable_counter`` writes the counter over,
    #: 0-based: physical channel 16. The GDS header: "a sample counter
    #: [...] applied on channel 16 instead of the measured signal if
    #: selected for acquisition (overrun at 1,000,000 samples)".
    COUNTER_CHANNEL = 15

    class Configuration(AmplifierSource.Configuration):
        """Configuration class for g.USBamp amplifier parameters."""

        class Keys(AmplifierSource.Configuration.Keys):
            """Configuration key constants for the g.USBamp amplifier.

            Every key here is mandatory, so only settings the device
            reports back belong in it -- those are always resolved to a
            concrete value before the configuration is built.
            """

            #: Configuration key for enabling the digital trigger channel
            ENABLE_TRIGGER = "enable_trigger"
            #: Configuration key for enabling counter channel
            ENABLE_COUNTER = "enable_counter"
            #: Configuration key for per-group common ground
            COMMON_GROUND = "common_ground"
            #: Configuration key for per-group common reference
            COMMON_REFERENCE = "common_reference"
            #: Configuration key for the g.USBamp shortcut
            SHORTCUT_ENABLED = "shortcut_enabled"

        class OptionalKeys(AmplifierSource.Configuration.OptionalKeys):
            """Configuration keys that may legitimately be absent."""

            #: Configuration key for per-channel bipolar derivation.
            #:
            #: Optional rather than required because the driver exposes no
            #: read-back for it and None does not mean "unipolar": it means
            #: the device's own per-channel setting is left untouched.
            #: Substituting a list of zeros to satisfy a mandatory key
            #: would quietly change that to "set every channel unipolar".
            BIPOLAR_CHANNELS = "bipolar_channels"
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
        enable_trigger: bool = None,
        enable_counter: bool = None,
        common_ground: list = None,
        common_reference: list = None,
        shortcut_enabled: bool = None,
        bipolar_channels: list = None,
        enable_oscar: bool = False,
        edge_id: Optional[str] = None,
        channel_types: Optional[dict] = None,
        channel_count: int = None,
        **kwargs,
    ):
        """Initialize g.USBamp amplifier interface.

        Args:
            serial: Device serial number. If None, the unit opened last
                time where it is free, else the only free one;
                several are refused as ambiguous.
            sampling_rate: Sampling frequency in Hz.
            channel_selection: Channels to acquire, 0-based and
                ascending. Defaults to all 16: g.NEEDaccess cannot say
                how many a g.USBamp has, so on an 8-channel unit give
                ``range(8)``.
            frame_size: Samples per data frame (NumberOfScans).
            enable_trigger: Enable the digital trigger channel, which is
                appended after the acquired channels.
            enable_counter: Enable the counter, which overwrites physical
                channel 16 rather than adding a channel, so it is in the
                stream only when channel 16 (number 15) is acquired.
                That channel is then marked auxiliary.
            common_ground: Four booleans, one per channel group.
            common_reference: Four booleans, one per channel group.
            shortcut_enabled: Enable the g.USBamp shortcut.
            bipolar_channels: Reference channel per selected channel, as
                a 1-based channel number -- unlike channel_selection -- or
                0 to derive that channel unipolar.
            enable_oscar: Run OSCAR artifact removal on this stream.
            edge_id: Which edge runs this node, matched against the
                edge process's --edge-id. None, the default, is every
                edge; ignored when the pipeline is not distributed.
            channel_types: What acquired channels measure where it is
                not EEG, keyed by a type from Constants.ChannelTypes or
                by 'trigger' or 'auxiliary', e.g. ``{"ecg": [14]}``.
                Channel numbers as in channel_selection. Channels not
                named are EEG.
            channel_count: Deprecated; the first N channels, i.e.
                ``channel_selection=range(N)``.
            **kwargs: Additional parameters for AmplifierSource.

        Raises:
            RuntimeError: If GDS library unavailable or device init fails.
            ValueError: If a rate or frame size is not a whole number,
                if the channel selection is not valid, if a group
                list does not have one entry per channel group, or if
                channel_types has an unknown key, names a channel twice,
                one not acquired, or the counter's.
        """
        # No platform guard, deliberately. The refusal that stood here
        # said the driver was Windows-only, and it had outlived the
        # limitation: gtec_gds 1.6.0 publishes cp310-cp314 wheels for
        # Linux (x86_64) and macOS (x86_64 and arm64) as well as Windows
        # -- verified by wheel tag on 2026-09-05 and recorded in
        # pyproject.toml, where the same check found a stale win32 marker
        # had been silently excluding GDS from every non-Windows install.
        #
        # So a user on Linux was told g.USBamp was unsupported on a
        # platform its driver ships for. The import below stays lazy: a
        # missing driver is still a missing driver, and it must not break
        # `import gpype` or the node catalogue.

        # A restored configuration binds these named parameters in the
        # per-port list form they were stored as, and they are handed
        # straight to the native driver below, which expects numbers.
        channel_count = self.scalar(channel_count)
        frame_size = self.scalar(frame_size)
        sampling_rate = self.scalar(sampling_rate)

        # The driver writes these into uint32_t and size_t struct fields,
        # which reject a float outright -- and it accepts the float on the
        # way in, because its own check is `rate not in {256: 8, ...}` and
        # 256.0 hashes equal to 256. So a float survives validation and
        # dies later as "TypeError: an integer is required" from inside
        # cffi, naming no parameter. A sampling rate written 256.0 is the
        # obvious way to write one, so convert it here instead.
        sampling_rate = as_whole_number(sampling_rate, "sampling_rate")
        frame_size = as_whole_number(frame_size, "frame_size")
        channel_count = as_whole_number(channel_count, "channel_count")
        selection = channel_selection_of(channel_selection, channel_count)
        # Before the device is opened; what needs the acquired channels
        # is checked once they are known, below.
        channel_types = channel_types_of(channel_types)

        # Fixed-length hardware arrays. cffi accepts a short list and
        # leaves the remaining elements at whatever the struct held, so
        # common_ground=[True, True] configures groups A and B and leaves
        # C and D on their previous setting while reporting success --
        # measured: assigning [True, False] over an all-true struct
        # yields [1, 0, 1, 1]. A montage referenced two groups short is
        # not visible in the data, so it is refused here.
        common_ground = _as_group_flags(common_ground, "common_ground")
        common_reference = _as_group_flags(
            common_reference, "common_reference"
        )
        # Before the branch, so an edge and a server store the same list:
        # kept as given, a range or a numpy array made the pipeline
        # unserialisable.
        if bipolar_channels is not None:
            bipolar_channels = channels.as_selection(
                bipolar_channels, "bipolar_channels"
            )

        if opens_no_device(edge_id):
            # **This process does not open the amplifier**: a server, where
            # the device is on the edge; an edge it is not assigned to,
            # where the device is on another; or a replay, where the
            # recording stands in for it. A document naming one is
            # constructed by every process that reads it, and the chain
            # runs no core in any of them. What the edge would read
            # back from the handle comes from the arguments instead: see
            # unopened_shape for the shape; the flags take the value the
            # driver itself gives None, and the serial stays as given,
            # None included.
            channel_count = None if selection is None else len(selection)
            sampling_rate, channel_count, frame_size = unopened_shape(
                self, sampling_rate, channel_count, frame_size
            )
            self._device = None
            self._device_factory = None
            enable_trigger = bool(enable_trigger)
            enable_counter = bool(enable_counter)
            shortcut_enabled = bool(shortcut_enabled)
            if common_ground is None:
                common_ground = [False] * GROUP_COUNT
            if common_reference is None:
                common_reference = [False] * GROUP_COUNT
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
            # free g.USBamp, else refused (D-NODE-77). None listed leaves the
            # choice, and the report of absence, to the driver.
            if serial is None:
                serial = self._choose_serial(
                    favourite.gds_available("DEVICE_TYPE_GUSBAMP")
                )

            #: g.USBamp device interface instance
            #
            # The digital trigger parameter is `enable_trigger` here, not
            # the `enable_di` that g.HIamp uses. The distinction matters
            # more than a name usually would: the driver accepts
            # **kwargs, so a wrong name is not rejected -- it is
            # swallowed, the trigger silently stays off, and only the
            # read-back below keeps the declared channel count from
            # drifting one channel wide of the data.
            open_kwargs = dict(
                serial=serial,
                sampling_rate=sampling_rate,
                channel_selection=selection,
                frame_size=frame_size,
                enable_trigger=enable_trigger,
                enable_counter=enable_counter,
                common_ground=common_ground,
                common_reference=common_reference,
                shortcut_enabled=shortcut_enabled,
                bipolar_channels=bipolar_channels,
            )
            self._device = gds.GUSBamp(**open_kwargs)

            # Take the configuration from the device rather than from the
            # arguments: the driver resolves None to a default, clamps the
            # frame size to one the sampling rate supports, and reports
            # the serial of the amplifier it actually opened.
            serial = self._device.serial_number
            self._remember_serial(serial)
            # Pinned to the unit that actually opened, so a bench with
            # two amplifiers of this model reopens the same one after a
            # stop(). See AmplifierSource._reopen_device. The channels
            # are pinned too: the port is as wide as the first open.
            selection = driver_selection(self._device)
            open_kwargs["serial"] = serial
            open_kwargs["channel_selection"] = selection
            self._device_factory = functools.partial(
                gds.GUSBamp, **open_kwargs
            )
            sampling_rate = self._device.sampling_rate
            channel_count = len(selection)
            frame_size = self._device.frame_size
            enable_trigger = self._device.enable_trigger
            enable_counter = self._device.enable_counter
            common_ground = self._device.common_ground
            common_reference = self._device.common_reference
            shortcut_enabled = self._device.shortcut_enabled

        # channel_count stays the acquired count; setup() appends the
        # trigger on the port. enable_counter overwrites a channel rather
        # than adding one, so it changes neither.
        #
        # The GDS header states where: see COUNTER_CHANNEL. So it reaches
        # the stream only when channel 16 is among the acquired channels,
        # and it wraps -- a single large negative step every million
        # samples is the counter, not a fault. setup() marks that column
        # auxiliary, and channel_types may not name it.
        #
        # Matches what a UB-2016.03.16 did: at channel_count=16 the last
        # column counted; at channel_count=4 no column did, because
        # channel 16 was not acquired. g.HIamp differs -- there the
        # counter takes the first channel acquired.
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
        # The serial is stored, unlike in the other GDS sources, because a
        # configuration restored without it opens the favourite or the only
        # free unit. That can be a different device from the one the
        # session was recorded with, and attestation binds a signature to
        # the serial the handle reports -- so the substitution would be
        # invisible in the data and wrong in the verdict.
        super().__init__(
            enable_oscar=enable_oscar,
            serial=serial,
            sampling_rate=sampling_rate,
            channel_count=channel_count,
            channel_selection=selection,
            frame_size=frame_size,
            enable_trigger=enable_trigger,
            enable_counter=enable_counter,
            common_ground=common_ground,
            common_reference=common_reference,
            shortcut_enabled=shortcut_enabled,
            bipolar_channels=bipolar_channels,
            edge_id=edge_id,
            channel_types=channel_types,
            **kwargs,
        )

    @classmethod
    def _counter_of(cls, selection, enable_counter) -> Optional[int]:
        """The channel the counter replaces, where it reaches the stream.

        Args:
            selection: The device channels acquired, or None.
            enable_counter: Whether the counter is on.

        Returns:
            ``COUNTER_CHANNEL`` where the counter is on and that channel
            is acquired, else None.
        """
        if enable_counter and selection and cls.COUNTER_CHANNEL in selection:
            return cls.COUNTER_CHANNEL
        return None

    def _counter_channel(self) -> Optional[int]:
        """See AmplifierSource._counter_channel."""
        return self._counter_of(
            self.config.get(self.Configuration.OptionalKeys.CHANNEL_SELECTION),
            self.config.get(self.Configuration.Keys.ENABLE_COUNTER),
        )

    def channel_units(self) -> Optional[list]:
        """One 'uV' per acquired channel (vendor/gds-headers's
        ``GDSClientAPI_gUSBamp.h``: ``GDS_GUSBAMP_SCALING.Offset`` is in
        microvolts), None for the counter where channel 16 carries it,
        None for the digital trigger when enabled, and None for the
        arrival stamp."""
        n_eeg = self.scalar(self.config[self.Configuration.Keys.CHANNEL_COUNT])
        trigger = int(
            bool(self.config[self.Configuration.Keys.ENABLE_TRIGGER])
        )
        return (
            self._measured_units(n_eeg, "uV")
            + [None] * trigger
            + [None] * self.NUM_TIMELINE_CHANNELS
        )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Mark the digital trigger as a trigger, and stamp beside it.

        The trigger is the only channel appended after the acquired ones,
        so its position is unambiguous. Saying it is a trigger is what
        keeps a filter off it: a bandpass turns an edge into a decaying
        oscillation, and nothing about the result announces that it was
        ever an event.

        The configuration counts the channels handed to the driver, so
        the trigger is added here, on the port, and the arrival stamp
        after it.

        Enabling the counter overwrites a measured channel rather than
        appending one, so it stays inside the measured block and the
        trigger's position is unaffected either way. The header says
        which: channel 16, in the stream only where it is acquired. That
        column is auxiliary; with fewer channels the counter is nowhere
        and every column is a measurement.

        The measured channels take their roles and types from
        ``channel_types`` (``AmplifierSource.channel_description``).

        Args:
            data: Input data arrays (empty for source nodes).
            port_context_in: Input port contexts (empty for source nodes).

        Returns:
            Output port contexts describing the channel layout.
        """
        port_context_out = super().setup(data, port_context_in)
        trigger = int(
            bool(self.config[self.Configuration.Keys.ENABLE_TRIGGER])
        )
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
        """Start g.USBamp data acquisition.

        Initiates hardware data streaming and activates the amplifier for
        real-time biosignal processing.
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
        """Stop g.USBamp data acquisition and cleanup resources.

        Stops hardware streaming and ensures proper shutdown of the
        amplifier connection.
        """
        # Stop the parent first, then release the exclusive handle.
        super().stop()
        self._release_device()

    def _data_callback(self, data: np.ndarray):
        """Stamp one block of g.USBamp data and forward it.

        Callback invoked by the GDS library when new data is available.
        Forwards data through the g.Pype pipeline using the cycle
        mechanism.

        Args:
            data: Raw data with shape (frame_size, channel_count).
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
        """Process one step of data through the g.USBamp source.

        Args:
            data: Input data dictionary with PORT_IN key containing data.

        Returns:
            Output data dictionary with PORT_OUT key containing data.
        """
        # Pass through data from input to output port
        return {PORT_OUT: data[PORT_IN]}
