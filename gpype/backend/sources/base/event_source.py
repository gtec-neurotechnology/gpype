from __future__ import annotations

import math
import numbers
import time

import numpy as np

from ....common._private import channels
from ....common.constants import Constants
from ....common.launch_config import LaunchConfig
from ...core._private.timeline import TimelineManager
from ...core.o_port import OPort
from .source import Source

# Convenience constant for default output port name
PORT_OUT = Constants.Defaults.PORT_OUT


class EventSource(Source):
    """Event-driven source for asynchronous data generation.

    Generates events in response to external triggers.
    """

    #: An event source emits one row when something happens, so a frame
    #: is not a slice of time here and there is nothing to derive a size
    #: from. See Source.DERIVE_FRAME_SIZE.
    DERIVE_FRAME_SIZE: bool = False

    #: How far an ``observed_at`` may lie past the call, or beyond the
    #: event margin, and still be taken: one stamp quantum, 100 us. A
    #: stamp is carried at that resolution, so an instant closer to now
    #: than that is carried as now (D-TIME-79). It does not cover a
    #: thread switch between reading the clock and the call, which can
    #: age an instant by milliseconds.
    OBSERVED_AT_TOLERANCE_S: float = 1.0 / channels.TIME_UNITS_PER_SECOND

    def __init__(self, **kwargs):
        """Initialize event source with asynchronous output configuration.

        Args:
            **kwargs: Additional arguments for parent Source class including
                channel_count, frame_size, and other configuration parameters.
        """
        # Extract output_ports from kwargs with default async configuration
        op_key = self.Configuration.Keys.OUTPUT_PORTS
        output_ports: list[OPort.Configuration] = kwargs.pop(
            op_key, [OPort.Configuration(timing=Constants.Timing.ASYNC)]
        )

        # Initialize parent Source with configuration
        Source.__init__(self, output_ports=output_ports, **kwargs)

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Declare every output channel as a trigger.

        An event source emits occurrences, not a measured signal. Saying
        so is what stops a filter from smearing the edges it depends on:
        without a role every channel counts as signal, and a keypress run
        through a bandpass comes out as a decaying oscillation that still
        looks like data.

        Args:
            data: Input data arrays (empty for source nodes).
            port_context_in: Input port contexts (empty for source nodes).

        Returns:
            Output port contexts describing trigger channels.
        """
        port_context_out = super().setup(data, port_context_in)
        for context in port_context_out.values():
            count = channels.channel_count(context)
            # Declared as well as emitted: the frame trigger() builds
            # is this wide, and a context that disagrees is a shape
            # error in whichever node reads it next.
            #
            # Unconditional since 2026-08-26. This used to be opt-in,
            # because a two-channel trigger port beside an eight-channel
            # signal gave IONode.setup three distinct widths where it
            # allowed two. That check now exempts sparse ports, and an
            # event source's output is ASYNC, so there is nothing left
            # for the switch to protect -- and a source should stamp its
            # own samples the same way in every residency rather than
            # depending on which wrapper happened to build it.
            context[Constants.Keys.CHANNEL_COUNT] = count + 1
            roles = [Constants.ChannelRoles.TRIGGER] * count + [
                Constants.ChannelRoles.TIMESTAMP
            ]
            context.update(channels.describe(roles))
        return port_context_out

    def start(self):
        """Start event source."""

        # Call parent start method first
        Source.start(self)

        # Trigger initial cycle with empty data
        op_key = self.Configuration.Keys.OUTPUT_PORTS
        cc_key = self.Configuration.Keys.CHANNEL_COUNT
        name_key = OPort.Configuration.Keys.NAME
        data = {}

        for op, cc in zip(self.config[op_key], self.config[cc_key]):
            # Create zero-filled array with proper data type
            data[op[name_key]] = None

        self.cycle(data)

    def stop(self):
        """Stop event source."""

        # Call parent stop method
        Source.stop(self)

    def trigger(self, value, port_name=PORT_OUT, *, observed_at=None):
        """Trigger an event with the specified value.

        The event is emitted immediately, on the calling thread. It is
        deliberately not delayed to line up with a buffered signal
        stream: the observation time is what carries the event's timing,
        and a Sync node places it on the master timeline from that. A
        delay here would shift the event away from when it happened and
        destroy the very information the placement needs.

        The instant is read here, on the calling thread, and travels
        with the value. Reading it in the Sync instead times whenever
        the framework got round to the event -- which, in a distributed
        pipeline, is after it has crossed a Link.

        A caller that knows when the event happened says so with
        *observed_at*, and the event is placed on that instant's sample
        rather than on the call's (D-TIME-79).

        Args:
            value: Event value to be transmitted. Converted to appropriate
                data type and formatted as single-sample array.
            port_name: Name of the output port to trigger.
            observed_at: When the event happened, in seconds on the stamp
                clock: read with ``gp.stamp_clock()``, or a device's
                instant mapped with ``gp.ClockOffset``. None stamps it
                now.

        Raises:
            ValueError: If *observed_at* lies in the future, or further
                back than the pipeline's event margin, or the port or
                this source is continuous.
            TypeError: If *observed_at* is not a number.
        """
        # Create data array with the event value
        data = {}
        if not isinstance(port_name, list):
            # The caller's port name, not the default: replacing it here
            # silently sent every event to the default port instead.
            port_name = [port_name]
            value = [value]
        instant = channels.stamp_clock()
        if observed_at is not None:
            instant = self._observed(observed_at, instant, port_name)
        stamp = channels.wrap_time(instant)
        for i in range(len(port_name)):
            pn = port_name[i]
            pv = value[i]
            row = [pv, stamp]
            data[pn] = np.array([row], dtype=Constants.DATA_TYPE)

        self.cycle(data)

    def _observed(self, observed_at, now: float, port_names: list) -> float:
        """Check an ``observed_at`` against now and the event margin.

        Refused at the call, the earliest point that knows the margin:
        the pipeline writes the margin in force -- its own setting, or
        the default, 40 ms or 0 while OSCAR runs -- to the timeline this
        source is bound to at ``start()``. An instant older than that
        cannot be placed on its own sample, since the frame holding the
        sample is released once the margin has passed. One within it is
        placed as any event is, late if its transport takes the rest.

        Args:
            observed_at: The caller's instant, on the stamp clock.
            now: The stamp clock, read at the call.
            port_names: The ports the event goes to.

        Returns:
            The instant to stamp.
        """
        timing_key = OPort.Configuration.Keys.TIMING
        name_key = OPort.Configuration.Keys.NAME
        timings = {
            port[name_key]: port.get(timing_key)
            for port in self.config[self.Configuration.Keys.OUTPUT_PORTS]
        }
        for name in port_names:
            if name not in timings:
                raise ValueError(
                    f"{self.name} has no output port {name!r}; it has "
                    f"{sorted(timings)}."
                )
            if timings[name] != Constants.Timing.ASYNC:
                raise ValueError(
                    f"observed_at is supported on an event source's "
                    f"asynchronous ports, and port {name!r} of "
                    f"{self.name} is continuous. A continuous stream's "
                    f"stamps are what g.Pype recovers its sample clock "
                    f"from, so moving them is not supported yet."
                )
        timeline = self._timeline
        if timeline is not None and timeline.master is self:
            raise ValueError(
                f"{self.name} is the pipeline's master, whose stamps are "
                f"the clock every other stream is placed on, so moving "
                f"them with observed_at is not supported yet."
            )
        # A string or a bool is refused, though float() would take both.
        if isinstance(observed_at, bool) or not isinstance(
            observed_at, numbers.Real
        ):
            raise TypeError(
                f"observed_at must be seconds on the stamp clock, got "
                f"{observed_at!r}."
            )
        instant = float(observed_at)
        if not math.isfinite(instant):
            raise ValueError(f"observed_at must be finite, got {instant!r}.")
        tolerance = self.OBSERVED_AT_TOLERANCE_S
        if instant - now > tolerance:
            raise ValueError(
                f"observed_at is {(instant - now) * 1e3:.1f} ms in the "
                f"future. It is an instant on g.Pype's stamp clock: read "
                f"it with gp.stamp_clock(), or map a device's clock onto "
                f"it with gp.ClockOffset."
            )
        margin_ms = getattr(timeline, "event_margin_ms", None)
        if margin_ms is None:
            margin_ms = TimelineManager.DEFAULT_EVENT_MARGIN_MS
        if now - instant > margin_ms / 1000.0 + tolerance:
            edge = LaunchConfig.get().residency == Constants.Residency.EDGE
            where = (
                " On an edge the margin checked here is this edge "
                "script's own p.event_margin_ms: the server's setting is "
                "not part of the serialized pipeline and does not reach "
                "it, so set both."
                if edge
                else ""
            )
            raise ValueError(
                f"observed_at is {(now - instant) * 1e3:.1f} ms old, and "
                f"the pipeline's event margin is {margin_ms:g} ms, so the "
                f"event could no longer be placed on its own sample. The "
                f"margin is 40 ms by default and 0 while OSCAR runs; raise "
                f"it with p.event_margin_ms to cover the delay you "
                f"compensate, at the cost of that much latency.{where}"
            )
        return instant

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return current event data if available.

        Args:
            data: Input data dictionary (unused for source nodes).

        Returns:
            Dictionary containing event data if event is active, empty dict
            otherwise.
        """
        return data
