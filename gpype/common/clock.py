"""The stamp clock, for a source that knows when its event happened.

g.Pype stamps every sample and event on one clock. An event source that
knows its event happened earlier than the call reporting it -- a device
that timestamps its own records, a display flip -- states that instant
as ``observed_at``, read from :func:`stamp_clock` or mapped onto it with
:class:`ClockOffset` (D-TIME-79).
"""

from __future__ import annotations

import math
import numbers
from typing import Callable, Optional, Union

from ._private import channels, timebase


def stamp_clock() -> float:
    """Read the clock g.Pype stamps every sample and event with.

    Seconds, monotonic, from an arbitrary origin: ``time.perf_counter()``
    less this process's time-base offset. The offset is zero in a
    standalone pipeline, where the two agree; on an edge, ``p.start()``
    steps it to put the stamps in the server's reference, so read an
    ``observed_at`` from this, or map it with :class:`ClockOffset`, never
    from ``perf_counter`` or ``time.time()``.

    On an edge, read it after ``p.start()`` returns: a reading taken
    while ``start()`` syncs the clock makes its step fail, and the start
    with it.

    Returns:
        Seconds on the stamp clock.
    """
    return channels.stamp_clock()


def _seconds(value, name: str) -> float:
    """Return *value* as a finite number of seconds, or refuse it.

    A string or a bool is refused, though ``float()`` would take both.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number of seconds, got {value!r}.")
    seconds = float(value)
    if not math.isfinite(seconds):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return seconds


class ClockOffset:
    """Maps a device's clock onto the stamp clock with one offset.

    Built once, from the device's clock or from one reading of it, and
    then applied to every instant the device reports. Reading both clocks
    again for each event would make its stamp depend on when the thread
    got to run. From a callable, the device's clock is read against the
    host's own counter :attr:`READS` times and the tightest pair is
    kept.

    The pair is held against the host's counter, and the process's
    time-base offset is applied when an instant is mapped. So the step
    an edge's ``p.start()`` makes into the server's reference leaves a
    ClockOffset built before it right, and measuring never reads the
    stamp clock, so it cannot make that step fail (D-TIME-79).

    The offset is not corrected for drift: a device clock running at
    another rate than the host's moves it slowly, and the events it
    stamps are refused once it has moved further than the event margin
    allows. When to :meth:`measure` again is the caller's decision.

    Args:
        device_now: A callable returning the device's time now, in
            seconds; or one such reading.
        stamp_now: The stamp clock at the moment that reading was taken;
            read here when omitted. Only with a reading.

    Raises:
        TypeError: If *stamp_now* comes with a callable, or a value is
            not a number.
        ValueError: If a value is not finite.
    """

    #: Paired reads one measurement takes; the tightest is kept.
    READS: int = 8

    def __init__(
        self,
        device_now: Union[Callable[[], float], float],
        stamp_now: Optional[float] = None,
    ):
        #: ``(host counter less device clock, uncertainty)``, replaced
        #: in one store so a mapping never sees half a measurement.
        self._measured: tuple = (0.0, None)
        if callable(device_now):
            if stamp_now is not None:
                raise TypeError(
                    "stamp_now goes with a reading of the device clock; "
                    "a callable is read here, beside the host's counter."
                )
            self._device_clock = device_now
            self.measure()
            return
        self._device_clock = None
        device = _seconds(device_now, "device_now")
        base = timebase.current()
        if stamp_now is None:
            host = base.clock()
        else:
            host = _seconds(stamp_now, "stamp_now") + base.offset()
        self._measured = (host - device, None)

    @property
    def offset(self) -> float:
        """Seconds added to a device instant to put it on the stamp clock.

        Follows the process's time base, so it changes when an edge's
        ``start()`` steps the stamp clock.
        """
        return self._measured[0] - timebase.current().offset()

    @property
    def uncertainty(self) -> Optional[float]:
        """Half the tightest pair of reads, in seconds.

        None for an offset built from a reading, which was not measured
        here.
        """
        return self._measured[1]

    def measure(self) -> float:
        """Measure the offset again, from the device clock.

        Returns:
            The new offset, in seconds.

        Raises:
            TypeError: If this was built from a reading; build a new one
                from the next reading instead.
        """
        if self._device_clock is None:
            raise TypeError(
                "this ClockOffset was built from one reading, so there is "
                "no device clock to read again; build a new one from the "
                "next reading."
            )
        host_clock = timebase.current().clock
        best = None
        for _ in range(self.READS):
            before = host_clock()
            device = self._device_clock()
            after = host_clock()
            device = _seconds(device, "the device clock's reading")
            if best is None or after - before < best[0]:
                best = (after - before, (before + after) / 2.0 - device)
        self._measured = (best[1], best[0] / 2.0)
        return self.offset

    def stamp(self, device_instant: float) -> float:
        """Return a device instant as an instant on the stamp clock.

        Args:
            device_instant: When the device says it happened, in seconds
                on its own clock.

        Returns:
            The same instant on the stamp clock, for ``observed_at``.
        """
        return _seconds(device_instant, "device_instant") + self.offset
