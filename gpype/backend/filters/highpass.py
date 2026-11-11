from __future__ import annotations

from scipy import signal

from .base.butterworth import Butterworth


class Highpass(Butterworth):
    """Highpass filter implementation using Butterworth design.

    Provides a convenient interface for creating highpass filters that allow
    frequencies above the cutoff to pass while attenuating frequencies below
    the cutoff. Uses Butterworth design for maximally flat response.
    """

    class Configuration(Butterworth.Configuration):
        """Configuration class for Highpass filter parameters."""

        class Keys(Butterworth.Configuration.Keys):
            """Configuration keys for highpass-specific parameters."""

            #: Cutoff frequency configuration key
            F_C = "f_c"

    def __init__(
        self,
        f_c: float,
        order: int = None,
        phase: str = None,
        bypass: bool = False,
        **kwargs,
    ):
        """Initialize the highpass filter with cutoff frequency.

        Args:
            f_c: Cutoff frequency in Hz. Must be positive.
            order: Filter order. Defaults to DEFAULT_ORDER from parent class.
            phase: ``causal`` (default) filters forwards only and
                carries the filter's group delay. ``zero`` filters
                forwards and backwards, leaving no group delay --
                which needs the whole recording, so it runs in a
                batch pipeline and is refused in a realtime one.
            bypass: Pass the input through unfiltered, until the
                control ``bypass`` changes it. A change lasts across
                a restart, as every control's does.
            **kwargs: Additional arguments passed to parent Butterworth class.

        Raises:
            ValueError: If f_c is not positive.
        """
        # Validate cutoff frequency
        if f_c <= 0:
            raise ValueError("Cutoff frequency must be positive.")

        # Configure frequency list for highpass operation
        fn = [f_c]
        btype = "highpass"

        # Use default order if not specified
        if order is None:
            order = self.DEFAULT_ORDER

        fn = kwargs.pop(Butterworth.Configuration.Keys.FN, fn)
        btype = kwargs.pop(Butterworth.Configuration.Keys.BTYPE, btype)

        # Initialize parent Butterworth filter with highpass configuration
        super().__init__(
            fn=fn,
            f_c=f_c,
            btype=btype,
            order=order,
            phase=phase,
            bypass=bypass,
            **kwargs,
        )
