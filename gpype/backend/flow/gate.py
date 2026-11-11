from __future__ import annotations

import numpy as np

from ...common.constants import Constants
from ..core._private.controllable import controllable
from ..core.i_port import IPort
from ..core.io_node import IONode
from ..core.o_port import OPort

#: Default input port identifier
PORT_IN = Constants.Defaults.PORT_IN
#: Default output port identifier
PORT_OUT = Constants.Defaults.PORT_OUT


class Gate(IONode):
    """Passes an event stream on while open, and nothing while closed.

    Switches a branch of a running pipeline on and off: put it after a
    ``Trigger``, or after any node that emits one result per epoch, and
    set its control ``open``. Closed, it emits nothing rather than
    zeros, which downstream nodes would take for data.

    Its input is an event port, so a continuous stream is refused when
    it is connected. Two rules decide where a gate may sit:

    - A gate sits where its branch is one stream. In front of one input
      of a node with several, the node stops, the other input queues
      without bound, and after reopening pairs no longer match.
    - Gate what is shown, not what is recorded. Nothing downstream
      learns of the gap: a recorder's time axis closes it.
    """

    class Configuration(IONode.Configuration):
        """Configuration class for Gate parameters."""

        class Keys(IONode.Configuration.Keys):
            """Configuration keys for Gate settings."""

            #: Whether events pass, until a control changes it
            OPEN = "open"

    def __init__(self, open: bool = True, **kwargs):
        """Initialize the gate.

        Args:
            open: Whether events pass, until the control ``open``
                changes it. A change lasts across a restart, as every
                control's does.
            **kwargs: Additional arguments for the parent IONode.

        Raises:
            ValueError: If open is not a bool.
        """
        self._check_open(open)
        # An event port on both sides, as EpochAverage declares its
        # input. ioiocore refuses at connect a SYNC output joined to an
        # ASYNC input, which is what keeps a continuous stream out
        # (D-NODE-91, D-NODE-94).
        kwargs.setdefault(
            self.Configuration.Keys.INPUT_PORTS,
            [IPort.Configuration(name=PORT_IN, timing=Constants.Timing.ASYNC)],
        )
        kwargs.setdefault(
            self.Configuration.Keys.OUTPUT_PORTS,
            [
                OPort.Configuration(
                    name=PORT_OUT, timing=Constants.Timing.ASYNC
                )
            ],
        )
        super().__init__(open=open, **kwargs)

        # The live state. The configuration is read-only and holds the
        # value the gate was built with; set_control rebinds this name.
        self._open = self.config[self.Configuration.Keys.OPEN]

    @staticmethod
    def _check_open(value) -> None:
        """Refuse anything but a bool.

        Args:
            value: The value given for ``open``.

        Raises:
            ValueError: If value is not a bool. ``bool("false")`` is
                True, so a string is refused rather than converted.
        """
        if not isinstance(value, bool):
            raise ValueError(
                f"open must be True or False, got {value!r} "
                f"({type(value).__name__})."
            )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Pass the input's description on unchanged.

        Args:
            data: Initial data dictionary.
            port_context_in: Input port contexts.

        Returns:
            Output port contexts.

        Raises:
            ValueError: If the input is a continuous stream.
        """
        # The port's resolved timing, not the context's, as Collector
        # reads it: Trigger declares an ASYNC output but publishes its
        # data input's timing in the context (D-NODE-94). This catches
        # a port declared other than ASYNC, which connect cannot.
        timing = self.get_input_port(PORT_IN).timing
        if timing != Constants.Timing.ASYNC:
            raise ValueError(
                f"Gate's input is '{timing}', but a gate takes events "
                f"only: closing it on a continuous stream leaves a gap "
                f"nothing downstream can see. Put it after a Trigger."
            )
        return super().setup(data, port_context_in)

    @controllable
    def get_control(self) -> dict:
        """Report whether the gate is open.

        Returns:
            ``open`` as it stands.
        """
        return {"open": self._open}

    @controllable
    def set_control(self, arg: dict) -> dict:
        """Open or close the gate while the pipeline runs.

        Takes effect on the next event. Works before ``start()`` too,
        and lasts across a restart; the configuration keeps the value
        the gate was built with.

        Args:
            arg: The whole resulting state; the framework merges before
                calling, so ``open`` is present.

        Returns:
            The state in force.

        Raises:
            ValueError: If ``open`` is not a bool.
        """
        value = arg["open"]
        self._check_open(value)
        self._open = value
        return self.get_control()

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Pass the event on, or nothing while closed.

        Args:
            data: Input data dictionary.

        Returns:
            The event unchanged, or an empty dict while closed or when
            nothing arrived.
        """
        event = data.get(PORT_IN)
        if not self._open or event is None:
            return {}
        return {PORT_OUT: event}
