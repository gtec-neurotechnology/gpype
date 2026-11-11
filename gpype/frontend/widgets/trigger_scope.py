"""TriggerScope, importable with no Qt installed.

A server constructs this node to describe the display an edge draws,
and may have no PySide6 at all, so every Qt symbol is reached from
inside a function. ``test_frontend_widgets_import_without_qt`` holds it.
"""

from __future__ import annotations

import colorsys
import threading
import time
from typing import NamedTuple, Optional

import ioiocore as ioc
import numpy as np

from ...backend.core._private.chain_params import parse_plot_expressions
from ...backend.core._private.controllable import controllable
from ...backend.core.i_port import IPort
from ...backend.flow.trigger import Trigger
from ...common._private import channels
from ...common.constants import Constants
from ._validation import as_number, check_bounds
from .base.scope import Scope

#: Default input port identifier for trigger data
PORT_IN = ioc.Constants.Defaults.PORT_IN


class _View(NamedTuple):
    """What the viewer looks at; replaced whole, never changed (D-NODE-21)."""

    #: Amplitude scale, in microvolts.
    amplitude_limit: float


class TriggerScope(Scope):
    """Event-triggered oscilloscope widget for analyzing signal epochs.

    Displays the epochs cut by an upstream Trigger as their average: every
    epoch received since the pipeline started, not each epoch on its own.
    One input port per free variable of the plot expressions, each
    bridged on its own stream where the pipeline is distributed. With
    more than one plot, a legend above the curves names each by its
    expression.

    Control: ``amplitude_limit``, changed while the pipeline runs.
    """

    #: Default Y-axis scale limit in microvolts.
    DEFAULT_AMPLITUDE_LIMIT: float = 50.0

    #: One input per plot expression, so the names come from `plots`.
    INPUT_PORTS_FROM = "plots"

    #: Caption when the author names the scope nothing.
    CAPTION = "Trigger Scope"

    #: Accepted range for ``amplitude_limit``, in microvolts. Named so
    #: that a form can offer a slider with the right bounds.
    MIN_AMPLITUDE_LIMIT: float = 1.0
    MAX_AMPLITUDE_LIMIT: float = 5_000.0

    class Configuration(Scope.Configuration):
        """Configuration keys for TriggerScope widget settings.

        Extends the base Scope configuration with trigger-specific
        parameters for amplitude scaling and mathematical plot expressions.
        """

        class Keys(Scope.Configuration.Keys):
            """Required configuration parameter keys."""

            #: Configuration key for Y-axis scale limit
            AMPLITUDE_LIMIT = "amplitude_limit"
            #: Configuration key for mathematical expression list
            PLOTS = "plots"

        class EmptyableKeys:
            """Optional keys that may also be *empty*.

            Deliberately not ``OptionalKeys``. That name means one
            specific thing to ioiocore -- may be absent, but must not be
            empty when present (``Configuration.__init__``) -- and an
            empty list is a legitimate value for every key declared here:
            no markers, no hidden channels. Declaring them under the name
            the validator reads makes ``markers=[]`` raise.

            Measured, so that nobody has to rediscover it::

                OptionalKeys   markers=[]  -> ValueError, must not be empty
                EmptyableKeys  markers=[]  -> accepted

            The name is still the declaration a reader and a catalog
            generator look for; it is only kept out of the validator's
            emptiness rule. The underlying gap is ioiocore's: there is no
            way to say "optional, and empty is fine".
            """

            #: Configuration key for channels to hide from display
            HIDDEN_CHANNELS = "hidden_channels"
            #: Configuration key for one curve colour per plot
            COLORS = "colors"
            #: Configuration key for one legend text per plot
            LABELS = "labels"

    def __init__(
        self,
        amplitude_limit: float = DEFAULT_AMPLITUDE_LIMIT,
        plots: list = None,
        hidden_channels: list = None,
        refresh_rate: float = None,
        edge_id: Optional[str] = None,
        colors: list = None,
        labels: list = None,
        **kwargs,
    ):
        """Initialize the trigger scope widget.

        Sets up mathematical expression parsing, input port configuration,
        and display parameters for event-triggered signal visualization.

        Args:
            amplitude_limit: Y-axis scale limit in microvolts (1-5000).
            plots: List of mathematical expressions to evaluate and plot.
                Empty list defaults to [PORT_IN] for direct signal display.
                Only arithmetic is accepted, as in an Equation: names,
                real numbers, operators and element-wise maths functions
                such as ``sin``, ``log10`` or ``clip``.
            hidden_channels: List of channel indices to hide from display.
                Empty list if None.
            refresh_rate: Repaints per second. Defaults to
                DEFAULT_REFRESH_RATE.
            edge_id: Which edge runs this node, matched against the
                edge process's --edge-id. None, the default, is every
                edge; ignored when the pipeline is not distributed.
            colors: One curve colour per plot, in the order of
                ``plots``, as a marker's colour is given: ``"r"``,
                ``"#ff8800"`` or ``(255, 136, 0)``. So an average can
                take its markers' colour. None or empty, the default,
                spreads the colours around the hue circle.
            labels: One legend text per plot, in the order of
                ``plots``, such as ``"Target (T)"`` for a plot ``"T"``.
                None or empty, the default, shows each plot's
                expression.
            **kwargs: Additional arguments passed to parent Scope class.

        Raises:
            TypeError: If amplitude_limit is not a number, a colour is
                neither a string nor three or four numbers, or a label
                is not a non-empty string.
            ValueError: If amplitude_limit is outside reasonable range,
                a plot is not arithmetic, or colors or labels does not
                name one per plot.
        """
        # The check set_control applies too (D-NODE-101). None is the
        # default, as for the other scopes: it used to pass the check
        # and fail on the first repaint.
        if amplitude_limit is None:
            amplitude_limit = self.DEFAULT_AMPLITUDE_LIMIT
        amplitude_limit = self._checked_amplitude_limit(amplitude_limit)

        # Initialize configuration lists
        hidden_channels = channels.as_selection(
            [] if hidden_channels is None else hidden_channels,
            "hidden_channels",
        )

        if plots is None:
            plots = [Constants.Defaults.PORT_IN]

        # Initialize expression parsing storage
        #: The plots, compiled to NumPy calls
        self._plot_funcs = []
        #: Argument lists for each compiled function
        self._plot_args = []

        # The port names are declared on this node's input ports, and
        # the Link the pipeline puts in front of it reads them there.
        #: Required input port names extracted from expressions
        self._port_names, parsed = parse_plot_expressions(plots)
        for function, names in parsed:
            self._plot_funcs.append(function)
            self._plot_args.append(list(names))
        colors = self._checked_colors(colors, len(self._plot_funcs))
        labels = self._checked_labels(labels, len(self._plot_funcs))

        # Configure input ports based on required variables. A stored
        # configuration wins: it already describes the ports that were
        # derived when the scope was first built, and passing them here
        # as well would be a duplicate keyword.
        #
        # ASYNC, because what this plots is epochs, and every node that
        # cuts them -- Trigger, EpochAverage -- emits them ASYNC. It was
        # INHERITED, which a Link cannot take ("OPort does not support
        # inherited timing"), so the Link a distributed pipeline puts in
        # front of this scope fell back to SYNC, and connecting a
        # Trigger to it was refused on the SERVER and on the EDGE.
        keys = self.Configuration.Keys
        input_ports = kwargs.pop(
            keys.INPUT_PORTS,
            [
                IPort.Configuration(
                    name=name,
                    type=np.ndarray.__name__,
                    timing=Constants.Timing.ASYNC,
                )
                for name in self._port_names
            ],
        )

        # Initialize parent Scope class with configuration
        Scope.__init__(
            self,
            input_ports=input_ports,
            amplitude_limit=amplitude_limit,
            plots=plots,
            hidden_channels=hidden_channels,
            refresh_rate=refresh_rate,
            edge_id=edge_id,
            colors=colors,
            labels=labels,
            **kwargs,
        )

        #: The view asked for, by set_control from any thread: one
        #: immutable value, rebound whole (D-NODE-21). The configuration
        #: keeps the authored one.
        self._view = _View(amplitude_limit)
        #: The _view last applied to the display, on the GUI thread.
        self._view_drawn = self._view
        #: Amplitude scale currently drawn, in microvolts.
        self._amplitude_limit = amplitude_limit

        # Data buffer management
        #: Maximum number of displayable data points
        self._max_points: int = None
        #: Sum of the epochs each input port has delivered since setup,
        #: one epoch-shaped array per port, None before its first. The
        #: scope draws their average and nothing else, so it keeps the
        #: sum rather than every epoch.
        self._epoch_sum: dict = None
        #: How many epochs each port's sum holds.
        self._epoch_count: dict = None
        #: Processed display data after expression evaluation
        self._display_buffer: np.ndarray = None
        #: Current position index in display buffer
        self._plot_index: int = 0
        #: Flag indicating buffer overflow condition
        self._buffer_full: bool = False
        #: Global sample counter for data tracking
        self._sample_index: int = 0

        # Performance monitoring
        #: Widget initialization timestamp for rate calculations
        self._start_time = time.time()
        #: Counter for display update operations
        self._update_counts = 0
        #: Counter for trigger epoch processing steps
        self._step_counts = 0
        #: Calculated trigger processing rate in Hz
        self._step_rate = 0

        # Thread synchronization
        #: Thread lock for safe data buffer access
        self._lock = threading.Lock()
        #: Flag indicating new trigger data is available
        self._new_data = False

        # UI components
        #: Label widget for displaying performance statistics
        self._rate_label = None
        #: Vertical cursor line marking trigger time (t=0)
        self._cursor = None
        #: Number of mathematical plot functions to evaluate
        self._no_plots = len(self._plot_funcs)

        # Everything past here reads a Qt palette or builds a legend on
        # the plot item, and a SERVER has neither -- see base/scope.py
        # for why a scope is constructed there at all.
        if self.widget is None:
            self._foreground_color = None
            self._background_color = None
            self._legend = None
            return

        from PySide6.QtGui import QPalette

        # Theme and appearance setup
        p = self.widget.palette()
        #: Foreground color extracted from system theme
        self._foreground_color = p.color(QPalette.ColorRole.WindowText)
        #: Background color extracted from system theme
        self._background_color = p.color(QPalette.ColorRole.Window)

        # More than one curve per channel needs a legend. It is drawn in
        # the plot's title row, above the curves, so it covers none: in
        # the view box it sat over the first channels' traces.
        if len(self._port_names) > 1 or len(self._plot_funcs) > 1:
            #: The legend's entries, (colour, plot expression) per plot,
            #: drawn as the plot's title once the curves exist; None for
            #: a single plot, which needs no legend.
            self._legend = []
        else:
            self._legend = None

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Initialize the widget with trigger parameters and allocate buffers.

        Sets up the trigger scope based on upstream trigger node configuration
        including timing, sampling parameters, and channel configuration.

        Args:
            data: Input data dictionary (not used in setup phase).
            port_context_in: Context information for input ports containing
                trigger timing and signal parameters.

        Returns:
            dict: Updated port context for downstream components.

        Raises:
            ValueError: If required context parameters are missing or
                       inconsistent across ports.
        """
        import pyqtgraph as pg

        # Extract and validate required context parameters
        keys = [
            Constants.Keys.SAMPLING_RATE,
            Constants.Keys.CHANNEL_COUNT,
            Constants.Keys.FRAME_SIZE,
            Trigger.Configuration.Keys.TIME_PRE,
            Trigger.Configuration.Keys.TIME_POST,
        ]
        context = {}

        # Ensure all ports have consistent parameter values
        for key in keys:
            values = {}
            for port, config in port_context_in.items():
                if key in config:
                    values[port] = config[key]

            value_list = list(values.values())

            if not all(value == value_list[0] for value in value_list[1:]):
                raise ValueError(f"{key} must be the same for all ports.")

            context[key] = value_list[0]

        # Extract validated parameters
        sampling_rate = context.get(Constants.Keys.SAMPLING_RATE)
        channel_count = context.get(Constants.Keys.CHANNEL_COUNT)
        frame_size = context.get(Constants.Keys.FRAME_SIZE)

        # Create time vector for trigger epochs
        self._t_vec = np.arange(0, frame_size) / sampling_rate
        time_pre = context[Trigger.Configuration.Keys.TIME_PRE]
        self._t_vec -= time_pre  # Adjust time vector for pre-trigger period

        # Determine visible channels (exclude hidden ones)
        hidden_channels = self.config[
            self.Configuration.EmptyableKeys.HIDDEN_CHANNELS
        ]
        self._channel_vec = [
            i for i in range(channel_count) if i not in hidden_channels
        ]
        self._channel_count = len(self._channel_vec)

        # Labels may arrive on any of the input ports.
        self._channel_labels = self._channel_labels_of_ports(port_context_in)

        # Store processing parameters
        #: Number of samples per trigger epoch
        self._frame_size = frame_size
        #: Data acquisition sampling rate in Hz
        self._sampling_rate = sampling_rate

        # Nothing from a previous run is averaged into this one.
        with self._lock:
            self._epoch_sum = {name: None for name in self._port_names}
            self._epoch_count = {name: 0 for name in self._port_names}

        # Initialize display buffers for each plot function. Full width,
        # not the visible count: the repaint indexes a plot by absolute
        # channel, and a plot whose inputs have no epoch yet is drawn
        # from this buffer.
        self._display_buffer = [
            np.zeros((frame_size, channel_count))
            for _ in range(self._no_plots)
        ]

        def generate_colors(n):
            """Generate visually distinct colors using HSV color space.

            One curve takes the theme's foreground. Several take hues
            spread around the circle, light on a dark background and
            deep on a light one: a saturated blue at 80 % value is
            near-invisible on the dark theme.
            """
            if n == 1:
                return [self._foreground_color]
            dark = self._background_color.lightness() < 128
            saturation, value = (0.65, 1.0) if dark else (0.9, 0.7)
            return [
                pg.mkColor(
                    *(
                        int(c * 255)
                        for c in colorsys.hsv_to_rgb(
                            ((i + 0.25) % n) / n, saturation, value
                        )
                    )
                )
                for i in range(n)
            ]

        #: Color palette for distinguishing multiple plot expressions:
        #: the author's, else spread around the hue circle
        authored = self.config.get(self.Configuration.EmptyableKeys.COLORS)
        self._curve_colors = (
            [pg.mkColor(c) for c in authored]
            if authored
            else generate_colors(self._no_plots)
        )

        # Initialize state variables
        #: Flag indicating new trigger data availability
        self._new_data = False
        #: Widget initialization timestamp
        self._start_time = time.time()

        return super().setup(data, port_context_in)

    def _update(self):
        """Update the visual display with new trigger epoch data.

        Called by the Qt timer to refresh the plot with latest trigger epochs.
        Handles curve creation, mathematical expression evaluation, signal
        averaging, and multi-plot visualization with color-coded legends.
        Only updates when new data is available.
        """
        import pyqtgraph as pg

        # Before the data check: a view set by control is shown on the
        # next refresh whether or not an epoch has arrived.
        self._apply_view()

        if not self._new_data:
            return

        # Set up UI elements. Note that this has to be done in the main Qt
        # thread (like this)
        ylim = (0, self._channel_count)
        if self._curves is None:

            # Create curves for each channel and plot combination
            for j in range(self._channel_count):
                for k in range(self._no_plots):
                    self.add_curve(
                        pen=pg.mkPen(color=self._curve_colors[k], width=1.5)
                    )
                    # One legend entry per plot (first channel): its
                    # label, else its expression
                    if self._legend is not None and j == 0:
                        names = (
                            self.config.get(
                                self.Configuration.EmptyableKeys.LABELS
                            )
                            or self.config[self.Configuration.Keys.PLOTS]
                        )
                        self._legend.append((self._curve_colors[k], names[k]))
            if self._legend:
                self._plot_item.setTitle(self._legend_html(), size="9pt")

            # Configure axis labels and limits
            self._refresh_axis_labels()
            self._plot_item.getAxis("bottom").enableAutoSIPrefix(False)

            # Configure channel labels on Y-axis
            ticks = [
                (
                    self._channel_count - i - 0.5,
                    self._channel_label(self._channel_vec[i]),
                )
                for i in range(self._channel_count)
            ]
            self._plot_item.getAxis("left").setTicks([ticks])
            self._plot_item.setYRange(*ylim)

            # Create time cursor at trigger point (t=0)
            self._cursor = pg.PlotCurveItem(
                pen=self._foreground_color, width=3
            )
            self._plot_item.addItem(self._cursor)
            self._cursor.setData([0] * 2, [*ylim], antialias=False)

        # Update data: evaluate mathematical expressions on the averages
        with self._lock:
            # A port that has seen no epoch has no average yet. The first
            # stimulus of a paradigm feeds one port only, so a plot that
            # needs another port keeps what it drew before.
            data = {
                name: self._epoch_sum[name] / self._epoch_count[name]
                for name in self._port_names
                if self._epoch_count[name] > 0
            }

            # Evaluate mathematical expressions for each plot
            for k in range(self._no_plots):
                arg_names = self._plot_args[k]
                if all(name in data for name in arg_names):
                    args = [data[name] for name in arg_names]
                    self._display_buffer[k] = self._plot_funcs[k](*args)
            self._new_data = False

        # Plot channel data with amplitude scaling and vertical offset
        ch_lim = self._amplitude_limit
        j = 0
        for i in range(len(self._channel_vec)):
            # Vertical offset: each channel gets its own "lane"
            d = self._channel_count - i - 0.5
            for k in range(self._no_plots):
                self._curves[j].setData(
                    self._t_vec * 1000.0,
                    (
                        self._display_buffer[k][:, self._channel_vec[i]]
                        / ch_lim
                        / 2
                        + d
                    ),
                    antialias=False,
                )
                j += 1

        # Update x-axis range with small margin
        tw = 1000.0 * self._frame_size / self._sampling_rate
        margin = tw * 0.0125
        xlim = (
            1000.0 * self._t_vec[0] - margin,
            1000.0 * self._t_vec[-1] + margin,
        )
        self._plot_item.setXRange(*xlim)

    def _legend_html(self) -> str:
        """The legend as the plot's title: a line in each curve's colour.

        The name beside it is in the theme's text colour, so it reads
        on either theme; the line says which curve it is.

        Returns:
            str: Rich text for ``PlotItem.setTitle``.
        """
        import html

        import pyqtgraph as pg

        ink = pg.mkColor(self._foreground_color).name()
        return "&nbsp;" * 4 + ("&nbsp;" * 5).join(
            f'<span style="color:{pg.mkColor(colour).name()}">'
            "&#9473;&#9473;</span>&nbsp;"
            f'<span style="color:{ink}">{html.escape(name)}</span>'
            for colour, name in self._legend
        )

    @staticmethod
    def _checked_colors(colors, plot_count: int) -> list:
        """``colors`` as kept: [] for none, else one colour per plot.

        Args:
            colors: The authored colours, or None.
            plot_count: How many plots the scope draws.

        Returns:
            list: [] or one colour per plot, each a string or a list of
            three or four numbers, as it serializes.

        Raises:
            TypeError: If colors is not a list, or a colour is neither a
                string nor three or four numbers.
            ValueError: If colors names other than one colour per plot.
        """
        if colors is None:
            return []
        if isinstance(colors, str) or not isinstance(colors, (list, tuple)):
            raise TypeError(
                f"colors must be a list, one colour per plot, not "
                f"{type(colors).__name__}."
            )
        kept = []
        for colour in colors:
            numbers = isinstance(colour, (list, tuple)) and all(
                isinstance(c, (int, float)) and not isinstance(c, bool)
                for c in colour
            )
            if isinstance(colour, str) and colour:
                kept.append(colour)
            elif numbers and len(colour) in (3, 4):
                kept.append(list(colour))
            else:
                raise TypeError(
                    f"colors[{len(kept)}] must be a string such as 'r' or "
                    f"'#ff8800', or three or four numbers, not {colour!r}."
                )
        if kept and len(kept) != plot_count:
            raise ValueError(
                f"colors names {len(kept)} colour(s) for {plot_count} "
                f"plot(s); give one per plot, in the order of plots."
            )
        return kept

    @staticmethod
    def _checked_labels(labels, plot_count: int) -> list:
        """``labels`` as kept: [] for none, else one text per plot.

        Args:
            labels: The authored legend texts, or None.
            plot_count: How many plots the scope draws.

        Returns:
            list: [] or one non-empty string per plot.

        Raises:
            TypeError: If labels is not a list of non-empty strings.
            ValueError: If labels names other than one text per plot.
        """
        if labels is None:
            return []
        if isinstance(labels, str) or not isinstance(labels, (list, tuple)):
            raise TypeError(
                f"labels must be a list, one legend text per plot, not "
                f"{type(labels).__name__}."
            )
        for i, label in enumerate(labels):
            if not isinstance(label, str) or not label:
                raise TypeError(
                    f"labels[{i}] must be a non-empty string, not {label!r}."
                )
        if labels and len(labels) != plot_count:
            raise ValueError(
                f"labels names {len(labels)} text(s) for {plot_count} "
                f"plot(s); give one per plot, in the order of plots."
            )
        return list(labels)

    @classmethod
    def _checked_amplitude_limit(cls, value):
        """``amplitude_limit`` as kept, or refused; the constructor's check."""
        value = as_number("amplitude_limit", value)
        check_bounds(
            "amplitude_limit",
            value,
            cls.MIN_AMPLITUDE_LIMIT,
            cls.MAX_AMPLITUDE_LIMIT,
            unit="uV",
        )
        return value

    @controllable
    def get_control(self) -> dict:
        """Report the view: what set_control last asked for.

        Callable from any thread, and on a scope built without Qt.

        Returns:
            ``amplitude_limit`` in microvolts.
        """
        return self._view._asdict()

    @controllable
    def set_control(self, arg: dict) -> dict:
        """Change the amplitude scale while the pipeline runs.

        Callable from any thread: the value is checked as the
        constructor checks it, then the view is replaced in one
        assignment, and the display and its axis show it on their next
        refresh. The averages are kept. The configuration keeps the
        authored value.

        Args:
            arg: The whole resulting view; the framework merges before
                calling.

        Returns:
            The view now asked for.

        Raises:
            TypeError: If the value is not a number.
            ValueError: If the value is outside its range; nothing is
                changed then.
        """
        self._view = _View(
            self._checked_amplitude_limit(arg["amplitude_limit"])
        )
        return self.get_control()

    def _apply_view(self) -> None:
        """Draw the view asked for, if it is not the one drawn. GUI thread."""
        view = self._view
        if view is self._view_drawn:
            return
        self._view_drawn = view
        self._amplitude_limit = view.amplitude_limit
        # Before the first epoch there is no axis label to restate and
        # nothing drawn to the old scale.
        if self._curves is not None:
            self._refresh_axis_labels()
            self._new_data = True

    def _refresh_axis_labels(self) -> None:
        """State the axes, the y label with the amplitude drawn."""
        amp_lim = self._amplitude_limit
        # Milliseconds, and no SI prefix: pyqtgraph would otherwise
        # label a sub-second axis "Time (s) (x0.001)"
        self.set_labels(
            x_label="Time (ms)",
            y_label=f"EEG Amplitudes (-{amp_lim} ... +{amp_lim} µV)",
        )

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Process incoming trigger epoch data and store for visualization.

        Called by the pipeline for each new trigger epoch. Adds each
        epoch to its port's running sum, from which the plots are drawn.

        Args:
            data: Dictionary containing trigger epoch arrays from connected
                ports. Each array has shape (frame_size, channels)
                representing the pre/post trigger signal segment.

        Returns:
            dict: Empty dictionary (this is a sink node with no outputs).
        """
        # Converting copies the epoch, which matters: the pipeline may
        # reuse the array it handed over.
        with self._lock:
            for name in self._port_names:
                epoch = data.get(name)
                if epoch is None or len(epoch) == 0:
                    continue
                epoch = np.array(epoch, dtype=float)
                if self._epoch_sum[name] is None:
                    self._epoch_sum[name] = epoch
                else:
                    self._epoch_sum[name] += epoch
                self._epoch_count[name] += 1
                # Signal that new data is available for display update
                self._new_data = True
