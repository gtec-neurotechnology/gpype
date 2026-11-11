from __future__ import annotations

from typing import Optional

import numpy as np

from ...common._private import channels
from ...common.constants import Constants
from ...common.montage import Montage
from ..core.io_node import IONode

#: Default input port identifier
PORT_IN = Constants.Defaults.PORT_IN
#: Default output port identifier
PORT_OUT = Constants.Defaults.PORT_OUT
#: Context key for what each signal channel measures
_TYPES = Constants.Keys.CHANNEL_TYPES


class ChannelLabeler(IONode):
    """Says what each channel is, without touching the data.

    Only some sources can name their own channels, and none of them can
    know what a user has wired downstream. Without names a recording
    lands as Ch01..ChNN and a stream goes out unnamed, which is a problem
    on analysis day rather than on recording day.

    It also carries roles, which say how a channel must be treated rather
    than what it is. Marking the extra channels an amplifier appends --
    a digital input as a trigger, an accelerometer as auxiliary, a link
    quality as quality -- is what stops a filter from smearing them.

    And types, which say what a signal channel measures: an ECG or EMG
    electrode marked as such is left out of OSCAR and a common average,
    which act on EEG. A signal channel without a type counts as EEG.

    And it carries units: the other route a stream's physical unit
    reaches the context by, beside an amplifier source declaring its
    own. A ``Generator``, a foreign LSL stream, or an amplifier this
    package does not yet cover can be told what it measures, and units
    given here override whatever the input already declared -- the
    author is asserting ground truth, not merely filling a gap.

    The data passes through untouched; only the description changes.
    """

    #: At most one of these -- "Give either a montage or labels, not
    #: both". Distinct from ONE_OF: both may be absent, so this is not a
    #: requirement, only an exclusion.
    AT_MOST_ONE_OF = (("montage", "labels"),)

    class Configuration(IONode.Configuration):
        """Configuration class for ChannelLabeler parameters."""

        class Keys(IONode.Configuration.Keys):
            """Configuration keys for ChannelLabeler settings."""

            pass

        class OptionalKeys(IONode.Configuration.OptionalKeys):
            """Optional configuration keys."""

            #: Electrode labels, one per channel
            LABELS = "labels"
            #: Per-channel roles, one per channel
            ROLES = "roles"
            #: Electrode system the labels come from
            SYSTEM = "system"
            #: Physical unit, one per channel
            UNITS = "units"
            #: What each signal channel measures, one per channel
            TYPES = "types"

    def __init__(
        self,
        labels: Optional[list] = None,
        roles: Optional[list] = None,
        montage: Optional[Montage] = None,
        units: Optional[list] = None,
        types: Optional[list] = None,
        **kwargs,
    ):
        """Initialize the channel labeler.

        Args:
            labels: One name per channel, e.g. ``["C3", "Cz", "C4"]``.
            roles: One role per channel, from Constants.ChannelRoles.
                Channels left unnamed here count as measured signal.
            montage: A Montage to take the labels from, as an alternative
                to passing them directly.
            units: One physical unit per channel, e.g. ``["uV", "uV"]``;
                None for a channel with none. Overrides whatever the
                input already declared, rather than only filling a gap.
            types: One type per channel, from Constants.ChannelTypes,
                e.g. ``["eeg", "eeg", "ecg", None]``; None for a
                non-signal channel. Overrides the input's types.
            **kwargs: Additional arguments for the parent IONode.

        Raises:
            ValueError: If both a montage and labels are given, if any
                list is empty, if a role or a type is not a known one,
                or if a type is given for a channel whose role is not
                signal.
        """
        if montage is not None:
            if labels is not None:
                raise ValueError("Give either a montage or labels, not both.")
            labels = list(montage.labels)

        if labels is not None:
            if not labels:
                raise ValueError("labels must not be empty.")
            labels = [str(label) for label in labels]
            kwargs.setdefault(self.Configuration.OptionalKeys.LABELS, labels)
        if roles is not None:
            if not roles:
                raise ValueError("roles must not be empty.")
            known = {
                getattr(Constants.ChannelRoles, name)
                for name in dir(Constants.ChannelRoles)
                if not name.startswith("_")
            }
            unknown = sorted(set(roles) - known)
            if unknown:
                raise ValueError(
                    f"Unknown channel role(s) {unknown}. Known roles: "
                    f"{sorted(known)}"
                )
            kwargs.setdefault(self.Configuration.OptionalKeys.ROLES, roles)
        if montage is not None:
            kwargs.setdefault(
                self.Configuration.OptionalKeys.SYSTEM, montage.system
            )
        if units is not None:
            if not units:
                raise ValueError("units must not be empty.")
            kwargs.setdefault(self.Configuration.OptionalKeys.UNITS, units)
        if types is not None:
            types = channels.check_types(types)
            if roles is not None:
                self._check_typed_roles(types, roles)
            kwargs.setdefault(self.Configuration.OptionalKeys.TYPES, types)

        super().__init__(**kwargs)

    @staticmethod
    def _check_typed_roles(types: list, roles: list) -> None:
        """Refuse a type on a channel whose role is not signal.

        Args:
            types: One type per channel, or None.
            roles: One role per channel.

        Raises:
            ValueError: If a typed channel is not a signal channel.
        """
        misplaced = [
            f"channel {index} ({role})"
            for index, (kind, role) in enumerate(zip(types, roles))
            if kind is not None and role != Constants.ChannelRoles.SIGNAL
        ]
        if misplaced:
            raise ValueError(
                f"A type says what a signal channel measures; "
                f"{', '.join(misplaced)} is not one. Give it None."
            )

    def setup(
        self, data: dict[str, np.ndarray], port_context_in: dict[str, dict]
    ) -> dict[str, dict]:
        """Attach the description to the output context.

        Args:
            data: Initial data dictionary.
            port_context_in: Input port contexts.

        Returns:
            Output port contexts carrying the description.

        Raises:
            ValueError: If a supplied list does not match the channel
                count, which would describe channels that do not exist.
        """
        port_context_out = super().setup(data, port_context_in)
        opt = self.Configuration.OptionalKeys

        context = port_context_in[PORT_IN]
        count = channels.channel_count(context)
        labels = self.config.get(opt.LABELS)
        roles = self.config.get(opt.ROLES)
        units = self.config.get(opt.UNITS)
        types = self.config.get(opt.TYPES)

        for name, value in (
            ("labels", labels),
            ("roles", roles),
            ("units", units),
            ("types", types),
        ):
            if value is not None and len(value) != count:
                raise ValueError(
                    f"{name} has {len(value)} entries but the input has "
                    f"{count} channel(s)."
                )

        if roles is None:
            roles = channels.roles_of(context)
        if types is not None:
            self._check_typed_roles(types, roles)
        else:
            # The input's, rebuilt against the roles given here, so a
            # channel made a trigger loses the type it had as a signal.
            types = channels.types_of(context)
            if types is None and context.get(_TYPES) is not None:
                port_context_out[PORT_OUT][_TYPES] = None

        port_context_out[PORT_OUT].update(
            channels.describe(
                list(roles),
                list(labels) if labels else None,
                self.config.get(opt.SYSTEM),
                list(types) if types is not None else None,
            )
        )
        if units is not None:
            # An explicit override, not merely a fill-in: the author is
            # asserting ground truth for every channel this node
            # touches, so it replaces whatever the input declared.
            port_context_out[PORT_OUT][Constants.Keys.CHANNEL_UNITS] = list(
                units
            )
        return port_context_out

    def step(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Pass the frame through unchanged.

        Args:
            data: Input frame.

        Returns:
            The same frame on the output port.
        """
        return {PORT_OUT: data[PORT_IN]}
