"""Which amplifier a node opens when it is not told: its favourite.

The last unit of a kind that opened is that kind's favourite, kept per
user so that it outlives the process: in ``gp.Settings`` on macOS and
Linux, in the user's own file on Windows (D-NODE-87). An amplifier node
given no serial opens the favourite where it is available; else the one
unit of its kind that is; else it refuses, naming what it found, rather
than taking whichever answered first (D-NODE-77). A serial given
explicitly is opened as before, and becomes the favourite once it opens.

A kind is a node class -- ``BCICore``, ``GNautilus``, ``GHIamp``,
``GUSBamp``, ``HybridBlack`` -- named by its ``FAVOURITE_KIND``, so an
alias such as ``BCICore8`` shares its parent's favourite.
"""

from __future__ import annotations

import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, List, Optional
from xml.dom import minidom

#: The settings key of a kind's favourite. A key is an XML element name in
#: the settings file, so it holds letters, digits and underscores only.
_KEY = "FavouriteAmplifier_{kind}"

#: A Windows user's favourites: this machine's units, in their own file.
_USER_FILE = "favourites.xml"


class AmbiguousAmplifierError(RuntimeError):
    """Several units of a kind are available and none is the favourite.

    Attributes:
        kind: The node class's favourite kind, such as ``"BCICore"``.
        available: The serials found, in the order they were found.
        favourite: The kind's favourite, or None where none is known.
    """

    def __init__(
        self, kind: str, available: List[str], favourite: Optional[str]
    ):
        self.kind = kind
        self.available = list(available)
        self.favourite = favourite
        if favourite:
            last = f"the last one opened, {favourite}, is not among them"
        else:
            last = "none of them has been opened here before"
        super().__init__(
            f"Which {kind} amplifier to open is ambiguous: "
            f"{len(self.available)} are available "
            f"({', '.join(self.available)}), and {last}. Pass serial=... "
            f"to choose one; the one that opens becomes the one taken "
            f"by default."
        )


class _UserStore(dict):
    """A Windows user's favourites, in a file of their own.

    Only the shape of ``gp.Settings`` this module uses: ``file_path``, and
    item access holding what this process remembered.

    Args:
        file_path: The file, or None where no folder could be named: the
            favourites are then this process's only.
    """

    def __init__(self, file_path: Optional[Path]):
        super().__init__()
        self.file_path = file_path

    def write(self) -> None:
        """Keep nothing: reached only where there is no file."""


_user_store: Optional[_UserStore] = None


def _user_file() -> Optional[Path]:
    """Where a Windows user's favourites live.

    ``GPYPE_SETTINGS_DIR`` where it is set, as for ``gp.Settings``: a
    directory someone chose holds everything g.Pype keeps. Otherwise the
    user's ``%LOCALAPPDATA%/gtec/gPype``. Local, not roaming: a favourite
    names a unit beside this machine, and a roaming profile would carry
    it to a machine that has others.

    Returns:
        The file's path, whether or not it exists yet; None where the
        environment names no home at all.
    """
    if "GPYPE_SETTINGS_DIR" in os.environ:
        return Path(os.environ["GPYPE_SETTINGS_DIR"]) / _USER_FILE
    local = os.environ.get("LOCALAPPDATA")
    try:
        base = Path(local) if local else Path.home() / "AppData" / "Local"
    except (KeyError, OSError, RuntimeError):
        # Path.home() raises where nothing names a home: a launcher that
        # passed a cut-down environment.
        return None
    return base / "gtec" / "gPype" / _USER_FILE


def _settings():
    """The store. A function, so a test can stand in for it.

    ``gp.Settings`` on macOS and Linux, where it is the user's own. On
    Windows it is the machine's, under ``%PROGRAMDATA%``: every account
    would share one favourite, and one that may not write there would
    keep none. A Windows user's favourites are their own file instead
    (D-NODE-87).
    """
    if sys.platform != "win32":
        from ....common.settings import Settings

        return Settings
    global _user_store
    path = _user_file()
    if _user_store is None or _user_store.file_path != path:
        _user_store = _UserStore(path)
    return _user_store


def _read_entry(path: Path, key: str) -> Optional[str]:
    """The key's text as the settings file holds it now.

    Read from the file, not from ``gp.Settings``: that is this process's
    snapshot from import, which misses what another process saved since,
    and converts text that reads as a number.

    Args:
        path: The settings file.
        key: The element name.

    Returns:
        The text, or None where the file or the entry is absent.
    """
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    element = root.find(key)
    return None if element is None else (element.text or "").strip()


def _write_entry(
    path: Path, key: str, value: str, replace_unreadable: bool = False
) -> None:
    """Set one entry in the settings file, and leave every other as it is.

    Not ``gp.Settings.write()``, which writes this process's snapshot
    back: an entry another process saved since import would be lost, and
    an all-digit OSCAR key would lose its leading zeros. The file is read
    just before it is replaced, and replaced whole, so no reader sees it
    half written.

    Args:
        path: The settings file.
        key: The element name.
        value: Its new text.
        replace_unreadable: Start afresh where the file is not XML. For a
            file that holds favourites only, which this module can always
            write again; never for the file behind ``gp.Settings``.

    Raises:
        OSError: If the file cannot be written.
        ET.ParseError: If the file holds something other than XML and
            *replace_unreadable* is false; replacing it would lose
            whatever it held.
    """
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        if not replace_unreadable:
            raise
        # Emptied by a crash between write and flush, say: left as it
        # was, it would refuse every favourite for good.
        root = ET.Element("Settings")
    except FileNotFoundError:
        root = ET.Element("Settings")
        # A Windows user's file is the first thing g.Pype keeps there.
        path.parent.mkdir(parents=True, exist_ok=True)
    element = root.find(key)
    if element is None:
        element = ET.SubElement(root, key)
    element.text = value
    # Indentation is re-made below; kept, it would grow on every write.
    root.text = None
    for child in root:
        child.tail = None
    text = minidom.parseString(ET.tostring(root, "utf-8")).toprettyxml(
        indent="  "
    )
    handle, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=path.name, suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def favourite(kind: str) -> Optional[str]:
    """Return the kind's favourite serial, or None where none is known.

    Args:
        kind: The node class's ``FAVOURITE_KIND``.

    Returns:
        The serial last opened for this kind, or None.
    """
    key = _KEY.format(kind=kind)
    try:
        settings = _settings()
        path = getattr(settings, "file_path", None)
        value = _read_entry(Path(path), key) if path is not None else None
        # Indexed, never .get(): _Settings.get() is its singleton accessor.
        if value is None and key in settings:
            value = settings[key]
    except Exception:  # noqa: BLE001 - an unreadable store knows nothing
        return None
    if value is None or value == "":
        return None
    return str(value)


def remember(kind: str, serial: Optional[str]) -> None:
    """Make *serial* the kind's favourite. Never raises.

    An open that succeeded must not fail over a store that cannot be
    written: a folder that cannot be created, a file another program
    holds, a settings file that is not XML.

    Args:
        kind: The node class's ``FAVOURITE_KIND``.
        serial: The serial of the unit that opened.
    """
    if not serial:
        return
    try:
        if favourite(kind) == str(serial):
            return
        settings = _settings()
        key = _KEY.format(kind=kind)
        # This process's gp.Settings shows it too.
        settings[key] = str(serial)
        path = getattr(settings, "file_path", None)
        if path is not None:
            _write_entry(
                Path(path),
                key,
                str(serial),
                replace_unreadable=isinstance(settings, _UserStore),
            )
        else:
            # Settings held in memory, or a test's store: kept by itself.
            settings.write()
    except Exception:  # noqa: BLE001 - see above
        pass


def choose(kind: str, available: Iterable[str]) -> Optional[str]:
    """Pick the unit to open from those available.

    The favourite where it is available; else the only unit; else
    refused. Nothing available returns None, so that the node reports an
    absent amplifier in its own words, as it did before.

    Args:
        kind: The node class's ``FAVOURITE_KIND``.
        available: The serials of the units that could be opened now.

    Returns:
        The serial to open, or None where nothing is available.

    Raises:
        AmbiguousAmplifierError: If two or more are available and the
            favourite is not among them.
    """
    found = list(dict.fromkeys(str(serial) for serial in available))
    if not found:
        return None
    known = favourite(kind)
    if known in found:
        return known
    if len(found) == 1:
        return found[0]
    raise AmbiguousAmplifierError(kind, found, known)


def gds_available(device_type: str) -> List[str]:
    """The serials of the GDS units of one type that are free to open.

    A unit another session holds is not available: opening it is refused.

    Args:
        device_type: The name of a gtec_gds device type constant, such as
            ``"DEVICE_TYPE_GNAUTILUS"``.

    Returns:
        The serials, in the order the device service lists them.
    """
    from gtec_gds.lib.constants import Constants
    from gtec_gds.lib.gtec_gds_wrapper import ConnectedDevices

    wanted = getattr(Constants, device_type)
    return [
        str(serial)
        for serial, kind, in_use in ConnectedDevices()
        if kind == wanted and not in_use
    ]
