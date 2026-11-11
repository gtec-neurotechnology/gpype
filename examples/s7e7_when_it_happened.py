"""Season 7, Episode 7: an event placed when it happened, not on arrival."""

import threading
import time

import numpy as np

import gpype as gp

RATE = 250
DELAY = 0.020  # how long a record takes to reach the host, in seconds
FIXATIONS = 4


class Tracker:
    """A simulated eye tracker: a clock of its own, records that come late."""

    def __init__(self):
        self.listeners = []
        self._origin = time.perf_counter() - 1000.0  # the device's epoch

    def counter(self):
        return time.perf_counter() - self._origin

    def run(self):
        for code in range(1, FIXATIONS + 1):
            time.sleep(0.3)
            tick = self.counter()  # the fixation, on the tracker's clock
            time.sleep(DELAY)  # the record on its way to the host
            for listener in list(self.listeners):
                listener(code, tick)


TRACKER = Tracker()


class Fixations(gp.Marker):
    """The tracker's fixations, each placed at the tracker's own instant."""

    refused = 0

    def start(self):
        super().start()
        # A driver would open the device here. One offset, measured once:
        # reading both clocks for every record would make each stamp
        # depend on when this thread got to run.
        self._clock = gp.ClockOffset(TRACKER.counter)
        TRACKER.listeners.append(self._on_record)

    def stop(self):
        if self._on_record in TRACKER.listeners:
            TRACKER.listeners.remove(self._on_record)
        super().stop()

    def _on_record(self, code, tick):
        try:
            self.emit(code, observed_at=self._clock.stamp(tick))
        except ValueError as error:  # too old for the margin: say so
            self.refused += 1
            self.log(str(error), type=gp.Constants.LogTypes.WARNING)


if __name__ == "__main__":

    p = gp.Pipeline()
    p.event_margin_ms = 100  # room for DELAY and a slow host
    eeg = gp.Generator(sampling_rate=RATE, channel_count=1, frame_size=4,
                       signal_frequency=10, name="eeg")
    fixations = Fixations(name="fixations")
    arrival = gp.Marker(name="arrival")  # the same records, on arrival
    router = gp.Router(input_channels=[[0], [0], [0]])
    collector = gp.Collector()
    p.connect(eeg, router["in1"])
    p.connect(fixations, router["in2"])
    p.connect(arrival, router["in3"])
    p.connect(router, collector)

    # 1. Run while the tracker reports; each record is also marked as it
    #    arrives, by a plain Marker.
    p.start()
    TRACKER.listeners.append(lambda code, tick: arrival.emit(code))
    device = threading.Thread(target=TRACKER.run)
    device.start()
    device.join()

    # 2. An instant older than the event margin cannot reach its sample.
    try:
        fixations.emit(9, observed_at=gp.stamp_clock() - 0.2)
    except ValueError as error:
        refusal = error

    time.sleep(0.3)
    p.stop()
    p.close()

    # 3. Each fixation, on the tracker's instant and on arrival.
    data = collector.result.data
    for code in range(1, FIXATIONS + 1):
        placed = np.flatnonzero(data[:, 1] == code)
        arrived = np.flatnonzero(data[:, 2] == code)
        if len(placed):
            print(f"fixation {code}: row {placed[0]}, "
                  f"on arrival row {arrived[0]}")
    print(f"refused while running: {fixations.refused}")
    print(f"refused: {refusal}")
