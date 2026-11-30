"""Check that a stock-firmware EV3 can be driven from the laptop over Bluetooth.

Uses LEGO's own "direct commands" protocol, so nothing needs installing on the
brick. It reports what is plugged into each port, spins each motor briefly,
reads the sensors, and times the Bluetooth round trip.

Usage:  python scripts/stock_firmware_check.py [COM8]
Needs:  pip install pyserial
"""

import struct
import sys
import time

import serial

# --- protocol constants (EV3 firmware developer kit) -----------------------
DIRECT_REPLY = 0x00
REPLY_OK = 0x02

OP_UI_READ, GET_VBATT = 0x81, 0x01
OP_INPUT_DEVICE, GET_TYPEMODE = 0x99, 0x05
OP_INPUT_READSI = 0x9D
OP_OUTPUT_TIME_SPEED = 0xAF
OP_OUTPUT_STOP = 0xA3
OP_OUTPUT_GET_COUNT = 0xB3

DEVICE_TYPES = {
    7: "large motor", 8: "medium motor", 16: "touch sensor",
    29: "colour sensor", 30: "ultrasonic sensor", 32: "gyro sensor",
    33: "infrared sensor", 125: "(unknown device)", 126: "(empty)", 127: "(port error)",
}
COLOURS = ["none", "black", "blue", "green", "yellow", "red", "white", "brown"]


def lc(value: int) -> bytes:
    """Encode an integer constant parameter."""
    if -31 <= value <= 31:
        return bytes([value & 0x3F])
    if -127 <= value <= 127:
        return bytes([0x81]) + struct.pack("<b", value)
    if -32767 <= value <= 32767:
        return bytes([0x82]) + struct.pack("<h", value)
    return bytes([0x83]) + struct.pack("<i", value)


def gv(offset: int) -> bytes:
    """Encode a reference to a global (reply) variable at a byte offset."""
    assert 0 <= offset < 32
    return bytes([0x60 | offset])


class Brick:
    def __init__(self, port: str):
        self.ser = serial.Serial(port, 115200, timeout=3)
        self.counter = 0

    def send(self, ops: bytes, reply_bytes: int = 0) -> bytes:
        """Send one direct command and return its reply variables."""
        self.counter = (self.counter + 1) & 0xFFFF
        header = struct.pack("<HB", self.counter, DIRECT_REPLY) + bytes(
            [reply_bytes & 0xFF, reply_bytes >> 8]
        )
        body = header + ops
        self.ser.write(struct.pack("<H", len(body)) + body)

        length = struct.unpack("<H", self._read(2))[0]
        reply = self._read(length)
        counter, status = struct.unpack("<HB", reply[:3])
        if counter != self.counter:
            raise IOError(f"reply counter {counter} != sent {self.counter}")
        if status != REPLY_OK:
            raise IOError(f"brick returned error status 0x{status:02x}")
        return reply[3:]

    def _read(self, n: int) -> bytes:
        data = self.ser.read(n)
        if len(data) != n:
            raise TimeoutError("no reply from brick (is it on, with Bluetooth enabled?)")
        return data

    def battery_volts(self) -> float:
        return struct.unpack("<f", self.send(bytes([OP_UI_READ, GET_VBATT]) + gv(0), 4))[0]

    def device_type(self, port_no: int) -> int:
        """port_no: 0-3 for sensor ports 1-4, 16-19 for motor ports A-D."""
        ops = bytes([OP_INPUT_DEVICE, GET_TYPEMODE]) + lc(0) + lc(port_no) + gv(0) + gv(1)
        return self.send(ops, 2)[0]

    def read_sensor(self, port_no: int, mode: int) -> float:
        ops = bytes([OP_INPUT_READSI]) + lc(0) + lc(port_no) + lc(0) + lc(mode) + gv(0)
        return struct.unpack("<f", self.send(ops, 4))[0]

    def tacho(self, motor: int) -> int:
        """motor: 0-3 for A-D. Returns degrees turned since power-on."""
        ops = bytes([OP_OUTPUT_GET_COUNT]) + lc(0) + lc(motor) + gv(0)
        return struct.unpack("<i", self.send(ops, 4))[0]

    def run_timed(self, motor: int, speed: int, ms: int) -> None:
        """Run a motor for a fixed time. The brick stops it by itself afterwards,
        so a dropped Bluetooth link can't leave it spinning."""
        ops = (bytes([OP_OUTPUT_TIME_SPEED]) + lc(0) + lc(1 << motor) + lc(speed)
               + lc(0) + lc(ms) + lc(0) + lc(1))
        self.send(ops)

    def stop_all(self) -> None:
        self.send(bytes([OP_OUTPUT_STOP]) + lc(0) + lc(0x0F) + lc(1))


def main() -> None:
    port = sys.argv[1] if len(sys.argv) > 1 else "COM8"
    print(f"Connecting to {port}...")
    brick = Brick(port)

    try:
        print(f"Battery: {brick.battery_volts():.2f} V\n")

        # 1. What is plugged in where
        print("Ports:")
        motors, sensors = [], {}
        for i, name in enumerate("ABCD"):
            t = brick.device_type(16 + i)
            print(f"  {name}: {DEVICE_TYPES.get(t, f'type {t}')}")
            if t in (7, 8):
                motors.append(i)
        for i in range(4):
            t = brick.device_type(i)
            print(f"  {i + 1}: {DEVICE_TYPES.get(t, f'type {t}')}")
            if t in (16, 29, 32, 30):
                sensors[t] = i

        # 2. Round-trip latency
        samples = []
        for _ in range(20):
            start = time.perf_counter()
            brick.battery_volts()
            samples.append((time.perf_counter() - start) * 1000)
        samples.sort()
        print(f"\nBluetooth round trip (20 reads): median {samples[10]:.0f} ms, "
              f"min {samples[0]:.0f} ms, max {samples[-1]:.0f} ms")

        # 3. Spin each motor briefly and confirm it actually turned
        print("\nMotors (each runs for 0.5 s):")
        for m in motors:
            before = brick.tacho(m)
            brick.run_timed(m, 30, 500)
            time.sleep(0.8)
            turned = brick.tacho(m) - before
            verdict = "OK" if abs(turned) > 20 else "DID NOT TURN"
            print(f"  {'ABCD'[m]}: turned {turned} degrees  {verdict}")

        # 4. Live sensor readout so you can poke them
        if sensors:
            print("\nLive sensors for 15 s: press the touch sensor, rotate the gyro,"
                  " hold colours under the colour sensor.")
            end = time.time() + 15
            while time.time() < end:
                parts = []
                if 16 in sensors:
                    pressed = brick.read_sensor(sensors[16], 0) > 0.5
                    parts.append(f"touch: {'PRESSED' if pressed else 'up':7}")
                if 32 in sensors:
                    parts.append(f"gyro: {brick.read_sensor(sensors[32], 0):6.0f} deg")
                if 29 in sensors:
                    raw = brick.read_sensor(sensors[29], 2)
                    # NaN while the sensor is still switching mode
                    c = int(raw) if raw == raw else -1
                    parts.append(f"colour: {COLOURS[c] if 0 <= c < 8 else '...':6}")
                if 30 in sensors:
                    parts.append(f"distance: {brick.read_sensor(sensors[30], 0):5.1f} cm")
                print("  " + "   ".join(parts), end="\r", flush=True)
                time.sleep(0.1)
            print()

        print("\nDone.")
    finally:
        try:
            brick.stop_all()
        finally:
            brick.ser.close()


if __name__ == "__main__":
    main()
