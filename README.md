# Reboot3

Turn the EV3 in your cupboard into an AI robot that sees.

Clip a phone onto an EV3 rover, type *"find the red brick and bring it to the box"*, and the
robot plans, drives, looks and tries again until it's done. It runs on a laptop, works with
Claude or a free local model, and needs no new hardware.

> **Status: early development (Phase 1).** Nothing here works end to end yet. Watch the repo
> to follow along.

## Why

LEGO retired the EV3 in 2022, but thousands of them still sit in schools, FLL clubs and
bedrooms. Reboot3 gives them a new job: an agent that can drive the robot, read its sensors
and see through a camera, so an old classroom set becomes an AI lab.

**Nothing to install on the brick.** Reboot3 talks to the stock LEGO firmware over Bluetooth
using LEGO's own direct-command protocol, so a brick straight out of the cupboard works.
(A [Pybricks](https://pybricks.com) backend may follow for robots that need fast on-brick
control loops.)

## How it works

```
 phone camera ──WebRTC──┐
                        ▼
  you ──"fetch the red brick"──▶  agent (Claude or local model)
                                     │  tool calls: drive, turn, grab, look, read sensors
                                     ▼
                               bridge (laptop) ──Bluetooth──▶ EV3 on stock firmware
                                 (speed caps, timed moves,
                                  stop-all, battery checks)
```

1. **Brick driver:** a Python library that drives motors and reads sensors over Bluetooth,
   with safety built in: every move is timed so the brick stops itself if the link drops,
   speeds are capped, and there is one call to stop everything.
2. **Bridge:** exposes the driver to the agent and the browser studio.
3. **Eyes:** a phone camera streamed to the laptop, where detection runs.
4. **Agent:** turns plain-language tasks into tool calls, checking sensor feedback as it goes.
   Also available as an MCP server.
5. **Evaluation:** every task runs as a repeatable trial, so models can be compared on
   success rate, time and cost.

## Roadmap

- **Phase 1: MVP.** Runtime, bridge, an agent with 5–6 tools, the phone camera, one
  mission ("fetch the red brick") on the standard EV3 Education driving base, and an
  evaluation of Claude against a local model.
- **Phase 2: open-source launch.** A browser studio (telemetry, manual drive, replay of the
  agent's reasoning), docs and setup guides.
- **Phase 3: classrooms.** Multiple robots, a teacher dashboard, a mission library.

## Hardware

Developed on the EV3 Education core set (45544) in the Robot Educator wiring: medium motor
on A, large motors on B (left) and C (right), touch on 1, gyro on 2, colour on 3. The
ultrasonic sensor is optional. Any Android or iOS phone works as the camera.

## Try it now

Pair the brick with your computer over Bluetooth, find its COM port, then:

```
pip install -e .
python scripts/stock_firmware_check.py COM8   # what's plugged in, motor test, latency
python scripts/drive.py COM8                  # drive with the arrow keys
python scripts/drive.py --fake                # same, with a simulated robot
```

The check script lists what is plugged into each port, spins each motor briefly, times the
Bluetooth round trip (about 28 ms median on our brick) and shows live sensor readings.

In code:

```python
from reboot3.brick import EV3Brick

with EV3Brick.connect("COM8") as robot:
    robot.drive(200)          # mm forward
    robot.turn(90)            # degrees, positive = right
    robot.move_arm(45)
    print(robot.colour(), robot.heading())
```

Run the tests with `pytest`.

## License

MIT. See [LICENSE](LICENSE).

LEGO, Mindstorms and EV3 are trademarks of the LEGO Group, which does not sponsor or endorse
this project.
