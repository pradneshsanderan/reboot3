# Reboot3

Turn the EV3 in your cupboard into an AI robot that sees.

Clip a phone onto an EV3 rover, type *"find the red brick and stop next to it"*, and the
robot looks, turns, drives and looks again until it's there. It runs on a laptop, works with
Claude or a free local model, and needs no new hardware.

> **Status: Phase 1, working end to end.** On the real robot, Claude (through MCP) found a
> red brick about 1.5 m away and stopped 196 mm from it, then drove back to its start. An
> evaluation comparing Claude with local models over repeated real-robot and simulator runs
> is under way; results will appear here.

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
   speeds are capped, forward drives stop short of anything the ultrasonic sees, and there
   is one call to stop everything. It reads the wiring from the brick.
2. **Bridge:** exposes the driver to the agent and the browser studio.
3. **Eyes:** a phone camera streamed to the laptop, where detection runs. For now this is
   the Android "IP Webcam" app over Wi-Fi; our own WebRTC page comes later.
4. **Map:** tracks where the robot has been from its wheel counts and gyro, and draws the
   path, ultrasonic hits and brick sightings on a live top-down map.
5. **Agent:** turns plain-language tasks into tool calls, checking sensor feedback as it goes.
   Also available as an MCP server.
6. **Evaluation:** every task runs as a repeatable trial, so models can be compared on
   success rate, time and cost.

## Roadmap

- **Phase 1: MVP.** Runtime, bridge, an agent with 5–6 tools, the phone camera, a live
  map, one mission ("find the red brick and stop next to it") on the EV3 Education
  driving base, and an evaluation of Claude against a local model.
- **Phase 2: open-source launch.** A browser studio (telemetry, manual drive, replay of the
  agent's reasoning), docs and setup guides.
- **Phase 3: classrooms.** Multiple robots, a teacher dashboard, a mission library.

## Hardware

Developed on the EV3 Education core set (45544) driving base, with the large motors on A
(left) and B (right), the ultrasonic sensor on 1 and the gyro on 2, and an Android phone
clipped on, tilted down at the floor. The wiring is read from the brick, so the Robot
Educator layout (B/C, touch, colour, arm) works too: the two large motors drive the
wheels, the lower-lettered one on the left. Every sensor is optional.

## Try it now

Pair the brick with your computer over Bluetooth, find its COM port, then:

```
pip install -e .[vision]
python scripts/stock_firmware_check.py COM8   # what's plugged in, motor test, latency
python scripts/drive.py COM8                  # drive with the arrow keys, live map
python scripts/drive.py --fake                # same, with a simulated robot
```

The check script lists what is plugged into each port, spins each motor briefly, times the
Bluetooth round trip (about 28 ms median on our brick) and shows live sensor readings.

### The camera

Install the Android app "IP Webcam", set its video resolution to 640x480 and start the
server. With the phone and laptop on the same Wi-Fi:

```
python scripts/look.py http://<phone-ip>:8080 --rotate 90   # live view + red-brick detection
python scripts/drive.py COM8 --camera                       # drive with camera and map side by side
```

`--rotate` fixes a phone mounted sideways (clockwise degrees). look.py saves the address,
rotation and floor calibration to `camera.json`, so later runs just need `--camera`.
To calibrate the floor, measure the lens height, put the brick a known distance ahead and
run `look.py --height <mm> --distance <mm>`, then press C.

Every drive saves its moves (`moves.jsonl`) and the final map (`map.png`) to `runs/`.

In code:

```python
from reboot3.brick import EV3Brick

with EV3Brick.connect("COM8") as robot:
    robot.drive(200)          # mm forward
    robot.turn(90)            # degrees, positive = right
    print(robot.distance_mm(), robot.heading())   # ultrasonic, gyro
```

With a map and the camera:

```python
from reboot3.map import Tracker
from reboot3.eyes import IPWebcam, find_red_brick

with EV3Brick.connect("COM8") as robot, IPWebcam("http://192.168.0.207:8080", 90) as cam:
    t = Tracker(robot)            # drive through the tracker to map the moves
    t.drive(300)
    t.turn(-45)
    brick = find_red_brick(cam.read().image)
    print(t.pose, brick.describe() if brick else "no brick")
```

### The agent

An AI model drives the robot through seven tools: `look`, `scan`, `drive`, `turn`,
`where_am_i`, `stop` and `mission_done` (`reboot3/agent/tools.py`). Every agent gets the
same tools, limits (500 mm per drive, 180° per turn, forward drives stop 150 mm short of
anything the ultrasonic sees) and mission text. Each run logs to
`runs/agent_<time>_<agent>/` (`steps.jsonl`, photos, `map.png`, `summary.json`), so runs can
be compared.

```
pip install -e .[vision,agent]
```

**Claude Code.** `.mcp.json` registers two MCP servers: `robot` (the real robot on COM8,
camera from `camera.json`) and `robot-sim` (simulated robot and camera). Open Claude Code in
this folder, approve the servers, then ask it to run the `find_brick` prompt or just say
"find the red brick and stop next to it". The brick is only connected on the first tool call.

**Local models (Ollama).** Install [Ollama](https://ollama.com), pull a model that supports
tool calling, then:

```
ollama pull qwen2.5:7b
python scripts/agent_ollama.py --sim                       # simulated robot
python scripts/agent_ollama.py --port COM8 --model qwen2.5:7b
python scripts/agent_ollama.py --sim --host http://<phone-ip>:11434 --model qwen2.5:1.5b
```

`--host` points at any machine running Ollama, such as a phone running it in Termux.

Run the tests with `pytest`.

## License

MIT. See [LICENSE](LICENSE).

LEGO, Mindstorms and EV3 are trademarks of the LEGO Group, which does not sponsor or endorse
this project.
