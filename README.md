# Reboot3

[![tests](https://github.com/pradneshsanderan/reboot3/actions/workflows/tests.yml/badge.svg)](https://github.com/pradneshsanderan/reboot3/actions/workflows/tests.yml)

Turn the EV3 in your cupboard into an AI robot that sees.

<table>
  <tr>
    <td width="50%"><img src="docs/robot.jpg" alt="A LEGO EV3 driving base"></td>
    <td width="50%"><img src="docs/real-run-map.png" alt="Map of a real run: Claude Opus scans, turns, drives, looks again and stops next to the red brick"></td>
  </tr>
  <tr>
    <td><sub>Placeholder: a stock EV3 photo. A photo of the Reboot3 robot with its phone camera is coming.</sub></td>
    <td><sub>A real run (Claude Opus, trial 6): the path from the start (green), the brick sightings (red) and where it stopped, 26 s and 11 tool calls.</sub></td>
  </tr>
</table>

### Highlights

- **20/20 missions on the real robot.** Claude Haiku and Claude Opus each went 10/10, stopping a median 215 mm and 235 mm from the brick.
- **Tool design beat model size.** With a camera that over-reads distance, taking away the 500 mm drive cap dropped Claude Opus from **20/20 to 3/20** (controlled test in the simulator).
- **392 seeded trials** across 5 models (Claude Opus, Sonnet and Haiku, plus Llama 3.2 3B and Qwen 3 4B running locally), on three simulator levels and the real robot.
- **Built with** **Python**, **OpenCV**, **NumPy**, the **Model Context Protocol (MCP)**, **Ollama**, **Claude Code**, LEGO's **Bluetooth** direct-command protocol, **pytest** (102 tests) and **GitHub Actions**.

Clip a phone onto an EV3 rover, type *"find the red brick and stop next to it"*, and the
robot looks, turns, drives and looks again until it's there. It runs on a laptop, works with
Claude or a free local model, and needs no new hardware.

> **Status: Phase 1 complete, still in active development.** The agent completes its first
> mission on real hardware: Claude Haiku and Claude Opus each went **10/10 on the real
> robot**. They were evaluated alongside local models over ~370 simulator trials, including
> a controlled test showing that the tool design, more than the model, is what keeps the
> agent reliable when the camera misjudges distance. See [Results](#results) and
> [Currently working on](#currently-working-on).

## Why

LEGO retired the EV3 in 2022, but thousands of them still sit in schools, FLL clubs and
bedrooms. Reboot3 gives them a new job: an agent that can drive the robot, read its sensors
and see through a camera, so an old classroom set becomes an AI lab.

**Nothing to install on the brick.** Reboot3 talks to the stock LEGO firmware over Bluetooth
using LEGO's own direct-command protocol, so a brick straight out of the cupboard works.

## How it works

```mermaid
flowchart TD
    phone["Phone camera<br/>IP Webcam over Wi-Fi"] --> eyes["Laptop: red-brick detector + floor model<br/>pixel → distance, bearing"]
    mission(["find the red brick"]) --> agent
    eyes --> agent["Agent<br/>Claude via MCP, or a local model via Ollama"]
    agent -- "7 tools: look, scan, drive, turn,<br/>where_am_i, stop, mission_done" --> safety["Safety layer + map tracker<br/>bounded moves, speed caps, stall and obstacle stops"]
    safety -- "Bluetooth direct commands" --> ev3["EV3 on stock firmware"]
```

1. **Brick driver** (`reboot3/brick`): Python over LEGO's direct-command protocol. It reads
   the wiring from the brick, and every move is a bounded step the brick finishes on its own.
2. **Eyes** (`reboot3/eyes`): the phone camera (Android "IP Webcam" over Wi-Fi), an OpenCV
   red-brick detector, and a calibrated floor model that turns a pixel into a distance and
   bearing.
3. **Map** (`reboot3/map`): dead reckoning from wheel counts and the gyro, drawn top-down with
   the path, ultrasonic hits and brick sightings.
4. **Agent** (`reboot3/agent`): seven tools, each one small, bounded action that reports what
   really happened. The same tools are served to Claude Code as an MCP server and to local
   models through Ollama.
5. **Evaluation** (`scripts/evaluate.py`): repeatable, seeded trials in a simulator or on the
   real robot, scored automatically or by tape measure, with a results table.

## Results

The mission: *find the red LEGO brick and stop next to it*. A trial succeeds if the robot
ends **facing the brick with its centre 150–300 mm from it, without touching it**, and calls
`mission_done`. The brick is placed by a seeded random generator at any angle, including
behind the robot, so most trials need a scan first. Every model faces the same placements.

### On the real robot

10 trials per model, brick 400–700 mm away in every direction, final distance measured with
a tape.

| Model | Success | Final distance (median, range) | Median time | Median tool calls | Cost per mission\* |
|---|---|---|---|---|---|
| Claude Haiku | **10/10** | 215 mm (175–250) | 24 s | 10 | $0.002 |
| Claude Opus | **10/10** | 235 mm (195–255) | 26 s | 11 | $0.074 |

### All models

| Model | Ideal simulator | Realistic simulator | Real robot |
|---|---|---|---|
| Claude Opus | 40/40 | 40/40 | 10/10 |
| Claude Sonnet | 40/40 | 40/40 | not run† |
| Claude Haiku | 40/40 | 38/40 | 10/10 |
| Llama 3.2 3B (local) | 0/10 | — | — |
| Qwen 3 4B (local) | 1/2 (in progress) | — | — |

\* API-equivalent cost reported by Claude Code. The runs themselves used a Claude subscription.
† Sonnet matched Haiku and Opus in both simulators. With the cheapest and strongest models
both at 10/10 on hardware, it wasn't rerun on the robot.

The **ideal** simulator has a perfect camera and wheels. The **realistic** one adds the real
camera's 1.2 m range (measured), ±3% turn slip (measured), and stated assumptions for
sighting noise, missed sightings, false alarms and drive slip. Each trial's noise is seeded,
so every model meets the same misses and false alarms.

### What the results show

- **Model size didn't matter on this task, but cost did.** Haiku matched Opus 10/10 on real
  hardware at about 1/37 of the cost.
- **The ideal simulator can't tell models apart. The realistic one can, a little.** All
  three Claude models scored 40/40 in the ideal simulator. In the realistic one, Haiku once
  committed to a false sighting and ended 1.36 m from the brick. Opus and Sonnet met the same
  false alarm on that trial and looked again before driving.
- **Small local models fail differently.** Llama 3.2 3B calls tools but never finished:
  9 of 10 runs used the whole 40-call budget, and in 5 of them it wrote "Mission_done" as text
  instead of calling the tool. Qwen 3 4B plays the mission properly (scan, exact turn) but thinks for
  1–1.5 minutes per move on a laptop GPU (about 25 minutes per mission). Once it drove five
  times in a row without looking, ran over the brick, and then reported it lost.
- **The sim-to-real gap was in the sensor, and the tool design absorbed it.** On the real
  robot the camera's distance was accurate up close (1.04× at ~200 mm, against a tape) but
  over-read first sightings at 0.4–0.7 m by a median **1.45×**, most likely because the phone
  mount's tilt shifted. Both models still went 10/10. The test below shows why.

### Does the tool design matter? A controlled test

The real camera's fault suggested that the tools, not the models, were doing the work: drives
are capped at 500 mm and the prompt says to close in with small moves and look again, so an
agent re-measures as it nears the brick, where the camera is accurate. To test that, the
simulator was given the **same fault** (distance over-read growing with range, fitted to the
real measurements), and the agents were run with and without the small-step design. The
**coarse** tools allow drives up to 1.5 m and drop the small-steps advice. Every safety stop
stays, and nothing else changes. 20 seeded trials per cell, brick 0.5–1.1 m away.

![Missions completed, by setup and model](docs/results.png)

| Setup | Claude Haiku | Claude Opus |
|---|---|---|
| Realistic camera, normal tools | 19/20 | 20/20 |
| Realistic camera, coarse tools | 19/20 | 19/20 |
| Tilted camera, normal tools | 13/20 | **20/20** |
| Tilted camera, coarse tools | **3/20** | **3/20** |

- **With an accurate camera, the tool design hardly matters** (19–20/20 either way).
- **With a faulty camera, it's what saves the run.** Opus went from 20/20 to 3/20 with the
  coarse tools, and 17 of its 20 runs ran into the brick. It trusted the first, inflated
  distance and drove there in one go (median longest drive 700 mm, up to 1.2 m). With the
  500 mm cap it had to stop part-way and look again, by which point the reading was accurate.
- **The bigger model only helped inside the good design.** With the normal tools Opus beat
  Haiku 20/20 to 13/20 on the faulty camera (Haiku ran into the brick 6 times). With the
  coarse tools both fell to 3/20, so the extra capability couldn't make up for the tools.
- In short: a hard limit in the tools did more for reliability than switching to a model
  that costs over 30 times as much.

**How the evaluation is kept fair:**
- Same seeded placements and noise for every model.
- Claude runs from an empty folder with only the robot's tools: no project files, notes or
  memory.
- A 40-tool-call budget for every model.
- Local model replies are capped at 4,096 tokens.
- Trials that never reached the robot (asleep brick, busy port) aren't counted, and mis-set-up
  real trials are kept, with the reason, in `evals/discarded/`.
- Every trial's log (tool calls and results, map) is in `evals/`. The camera photos are kept
  out of the repo.

## Safety layer

Whatever a model decides, the worst it can do is a small, bounded move. The limits live
below the agent, in code the model can't change:

- **Bounded actions.** At most 500 mm per drive and 180° per turn. Each move is sent to the
  brick as a fixed-length step that the brick finishes and stops by itself, so if the laptop,
  the model or Bluetooth goes away mid-move, the robot still stops.
- **Speed caps.** Motor speed is capped in the driver (60% hard limit; the agent drives at
  20–30%). Drives ramp up and down so the top-heavy robot doesn't tip.
- **Stall and timeout stops.** A wheel that stops turning for 0.4 s ends the move, and every
  move has a time limit worked out from its length and speed.
- **Obstacle stop.** Forward drives stop 150 mm short of anything the ultrasonic sensor sees.
  It can't see things lower than the sensor, such as the brick itself, which is why the
  mission relies on the camera to stop next to the brick.
- **Checked arguments.** Every tool call is validated against its schema, and bad or
  out-of-range arguments come back as an error the model can read, never a crash.
- **One stop for everything.** `stop` halts all motors immediately.
- **A budget.** A run ends after 40 tool calls, and later calls are refused.

These limits are why the same tools can be handed to a 3B local model that misbehaves
(Llama's 0/10 runs) without risk. The worst outcome was a robot that wandered in small steps
and then stopped. They aren't only a safety net: the [controlled test](#does-the-tool-design-matter-a-controlled-test)
shows the 500 mm drive cap is also what keeps missions succeeding when a sensor is wrong.

## Lessons from real hardware

Most of these never show up in a simulator. Each was found from logged runs:

- **A gyro that lied in three different ways.**
  - A loose cable made it report as an unknown device with readings jumping between 56 and
    2,756.
  - Once reseated, it dropped two readings in a row about every 1.2 s, so reads now retry
    through the gaps.
  - After a nudged power-up it drifted about 19°/s, and an apparent "+13° drift per drive"
    turned out to be exactly that. It's now recalibrated on every connect.
- **Turns that looked short but weren't.** A 6.4° turn read 4°, so the robot seemed to
  under-turn. The wheel counts and the next readings showed the gyro was just lagging. The fix
  reads the gyro only once it settles, and tops up a turn only when the settled reading is
  still off (real slip). A correction loop on the raw readings would have overshot.
- **A top-heavy robot.** With the phone 23 cm up, instant starts and hard braking tipped it
  forward, so drives now ramp in and out.
- **Calibration by experiment.** Driving a square set the wheel diameter (68 mm) and axle
  track (108 mm) until the turns measured 90–91°.
- **Pink flowers that passed for the brick.** A bedsheet pattern sat one hue step from the
  brick's red. The detector now checks each blob's median hue and its real-world size at the
  distance it appears to be (the brick is ~40 mm, the flower ~10 mm).
- **A camera that moved.** The 1.45× far-range over-read above was found from the evaluation's
  own data, by comparing sightings with the placements and tape measurements.
- **Setup errors that look like model errors.** In the first real trials the robot seemed to
  drive the wrong way. Its start-of-run photos showed the brick wasn't where the script said
  and the robot wasn't facing the taped direction, so those trials were discarded and the
  placement instructions rewritten.
- **The evaluation harness had bugs too.** Every Claude model failed the same 14 of 20
  simulator trials. All 14 had the brick on the left, and a negative coordinate was being
  read as a command-line option, so those trials never started.
- **Infrastructure.**
  - An outdated GPU driver made local models crash on CUDA and crawl at 5–13 tokens/s on
    Vulkan. After a driver update they run at 88–118 tokens/s.
  - The EV3 sleeps when idle and then refuses Bluetooth until restarted.
  - Motor and sensor cables work loose and show up as "port error".

## Currently working on

- **A demo video** of a real run, at the top of this page.
- **Camera tilt self-check:** detect when the phone mount has shifted and prompt a 30-second
  recalibration, since that's what caused the far-range over-read.
- **Finishing the local-model evaluation:** Qwen 3 4B to 10 trials, plus a larger local model.
- **A design-choice test:** the same real trials with the detector's colour and size checks
  switched off, to measure what they're worth.
- **The tool-design test on the real robot:** the coarse tools with the camera as it is,
  to confirm the simulator's result in the real world.
- **Next mission:** fetch the brick to a box with a gripper, which needs planning over several
  steps.

## Roadmap

- **Phase 1: MVP (done).** Brick driver, phone camera, live map, the agent and its tools
  (MCP and Ollama), one mission, and an evaluation of Claude against local models in
  simulation and on the real robot.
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

with EV3Brick.connect("COM8") as robot, IPWebcam("http://<phone-ip>:8080", 90) as cam:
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
ollama pull qwen3:4b
python scripts/agent_ollama.py --sim --model qwen3:4b                  # simulated robot
python scripts/agent_ollama.py --port COM8 --model qwen3:4b
python scripts/agent_ollama.py --sim --host http://<phone-ip>:11434 --model qwen3:1.7b
```

`--host` points at any machine running Ollama, such as a phone running it in Termux.
In our tests Qwen 2.5 7B answered in prose instead of calling tools, so pick a model
trained for tool use.

### Evaluating

`scripts/evaluate.py` runs seeded trials and scores them. Each evaluation goes to
`evals/<name>/`: `results.jsonl` plus every trial's full log.

```
# simulator: ideal, or noisy like the real robot
python scripts/evaluate.py sim-haiku  --agent claude --model haiku --sim --trials 20
python scripts/evaluate.py simr-haiku --agent claude --model haiku --sim --sim-realism realistic --trials 20
python scripts/evaluate.py sim-qwen   --agent ollama --model qwen3:4b --sim --trials 10

# the tool-design test: a camera that over-reads far away, with normal or coarse tools
python scripts/evaluate.py simt-opus        --agent claude --model opus --sim --sim-realism tilted-camera --trials 20
python scripts/evaluate.py simt-coarse-opus --agent claude --model opus --sim --sim-realism tilted-camera --tool-profile coarse --trials 20

# real robot: prompts you to place the brick and type in a tape measurement
python scripts/evaluate.py real-haiku --agent claude --model haiku --port COM8 --trials 10 --distance 400,700

# the results table
python scripts/evaluate.py --report evals/real-haiku evals/real-opus

# the chart (needs matplotlib: pip install -e .[plot])
python scripts/plot_results.py
```

Claude runs through `claude -p` (your Claude Code plan) from an empty folder, with only the
robot's MCP server. Rerunning a name continues where it stopped. On the real robot, put it on
a start mark pointing along a taped line before each trial: it measures every direction from
the way it faces.

Run the tests with `pytest`.

## License

MIT. See [LICENSE](LICENSE).

LEGO, Mindstorms and EV3 are trademarks of the LEGO Group, which does not sponsor or endorse
this project.
