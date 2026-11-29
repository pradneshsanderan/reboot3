# Reboot3

Turn the EV3 in your cupboard into an AI robot that sees.

Clip a phone onto an EV3 rover, type *"find the red brick and bring it to the box"*, and the
robot plans, drives, looks and tries again until it's done. It runs on a laptop, works with
Claude or a free local model, and needs no new hardware.

> **Status: early development (Phase 1).** Nothing here works end to end yet. Watch the repo
> to follow along.

## Why

LEGO retired the EV3 in 2022, but thousands of them still sit in schools, FLL clubs and
bedrooms. [Pybricks](https://pybricks.com) keeps the brick itself alive. Reboot3 is the layer
above it: an agent that can drive the robot, read its sensors and see through a camera, so
an old classroom set becomes an AI lab.

## How it works

```
 phone camera ──WebRTC──┐
                        ▼
  you ──"fetch the red brick"──▶  agent (Claude or local model)
                                     │  tool calls: drive, turn, grab, look, read sensors
                                     ▼
                               bridge (laptop) ──USB / Bluetooth──▶ EV3 running Pybricks
                                                                     (watchdog, speed caps,
                                                                      stall detection)
```

1. **Brick runtime:** a Pybricks program that exposes motors and sensors, with safety built
   in: it stops if the laptop goes quiet, caps speed, and detects stalled motors.
2. **Bridge:** talks to the brick over USB or Bluetooth.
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

Developed on the EV3 Education core set (45544): gyro, ultrasonic, colour and touch sensors,
2 large motors and 1 medium motor. Any Android or iOS phone works as the camera.

## License

MIT. See [LICENSE](LICENSE).

LEGO, Mindstorms and EV3 are trademarks of the LEGO Group, which does not sponsor or endorse
this project.
