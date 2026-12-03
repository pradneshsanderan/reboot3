"""The words every agent gets: what the robot is, and the missions.

Kept in one place so Claude Code and the local models get the same text.
"""

ROBOT = """\
You control a small wheeled LEGO robot on a floor, using tools. It has a phone camera \
tilted down at the floor in front of it, an ultrasonic distance sensor facing forward, \
and a gyro. Each tool call is one small, bounded action, and its result tells you what \
really happened, so check results instead of assuming a move went as planned.

Directions: positive degrees and bearings are to the RIGHT. If a look says the brick is at \
bearing_deg 20, turn(20) faces it. The robot's centre is the midpoint between its wheels; \
distances are measured from there.

{steps}If the brick isn't in view, scan. When you are finished, or you are stuck, call mission_done."""

# The advice to approach in steps is part of the normal ('bounded') tool profile.
# The 'coarse' profile leaves it out, to measure what it's worth.
SMALL_STEPS = "Work in small steps: look, turn toward what you see, drive part of the way, look again. "

MISSIONS = {
    "find-brick": (
        "Mission: find the red LEGO brick on the floor and stop next to it. Success means the "
        "robot ends facing the brick with its centre 150-300 mm from it, without touching it. "
        "The camera can't see the brick once it is closer than about 150 mm, so stop when look "
        "reports it near or about 250 mm away, then call mission_done."
    ),
}

DEFAULT_MISSION = "find-brick"


def system_prompt(mission: str = DEFAULT_MISSION, small_steps: bool = True) -> str:
    return f"{ROBOT.format(steps=SMALL_STEPS if small_steps else '')}\n\n{MISSIONS[mission]}"
