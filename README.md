# The Die is Cast

A from-scratch rigid-body simulation of rolling dice, animated in 3D with matplotlib.

![Two dice rolling](assets/roll.gif)

The simulation handles:

- Orientation stored as a quaternion, spin stored as angular momentum
- Floor contacts with bounce, friction, and Baumgarte correction so dice don't sink
- Die-to-die collisions
- An iterative contact solver so resting dice stay still

## Running

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13+.

```sh
uv run main.py
```
