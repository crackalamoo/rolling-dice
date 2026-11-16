"""
Dice simulation

Based on [An Introduction to Physically Based Modeling](http://www.cs.cmu.edu/~baraff/sigcourse/notesd1.pdf)
([part 2](http://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf))
by David Baraff, Carnegie Mellon University
"""

import numpy as np

DICE_SIZE = 0.5
DICE_MASS = 0.1
DT = 0.01
BOUNCE = 0.0  # not used by the new solver yet
SOLVER_ITERATIONS = 10  # rounds of one-corner-at-a-time kicks per step

# Pushing corners back out of the floor (gentle push / Baumgarte):
BAUMGARTE = 0.7  # fraction of the depth to fix per step (0 = never fix, 1 = all at once)
SLOP = 2e-4       # depth in meters we tolerate without pushing at all

GRAVITY = np.array([0, 0, -9.8])
UP = np.array([0, 0, 1.0])  # floor normal

I_body = DICE_MASS/12*np.array([
    [2,0,0],
    [0,2,0],
    [0,0,2]
])
I_body_inv = np.linalg.inv(I_body)

# Quaternions are stored as np.array([w, x, y, z]) (scalar first).

def quat_mul(a, b):
    """Hamilton product a ⊗ b. Represents 'rotate by b, then by a'."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ])

def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle/2)], np.sin(angle/2)*axis))

def quat_to_matrix(q):
    """Rotation matrix for a unit quaternion."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])

def integrate_orientation(q, omega, dt):
    """
    Advance unit quaternion q by one timestep, given world-frame angular
    velocity omega (rad/s), held constant over the step.
    """
    # Exact approach: rotate q by the small rotation the die makes this step.
    omega_norm = np.linalg.norm(omega)
    if omega_norm == 0.0:
        return q / np.linalg.norm(q)  # not spinning: orientation unchanged

    angle = omega_norm * dt

    axis = omega / omega_norm

    rotation = quat_from_axis_angle(axis, angle)

    new_orientation = quat_mul(rotation, q)

    return new_orientation / np.linalg.norm(new_orientation)

def dice_coordinates(x_com, rot):
    points = DICE_SIZE*(np.array([
            [0,0,0],[1,0,0],[1,1,0],[0,1,0],
            [0,0,1],[1,0,1],[1,1,1],[0,1,1]
        ])-0.5)
    coords = []
    for point in points:
        coords.append(x_com + rot @ point.T)
    coords = np.array(coords)
    return coords


# ---------------------------------------------------------------------------
# Contacts. Notation:
#   v      velocity of the die's center (3-vector)
#   omega  angular velocity (3-vector, world frame)
#   r      vector from the die's center to a touching corner
#   I_inv  inverse inertia in world frame: R @ I_body_inv @ R.T
# A "kick" is an impulse: an instant change in momentum.
# ---------------------------------------------------------------------------

def corner_velocity(v, omega, r):
    """Velocity of the corner at offset r. Only [2] (up/down) matters for now."""
    return v + np.cross(omega, r)

def apply_kick(v, omega, r, kick, I_inv):
    """
    Apply an upward kick of size `kick` at corner r.
    Lifts the center (v) and tilts the die (omega). Returns the new (v, omega).
    """
    J = kick * UP
    return v + J / DICE_MASS, omega + I_inv @ np.cross(r, J)

def kick_per_unit_speed(r, I_inv):
    """
    How big a kick at corner r has to be to change that corner's upward speed
    by exactly 1 m/s, counting both the lift and the tilt it causes.
    """
    speed_change_per_kick = (1/DICE_MASS + np.cross(I_inv @ np.cross(r, UP), r) @ UP)
    return 1 / speed_change_per_kick

def solve_contacts(v, omega, contacts, depths, I_inv):
    """
    Choose upward kicks at the touching corners so that afterwards no corner
    moves down into the floor, and no corner's total kick is negative (no pulling).

    contacts: list of r vectors (center → touching corner)
    depths:   how far below the floor each corner is (>= 0, meters)
    Returns the corrected (v, omega).
    """
    if not contacts:
        return v, omega
    k = [kick_per_unit_speed(r, I_inv) for r in contacts]
    total = np.zeros(len(contacts))  # running total kick at each corner

    # For SOLVER_ITERATIONS rounds, for each corner i:
    #   1. its current up/down speed
    #   2. the correction to get up from under the floor
    #   3. clamp the running total at 0
    #   4. apply only the change the clamp allowed
    for _ in range(SOLVER_ITERATIONS):
        for i in range(len(contacts)):
            corner_v = np.dot(corner_velocity(v, omega, contacts[i]), UP)
            target_speed = BAUMGARTE * np.maximum(0, depths[i] - SLOP) / DT
            kick_needed = (-corner_v + target_speed) * k[i]
            kick_applied = kick_needed
            if total[i] + kick_needed < 0:
                kick_applied = -total[i]
            v, omega = apply_kick(v, omega, contacts[i], kick_applied, I_inv)
            total[i] += kick_applied

    return v, omega


def dice_steps(num_steps, num_dice):
    start_pos = np.array([2*np.random.random()-1,2*np.random.random()-1,0.8,
                          0,0,0]) # x, y, z, px, py, pz
    start_theta = np.random.uniform(0, np.pi/2.0)
    start_phi = np.random.uniform(0, 2*np.pi)
    start_q = quat_mul(quat_from_axis_angle([0,0,1], start_theta),
                       quat_from_axis_angle([1,0,0], start_phi))
    start_L = np.array([0.05*np.random.random()-0.1,0.02*np.random.random()-0.01,0]) # x, y, z
    state = (start_pos, start_q, start_L) # orientation is a unit quaternion

    steps = [state]
    for _ in range(num_steps-1):
        pos_mom, q, L = state
        x = pos_mom[:3]
        v = pos_mom[3:] / DICE_MASS
        R = quat_to_matrix(q)
        I_inv = R @ I_body_inv @ R.T
        omega = I_inv @ L

        # 1. Gravity changes the velocity.
        v = v + GRAVITY * DT

        # 2. Contacts fix the velocity so no touching corner moves into the floor.
        touching = [c for c in dice_coordinates(x, R) if c[2] <= 0]
        contacts = [c - x for c in touching]
        depths = [-c[2] for c in touching]
        v, omega = solve_contacts(v, omega, contacts, depths, I_inv)

        # 3. Move using the corrected velocity.
        x = x + v * DT
        q = integrate_orientation(q, omega, DT)

        L = np.linalg.solve(I_inv, omega)  # back to angular momentum for storage
        state = (np.concatenate([x, DICE_MASS * v]), q, L)
        steps.append(state)

    return steps
