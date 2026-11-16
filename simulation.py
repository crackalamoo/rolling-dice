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
SOLVER_ITERATIONS = 10  # rounds of one-corner-at-a-time kicks per step

# Bounce (coefficient of restitution)
BOUNCE = 0.5            # 0 = no bounce, 1 = perfectly elastic; real dice ~0.3-0.5
BOUNCE_THRESHOLD = 0.3  # m/s; impacts slower than this don't bounce (keeps resting dice still)

# Pushing corners back out of the floor (gentle push / Baumgarte):
BAUMGARTE = 0.7  # fraction of the depth to fix per step (0 = never fix, 1 = all at once)
SLOP = 2e-4       # depth in meters we tolerate without pushing at all

# Friction kick at a corner is limited to FRICTION × its upward kick.
FRICTION = 0.5

GRAVITY = np.array([0, 0, -9.8])
UP = np.array([0, 0, 1.0])  # floor normal
TANGENTS = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]  # the two sideways directions along the floor

I_body = DICE_MASS/12 * DICE_SIZE**2 *np.array([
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
    """Velocity of the corner at offset r (center motion + spin)."""
    return v + np.cross(omega, r)

def apply_kick(v, omega, r, kick, I_inv, direction=UP):
    """
    Apply a kick of size `kick` at corner r, along `direction` (default: up).
    Moves the center (v) and spins the die (omega). Returns the new (v, omega).
    """
    J = kick * direction
    return v + J / DICE_MASS, omega + I_inv @ np.cross(r, J)

def kick_per_unit_speed(r, I_inv, direction=UP):
    """
    How big a kick at corner r along `direction` has to be to change that
    corner's speed along `direction` by exactly 1 m/s, counting both the
    push on the center and the spin it causes.
    """
    speed_change_per_kick = (1/DICE_MASS + np.cross(I_inv @ np.cross(r, direction), r) @ direction)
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
    k_side = [[kick_per_unit_speed(r, I_inv, t) for t in TANGENTS] for r in contacts]
    friction_total = np.zeros((len(contacts), 2))  # running 2D friction kick at each corner

    # Bounce: each corner's target speed from bouncing, decided ONCE from its
    # incoming speed before any kicks are applied.
    bounce_speed = np.zeros(len(contacts))  # m/s, upward, >= 0
    for i in range(len(contacts)):
        corner_v = corner_velocity(v, omega, contacts[i])
        incoming_speed = -np.dot(corner_v, UP)
        bounce_speed[i] = BOUNCE * incoming_speed if incoming_speed > BOUNCE_THRESHOLD else 0

    # For SOLVER_ITERATIONS rounds, for each corner i:
    #   1. its current up/down speed
    #   2. the correction to get up from under the floor
    #   3. clamp the running total at 0
    #   4. apply only the change the clamp allowed
    for _ in range(SOLVER_ITERATIONS):
        for i in range(len(contacts)):
            # --- friction: stop corner i slipping sideways ---
            #   1. the corner's sideways velocity as a 2D vector (one number per TANGENTS direction)
            #   2. the 2D kick that would make it zero
            #   3. new running total = old total + that kick, then if its LENGTH is more
            #      than FRICTION * total[i], scale it down to exactly that length
            #   4. apply only the change, one kick per direction and store the new
            #      running total in friction_total[i]
            corner_v = corner_velocity(v, omega, contacts[i])
            corner_v_side = np.array([np.dot(corner_v, tangent) for tangent in TANGENTS])
            kick_needed = -corner_v_side * np.array(k_side[i])
            new_total = friction_total[i] + kick_needed
            if np.linalg.norm(new_total) > FRICTION * total[i]:
                new_total *= FRICTION * total[i] / np.linalg.norm(new_total)
            kick_applied = new_total - friction_total[i]
            for a in range(len(TANGENTS)):
                v, omega = apply_kick(v, omega, contacts[i], kick_applied[a], I_inv, direction=TANGENTS[a])
                friction_total[i][a] += kick_applied[a]

            # --- normal: stop corner i moving into the floor ---
            corner_v = corner_velocity(v, omega, contacts[i])
            corner_v_up = np.dot(corner_v, UP)
            push_out_speed = BAUMGARTE * np.maximum(0, depths[i] - SLOP) / DT
            target_speed = np.maximum(push_out_speed, bounce_speed[i])
            kick_needed = (-corner_v_up + target_speed) * k[i]
            kick_applied = kick_needed
            if total[i] + kick_needed < 0:
                kick_applied = -total[i]
            v, omega = apply_kick(v, omega, contacts[i], kick_applied, I_inv)
            total[i] += kick_applied

    return v, omega


def random_start_state():
    """A random toss: position above the floor, random orientation and spin, at rest otherwise."""
    start_pos = np.array([np.random.uniform(-1, 1), np.random.uniform(-1, 1), 0.8,
                          0, 0, 0]) # x, y, z, px, py, pz
    start_theta = np.random.uniform(0, np.pi/2.0)
    start_phi = np.random.uniform(0, 2*np.pi)
    start_q = quat_mul(quat_from_axis_angle([0,0,1], start_theta),
                       quat_from_axis_angle([1,0,0], start_phi))
    R = quat_to_matrix(start_q)
    start_omega = np.random.uniform(-15, 15, size=3) # rad/s, x, y, z; real throws ~12-30
    start_L = R @ I_body @ R.T @ start_omega
    return (start_pos, start_q, start_L) # orientation is a unit quaternion


def step_die(state):
    """Advance one die by DT. Dice don't interact yet (no die-die collisions)."""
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
    return (np.concatenate([x, DICE_MASS * v]), q, L)


def dice_steps(num_steps, num_dice):
    """
    Simulate num_dice dice for num_steps steps.
    Returns steps[step][die] = (pos_mom, q, L): all dice advance together each
    step, so later die-die collisions can see every die at the same moment.
    """
    states = [random_start_state() for _ in range(num_dice)]
    steps = [states]
    for _ in range(num_steps-1):
        states = [step_die(state) for state in states]
        steps.append(states)
    return steps
