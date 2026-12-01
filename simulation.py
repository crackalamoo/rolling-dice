"""
Dice simulation

Based on [An Introduction to Physically Based Modeling](http://www.cs.cmu.edu/~baraff/sigcourse/notesd1.pdf)
([part 2](http://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf))
by David Baraff, Carnegie Mellon University
"""

from dataclasses import dataclass

import numpy as np

DICE_SIZE = 0.5
DICE_MASS = 0.1
DT = 0.01
MAX_START_TRIES = 100  # random starts to try for each die before giving up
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

# Collisions between dice
PARALLEL_EPS = 1e-6  # vectors below this length are skipped in collision detection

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
# Die-die overlap, using the separating axis theorem: two dice are separate
# exactly when their shadows have a gap along at least one test direction.
# ---------------------------------------------------------------------------

def separating_directions(R_a, R_b):
    """
    List the directions to test for a gap between two dice with rotation
    matrices R_a and R_b.
    """
    face_directions = [
        (1,0,0),
        (0,1,0),
        (0,0,1)
    ] # opposite faces are redundant
    edge_directions = [
        (1,0,0),
        (0,1,0),
        (0,0,1)
    ]
    face_a = [R_a @ v for v in face_directions]
    edge_a = [R_a @ v for v in edge_directions]
    face_b = [R_b @ v for v in face_directions]
    edge_b = [R_b @ v for v in edge_directions]

    directions = face_a + face_b
    sources = [("face_a", None, None)] * 3 + [("face_b", None, None)] * 3

    for axis_a, a in enumerate(edge_a):
        for axis_b, b in enumerate(edge_b):
            cross = np.cross(a, b)
            cross_norm = np.linalg.norm(cross)
            if cross_norm < PARALLEL_EPS:
                continue
            cross /= cross_norm
            directions.append(cross)
            sources.append(("edge", axis_a, axis_b))

    return directions, sources

def shadow_overlap(corners_a, corners_b, direction):
    """
    How far (in meters) die B would have to move along `direction`, either
    way, until the two dice's shadows only just touch. Negative means there
    is already a gap of that size.

    corners_a, corners_b: (8, 3) arrays of corner positions, one per row
    direction: unit vector to project onto
    """
    a_proj = np.dot(corners_a, direction)
    b_proj = np.dot(corners_b, direction)

    min_a = np.min(a_proj)
    max_a = np.max(a_proj)
    min_b = np.min(b_proj)
    max_b = np.max(b_proj)

    right = max_a - min_b
    left = max_b - min_a
    overlap = np.minimum(right, left)
    return overlap

def find_overlap(x_a, R_a, x_b, R_b):
    """
    Check whether two dice overlap, given their centers and rotation matrices.

    Returns None if they're separate. Otherwise returns (normal, depth, source):
      normal: unit vector along the smallest overlap, pointing from A toward B
      depth:  that smallest overlap, in meters
      source: tuple of ("face_a"/"face_b"/"edge", edge A index, edge B index).
              Edge indices are None for faces.
    """
    corners_a = dice_coordinates(x_a, R_a)
    corners_b = dice_coordinates(x_b, R_b)
    separating, separating_sources = separating_directions(R_a, R_b)
    overlaps = [shadow_overlap(corners_a, corners_b, v) for v in separating]
    smallest_overlap = np.min(overlaps)
    if smallest_overlap < 0:
        return None
    smallest_overlap_i = np.argmin(overlaps)
    smallest_overlap_v = separating[smallest_overlap_i]
    overlap_proj = np.dot(smallest_overlap_v, x_b - x_a)
    overlap_type = separating_sources[smallest_overlap_i]
    if overlap_proj < 0:
        smallest_overlap_v *= -1
    return (smallest_overlap_v, smallest_overlap, overlap_type)

def closest_face(R, direction):
    """
    Find which of a die's 6 faces points most directly along `direction`.

    Returns (axis, sign): the face's outward direction is sign * R[:, axis],
    where axis is 0, 1 or 2 and sign is +1 or -1.
    """
    best = None
    best_dot = None
    for axis in range(3):
        for sign in (1, -1):
            face = R[:, axis] * sign
            dot = np.dot(face, direction)
            if best_dot is None or dot > best_dot:
                best = (axis, sign)
                best_dot = dot
    return best

def face_corners(x, R, axis, sign):
    """
    The 4 corners of one face of a die, in order around the face.
    """
    half = DICE_SIZE / 2.0
    face = x + half * R[:, axis] * sign
    u = R[:, (axis + 1) % 3]
    v = R[:, (axis + 2) % 3]
    return [
        face + half * u + half * v,
        face - half * u + half * v,
        face - half * u - half * v,
        face + half * u - half * v,
    ]

def clip_polygon(points, side_normal, side_max):
    clipped = []
    for i in range(len(points)):
        start = points[i]
        end = points[(i + 1) % len(points)]  # the last corner connects back to the first
        start_pos = np.dot(start, side_normal)
        end_pos = np.dot(end, side_normal)
        start_inside = start_pos <= side_max
        end_inside = end_pos <= side_max
        if start_inside != end_inside:
            fraction_cut = (side_max - start_pos) / (end_pos - start_pos)
            cut_point = start + fraction_cut * (end - start)
            clipped.append(cut_point)
        if end_inside:
            clipped.append(end)

    return clipped

def face_contacts(x_ref, R_ref, x_other, R_other, ref_normal):
    """
    Find the contact points when the contact normal comes from a die's face.
    """
    half = DICE_SIZE / 2.0
    face_axis, face_sign = closest_face(R_ref, ref_normal)
    other_face = closest_face(R_other, -ref_normal)
    other_face_corners = face_corners(x_other, R_other, *other_face)
    points = other_face_corners
    u = R_ref[:, (face_axis + 1) % 3] * face_sign
    v = R_ref[:, (face_axis + 2) % 3] * face_sign
    side_normals = [u, v, -u, -v]
    for side_normal in side_normals:
        side_max = np.dot(x_ref, side_normal) + half
        points = clip_polygon(points, side_normal, side_max)

    # remove candidate contact points that don't overlap
    contacts = []
    for point in points:
        ref_max = np.dot(x_ref, ref_normal) + half
        depth = ref_max - np.dot(point, ref_normal)
        if depth >= 0:
            contacts.append((point, depth))

    return contacts

def edge_middle(x, R, axis, direction):
    """
    Of the 4 edges of a die that run along R[:, axis], find the one farthest
    along `direction`, and return the point in the middle of it.
    """
    res = x
    half = DICE_SIZE / 2.0
    for i in [(axis + 1) % 3, (axis + 2) % 3]:
        edge_v = R[:, i]
        along_i = 1 if np.dot(edge_v, direction) >= 0 else -1
        res = res + half * along_i * edge_v

    return res

def point_between_lines(point_a, dir_a, point_b, dir_b):
    """
    Find the closest points on two lines, and return the point halfway
    between them.
    """
    gap = point_b - point_a
    dot_ab = np.dot(dir_a, dir_b)
    slide_a, slide_b = np.linalg.solve(
        [[1, -dot_ab], [dot_ab, -1]],
        [np.dot(gap, dir_a), np.dot(gap, dir_b)])
    closest_a = point_a + slide_a * dir_a
    closest_b = point_b + slide_b * dir_b
    return (closest_a + closest_b) / 2

def dice_contacts(x_a, R_a, x_b, R_b):
    """
    Find every contact point between two dice.

    Returns (normal, contacts):
      normal:   unit vector pointing from A toward B (None if they're separate)
      contacts: list of (point, depth) (empty if they're separate)
    """
    overlap = find_overlap(x_a, R_a, x_b, R_b)
    if overlap is None:
        return None, []
    normal, depth, (kind, axis_a, axis_b) = overlap
    if kind == "face_a":
        return normal, face_contacts(x_a, R_a, x_b, R_b, normal)
    elif kind == "face_b":
        return normal, face_contacts(x_b, R_b, x_a, R_a, -normal)
    elif kind == "edge":
        edge_a = edge_middle(x_a, R_a, axis_a, normal)
        edge_b = edge_middle(x_b, R_b, axis_b, -normal)
        middle = point_between_lines(edge_a, R_a[:, axis_a], edge_b, R_b[:, axis_b])
        return normal, [(middle, depth)]
    raise ValueError


@dataclass(eq=False)
class Contact:
    """One point where a die touches the floor or another die."""
    a: int | None       # index of die A, or None if A is the floor
    b: int              # index of die B
    point: np.ndarray   # where they touch, in world coordinates
    normal: np.ndarray  # unit vector pointing from A toward B
    depth: float        # how far they overlap, in meters (>= 0)

def find_contacts(xs, Rs):
    """
    Find every contact: dice touching the floor, and dice touching each other.

    xs, Rs: lists of every die's center and rotation matrix
    Returns a list of Contacts.
    """
    contacts = []
    for i in range(len(xs)):
        for j in range(i+1, len(xs)):
            normal, pair_contacts = dice_contacts(xs[i], Rs[i], xs[j], Rs[j])
            for contact in pair_contacts:
                point, depth = contact
                contacts.append(Contact(
                    i, j, point, normal, depth
                ))

        corners = dice_coordinates(xs[i], Rs[i])
        for corner in corners:
            if corner[2] <= 0:
                contacts.append(Contact(
                    None, i, corner, UP, -corner[2]
                ))

    return contacts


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

def relative_velocity(contact, xs, vs, omegas):
    """
    How B is moving compared with A at the contact point.
    If A is the floor, its velocity is 0.
    """
    i_b = contact.b
    v_b = corner_velocity(vs[i_b], omegas[i_b], contact.point - xs[i_b])
    if contact.a is not None:
        i_a = contact.a
        v = v_b - corner_velocity(vs[i_a], omegas[i_a], contact.point - xs[i_a])
    else:
        v = v_b
    return v

def apply_contact_kick(contact, kick, direction, xs, vs, omegas, I_invs):
    """
    Kick both dice at a contact: B gets `kick` along `direction`, and A gets
    the opposite. If A is the floor, only B is kicked.
    """
    r_b = contact.point - xs[contact.b]
    vs[contact.b], omegas[contact.b] = apply_kick(vs[contact.b], omegas[contact.b], r_b, kick, I_invs[contact.b], direction)
    if contact.a is not None:
        r_a = contact.point - xs[contact.a]
        vs[contact.a], omegas[contact.a] = apply_kick(vs[contact.a], omegas[contact.a], r_a, -kick, I_invs[contact.a], direction)

def contact_kick_per_unit_speed(contact, direction, xs, I_invs):
    """
    How big a kick at a contact along `direction` has to be to change the
    relative speed along `direction` by exactly 1 m/s. Both dice's speeds
    change, unless A is the floor, which never moves.
    """
    r_b = contact.point - xs[contact.b]
    I_inv_b = I_invs[contact.b]
    b_speed_change_per_kick = (1/DICE_MASS + np.cross(I_inv_b @ np.cross(r_b, direction), r_b) @ direction)
    if contact.a is not None:
        r_a = contact.point - xs[contact.a]
        I_inv_a = I_invs[contact.a]
        a_speed_change_per_kick = (1/DICE_MASS + np.cross(I_inv_a @ np.cross(r_a, direction), r_a) @ direction)
        return 1 / (a_speed_change_per_kick + b_speed_change_per_kick)
    return 1 / b_speed_change_per_kick

def tangent_directions(normal):
    """
    Two unit vectors perpendicular to `normal` and to each other
    """
    helper = np.array([1,0,0])
    if normal[0] > 0.9 or normal[0] < -0.9:
        helper = np.array([0,1,0])
    t1 = np.cross(normal, helper)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(normal, t1)
    return t1, t2

def solve_contacts(contacts, xs, vs, omegas, I_invs):
    """
    Choose kicks at all the contacts together (floor and die-die), so that
    afterwards nothing moves further into anything else, and no contact's
    total kick along its normal is negative (no pulling).

    contacts: list of Contacts
    xs, vs, omegas, I_invs: lists with one entry per die
    Updates the entries of vs and omegas. Returns nothing.
    """
    k = [contact_kick_per_unit_speed(c, c.normal, xs, I_invs) for c in contacts]
    total = np.zeros(len(contacts))  # running total kick along each contact's normal
    tangents = [tangent_directions(c.normal) for c in contacts]
    k_side = [[contact_kick_per_unit_speed(c, t, xs, I_invs) for t in ts]
              for c, ts in zip(contacts, tangents)]
    friction_total = np.zeros((len(contacts), 2))  # running 2D friction kick at each contact

    # Bounce: each contact's target speed from bouncing, decided ONCE from its
    # incoming speed before any kicks are applied.
    bounce_speed = np.zeros(len(contacts))  # m/s, along the normal, >= 0
    for i, c in enumerate(contacts):
        incoming_speed = -np.dot(relative_velocity(c, xs, vs, omegas), c.normal)
        bounce_speed[i] = BOUNCE * incoming_speed if incoming_speed > BOUNCE_THRESHOLD else 0

    # For SOLVER_ITERATIONS rounds, for each contact i, do friction and then:
    #   1. its current speed along the normal
    #   2. the correction to reach the target speed (push-out or bounce)
    #   3. clamp the running total at 0
    #   4. apply only the change the clamp allowed
    for _ in range(SOLVER_ITERATIONS):
        for i, c in enumerate(contacts):
            # --- friction: stop contact i slipping sideways ---
            #   1. the sideways velocity as a 2D vector (one number per tangent direction)
            #   2. the 2D kick that would make it zero
            #   3. new running total = old total + that kick, then if its LENGTH is more
            #      than FRICTION * total[i], scale it down to exactly that length
            #   4. apply only the change, one kick per direction and store the new
            #      running total in friction_total[i]
            rel_v = relative_velocity(c, xs, vs, omegas)
            rel_v_side = np.array([np.dot(rel_v, tangent) for tangent in tangents[i]])
            kick_needed = -rel_v_side * np.array(k_side[i])
            new_total = friction_total[i] + kick_needed
            if np.linalg.norm(new_total) > FRICTION * total[i]:
                new_total *= FRICTION * total[i] / np.linalg.norm(new_total)
            kick_applied = new_total - friction_total[i]
            for side, tangent in enumerate(tangents[i]):
                apply_contact_kick(c, kick_applied[side], tangent, xs, vs, omegas, I_invs)
                friction_total[i][side] += kick_applied[side]

            # --- normal: stop contact i moving further in ---
            rel_v_normal = np.dot(relative_velocity(c, xs, vs, omegas), c.normal)
            push_out_speed = BAUMGARTE * np.maximum(0, c.depth - SLOP) / DT
            target_speed = np.maximum(push_out_speed, bounce_speed[i])
            kick_needed = (-rel_v_normal + target_speed) * k[i]
            kick_applied = kick_needed
            if total[i] + kick_needed < 0:
                kick_applied = -total[i]
            apply_contact_kick(c, kick_applied, c.normal, xs, vs, omegas, I_invs)
            total[i] += kick_applied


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


def random_start_states(num_dice):
    """
    Random tosses for all the dice, with no two dice overlapping.

    Tries up to MAX_START_TRIES random starts for each die, and raises a
    ValueError if none of them fit.
    Returns a list of states.
    """
    states = []
    for _ in range(num_dice):
        for _ in range(MAX_START_TRIES):
            state = random_start_state()
            x, R = state[0][:3], quat_to_matrix(state[1])
            if all(find_overlap(other[0][:3], quat_to_matrix(other[1]), x, R) is None
                   for other in states):
                states.append(state)
                break
        else:  # no break: none of the tries fit
            raise ValueError(
                f"couldn't fit {num_dice} dice without overlapping: placed {len(states)}, "
                f"then {MAX_START_TRIES} random starts in a row overlapped. "
                "Use fewer dice or a bigger start area.")
    return states


def step_dice(states):
    """Advance all the dice together by DT. Returns their new states."""
    xs = [pos_mom[:3] for pos_mom, _, _ in states]
    Rs = [quat_to_matrix(q) for _, q, _ in states]
    I_invs = [R @ I_body_inv @ R.T for R in Rs]
    omegas = [I_inv @ L for I_inv, (_, _, L) in zip(I_invs, states)]

    # 1. Gravity changes the velocities.
    vs = [pos_mom[3:] / DICE_MASS + GRAVITY * DT for pos_mom, _, _ in states]

    # 2. Contacts fix the velocities so nothing moves further into anything else.
    contacts = find_contacts(xs, Rs)
    solve_contacts(contacts, xs, vs, omegas, I_invs)

    # 3. Move using the corrected velocities.
    new_states = []
    for x, v, omega, I_inv, (_, q, _) in zip(xs, vs, omegas, I_invs, states):
        x = x + v * DT
        q = integrate_orientation(q, omega, DT)
        L = np.linalg.solve(I_inv, omega)  # back to angular momentum for storage
        new_states.append((np.concatenate([x, DICE_MASS * v]), q, L))
    return new_states


def dice_steps(num_steps, num_dice):
    """
    Simulate num_dice dice for num_steps steps.
    Returns steps[step][die] = (pos_mom, q, L): all dice advance together each
    step, so die-die collisions see every die at the same moment.
    """
    states = random_start_states(num_dice)
    steps = [states]
    for _ in range(num_steps-1):
        states = step_dice(states)
        steps.append(states)
    return steps
