"""
Dice simulation

Based on [An Introduction to Physically Based Modeling](http://www.cs.cmu.edu/~baraff/sigcourse/notesd1.pdf)
([part 2](http://www.cs.cmu.edu/~baraff/sigcourse/notesd2.pdf))
by David Baraff, Carnegie Mellon University
"""

import numpy as np
import scipy.integrate as integrate

DICE_SIZE = 0.5
DICE_MASS = 0.1
DT = 0.01
BOUNCE = 0.0
COLLISION_EPS = 1e-2

I_body = DICE_MASS/12*np.array([
    [2,0,0],
    [0,2,0],
    [0,0,2]
])

def star_mult(vec, mat):
    return np.array([
        [0, -vec[2], vec[1]],
        [vec[2], 0, -vec[0]],
        [-vec[1], vec[0], 0]
    ]) @ mat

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
        return q  # not spinning: orientation unchanged

    angle = np.linalg.norm(omega) * dt

    axis = omega / omega_norm

    rotation = quat_from_axis_angle(axis, angle)

    return quat_mul(rotation, q)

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



def dice_steps(num_steps, num_dice):
    start_pos = np.array([2*np.random.random()-1,2*np.random.random()-1,0.8,
                          0,0,0]) # x, y, z, px, py, pz
    start_theta = np.random.uniform(0, np.pi/2.0)
    start_phi = np.random.uniform(0, 2*np.pi)
    start_q = quat_mul(quat_from_axis_angle([0,0,1], start_theta),
                       quat_from_axis_angle([1,0,0], start_phi))
    start_L = np.array([0.05*np.random.random()-0.1,0.02*np.random.random()-0.01,0]) # x, y, z
    force = np.array([0,0,-DICE_MASS*9.8])
    torque = np.array([0,0,0])
    state = (start_pos, start_q, start_L) # orientation is a unit quaternion

    def dydt(state, force, torque):
        dxdt = np.array([
            state[0][3]/DICE_MASS, state[0][4]/DICE_MASS, state[0][5]/DICE_MASS,
            force[0], force[1], force[2]
        ])
        dLdt = torque
        return (dxdt, dLdt)

    steps = [state]
    for _ in range(num_steps-1):
        rot = quat_to_matrix(state[1])
        I = rot @ I_body @ rot.T
        omega = np.linalg.solve(I, state[2])
        deriv = dydt(state, force, torque)
        new_state = [
            state[0] + deriv[0]*DT,
            integrate_orientation(state[1], omega, DT),
            state[2] + deriv[1]*DT
        ]
        x0 = state[0][:3]
        coords = dice_coordinates(x0, rot)

        contact_points = 0
        under_floor = 0
        linear_impulse = 0
        lowest_point = -1
        for i in range(len(coords)):
            point = coords[i]
            if point[2] < COLLISION_EPS:
                v_rel = state[0][5]/DICE_MASS + np.cross(omega, point - x0)[2]
                if v_rel < 0:
                    contact_points += 1
                    if -point[2] > under_floor:
                        under_floor = -point[2]
                        lowest_point = i
                        point_impulse = -(1.0+BOUNCE)*v_rel/(1.0/DICE_MASS + np.cross(
                            np.linalg.inv(I) @ np.cross(point-x0, np.array([0,0,1]).T),
                            point - x0
                        ))[2]
                        linear_impulse = max(linear_impulse, point_impulse)
        if contact_points > 0:
            new_state[0][2] += under_floor
            if under_floor > COLLISION_EPS:
                contact = coords[lowest_point] - x0
                angular_impulse = np.cross(contact, np.array([0,0,linear_impulse]))
                new_state[0][5] += linear_impulse
                new_state[2] += angular_impulse

        steps.append(new_state)
        state = new_state
    
    return steps
