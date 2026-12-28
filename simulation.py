#mujoco simulation 
#the gripper follows a straight line and then a circle
#python simulation.py     runs the simulation with the 3D viewer
#python simulation.py --no-gravity-comp runs without gravity compensation
#python simulation.py --test    only prints the errors without the viewer

import argparse
import time
import numpy as np
import mujoco
import so101 as arm

PHI=np.deg2rad(-60)  #gripper pitch 60 degrees below horizontal
ROLL=0.0                 #theta5
P_A=np.array([0.24,-0.10,0.08])      #starting postion of the line
P_B=np.array([0.24,0.10,0.08])
CENTER=np.array([0.24,0.0,0.08])  #center of the circle
RADIUS=0.05
GRIP=0.3                 #keeping the gripper opening constant

#stages and their durations in seconds
STAGES=[('move to A', 2.0), ('line A to B', 4.0), ('move to circle', 2.0), ('circle', 6.0), ('hold', 1.0)]


def path(t):
    #finding the target position and the current stage
    start=np.array([0.30,0.0, 0.12])
    on_circle= arm.circle(CENTER, RADIUS, 0)
    for name, tf in STAGES:
        if t <= tf or name == 'hold':
            s = arm.cubic(t, tf)
            if name == 'move to A':
                return arm.line(start, P_A, s), name
            if name == 'line A to B':
                return arm.line(P_A, P_B, s), name
            if name == 'move to circle':
                return arm.line(P_B, on_circle, s), name
            if name == 'circle':
                return arm.circle(CENTER, RADIUS, s), name
            return on_circle, name
        t = t - tf
TOTAL=sum(tf for _, tf in STAGES)

class Simulation:
    def __init__(self, gravity_comp=True):
        self.model = mujoco.MjModel.from_xml_path('model/scene.xml')
        self.data = mujoco.MjData(self.model)
        self.gravity_comp = gravity_comp
        self.site = self.model.site('gripperframe').id
        self.kp = self.model.actuator_gainprm[:5, 0]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        p, _ = path(0)
        self.theta = arm.ik(p, PHI, ROLL)
        self.data.qpos[:5] = arm.theta_to_q(self.theta)
        self.data.qpos[5] = GRIP
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        #running one simulation step and finding the actual gripper position
        t=self.data.time
        target, stage = path(t)
        self.theta = arm.ik(target, PHI, ROLL, self.theta)
        command = arm.theta_to_q(self.theta)
        if self.gravity_comp:
            #servo acts like a spring also adding gravity so the arm does not drop below the target
            command=command + self.data.qfrc_bias[:5]/self.kp
        self.data.ctrl[:5]= command
        self.data.ctrl[5]= GRIP
        mujoco.mj_step(self.model, self.data)
        return t, stage, target, self.data.site_xpos[self.site].copy()

def report(log):
    stages = np.array([r[1] for r in log])
    err = np.array([np.linalg.norm(r[2] - r[3]) for r in log])*1000
    print('stage             mean error   max error  [mm]')
    for name, _ in STAGES:
        e= err[stages == name]
        print(f'{name:16s} {e.mean():9.2f} {e.max():11.2f}')

def draw_path(viewer, points, rgba):
    for a, b in zip(points[:-1], points[1:]):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            return
        g=viewer.user_scn.geoms[viewer.user_scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0012, a, b)
        viewer.user_scn.ngeom += 1


def run_live(sim):
    import mujoco.viewer
    blue = np.array([0.1, 0.4, 0.9, 1], dtype=np.float32)
    red = np.array([0.9, 0.2, 0.1, 1], dtype=np.float32)
    line_pts = [P_A, P_B]
    circle_pts = [arm.circle(CENTER, RADIUS, s) for s in np.linspace(0, 1, 41)]
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.lookat[:] = [0.18, 0, 0.1]
        viewer.cam.distance = 0.85
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -25
        while viewer.is_running():     #repeating until the window is closed
            sim.reset()
            viewer.user_scn.ngeom = 0
            draw_path(viewer, line_pts, blue)
            draw_path(viewer, circle_pts, blue)
            log, last, k = [], None, 0
            start = time.perf_counter()
            while viewer.is_running() and sim.data.time < TOTAL:
                log.append(sim.step())
                k += 1
                if k % 10 == 0:               #50 frames per second
                    if k % 50 == 0:
                        if last is not None and log[-1][1] in ('line A to B', 'circle'):
                            draw_path(viewer, [last, log[-1][3]], red)
                        last = log[-1][3]
                    viewer.sync()
                    time.sleep(max(0, start + sim.data.time - time.perf_counter()))
            if log:
                report(log)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-gravity-comp', action='store_true')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    sim = Simulation(gravity_comp=not args.no_gravity_comp)
    if args.test:
        log = []
        while sim.data.time < TOTAL:
            log.append(sim.step())
        report(log)
    else:
        run_live(sim)