#checking the results of so101.py with mujoco and toolbox

#doing imports
import numpy as np
import mujoco
import so101 as arm

#loading the robot model
model=mujoco.MjModel.from_xml_path('model/scene.xml')
data=mujoco.MjData(model)
site= model.site('gripperframe').id
rng=np.random.default_rng(522)
N=10000

e_fk= e_jac = e_ik = e_det = 0
counts=np.zeros(5, int)
missed=0

#testing 10000 random joint configuratons within the limits
for k in range(N):
    q=rng.uniform(arm.Q_MIN, arm.Q_MAX)
    theta= arm.q_to_theta(q)
    data.qpos[:5] = q
    mujoco.mj_forward(model, data)
    T=arm.fk(theta)
    e_fk=max(e_fk, np.linalg.norm(T[:3, 3] - data.site_xpos[site]))

    #comparing the Jacobians, sign changes since theta = offset - q
    Jp,Jr=np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, Jp, Jr, site)
    J=arm.jacobian(theta)
    e_jac=max(e_jac, np.abs(J + np.vstack([Jp, Jr])[:, :5]).max())

    #checking my determinent formula with the numerical result
    t1=theta[0]
    R =np.array([[np.cos(t1), np.sin(t1), 0], [-np.sin(t1), np.cos(t1), 0], [0, 0, 1]])
    J5=np.vstack([R @ J[:3], [0, 1, 1, 1, 0], [0, 0, 0, 0, 1]])
    e_det=max(e_det, abs(np.linalg.det(J5) - arm.task_det(theta)))

    #checking all IK solutions and if the original joint angles are found
    sols=arm.ik_all(T[:3, 3], arm.pitch(theta), theta[4])
    counts[len(sols)] += 1
    for s in sols:
        e_ik =max(e_ik, np.abs(arm.fk(s) - T)[:3, 3].max())
        #facing away solutions also keep the desired position, pitch and roll
    d=[np.abs(arm.theta_to_q(s) - q).max() for s in sols]
    missed += min(d) > 1e-6

#printing the largest erorrs and the number of solutions
print('random poses                         ', N)
print('FK, largest position error           ', e_fk)
print('Jacobian, largest element error      ', e_jac)
print('IK, largest position error           ', e_ik)
print('IK, original joint angles not found  ', missed)
print('number of IK solutions 0,1,2,3,4     ', counts)
print('determinant formula, largest error   ', e_det)

#also comparing my FK results with Robotics Toolbox
import roboticstoolbox as rtb
from spatialmath import SE3
links=[rtb.RevoluteMDH(alpha=arm.ALPHA[i], a=arm.A[i], d=arm.D[i]) for i in range(5)]
robot= rtb.DHRobot(links, base=SE3(arm.T_B0), tool=SE3(arm.T_5T), name='SO-101')
e=max(np.abs(robot.fkine(t).A - arm.fk(t)).max() for t in rng.uniform(-3, 3, (500, 5)))
print('robotic toolbox FK largest error: ', e)