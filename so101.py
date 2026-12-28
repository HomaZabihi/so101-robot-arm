#doing imports
import numpy as np
from numpy import sin, cos, arctan2, sqrt, pi

#dimensions taken from the MuJoCo model of SO-101
A1=0.0303992    #base to shoulder
A2=np.hypot(0.11257,0.028)  #upper arm length
A3=np.hypot(0.1349,0.0052)#forearm length
D4=0.0001778    #small offset of the roll axis
L5=0.0611 + 0.0981274     #wrist to gripper
XT,YT = -0.0079,0.000218121        #gripper offsets

#transformation from base frame to frame 0
T_B0=np.array([[1,0,0,0.0388353],
                 [0,1,0,0],
                 [0,0,1,0.0624 + 0.0542],
                 [0,0,0,1.0]])

#transformation from frame 5 to the tool frame
T_5T=np.array([[1,0,0,XT],
                 [0,1,0,YT],
                 [0,0,1,L5],
                 [0,0,0,1.0]])

#modified DH parameters
ALPHA=np.array([0,pi/2,0,0,pi/2])
A=np.array([0,A1,A2,A3,0])
D=np.array([0,0,0,D4,0])

#finding the offsets between dh angles and model angles
up=arctan2(0.11257,0.028)    #initial upper arm angle
fore=arctan2(0.0052,0.1349)      #initial forearm angle
roll=2*arctan2(0.0172091,0.706897)
OFFSET = np.array([0,up,fore - up,pi/2 - fore,roll])

#joint limits of the robot
Q_MIN=np.array([-1.91986,-1.74533,-1.69,-1.65806,-2.74385])
Q_MAX=np.array([1.91986,1.74533,1.69,1.65806,2.84121])


def q_to_theta(q):
    return OFFSET - np.asarray(q)

def theta_to_q(theta):
    #keeping the angles between -180 and 180 degress
    q= OFFSET - np.asarray(theta)
    return (q + pi) % (2*pi) - pi


def inside_limits(q):
    return bool(np.all(q >= Q_MIN - 1e-9) and np.all(q <= Q_MAX + 1e-9))


#forward kinematics
def link_transform(alpha,a,d,th):
    #same transformation matrix as lecture 3 slide 13
    return np.array([
        [cos(th),-sin(th),0,a],
        [sin(th)*cos(alpha),cos(th)*cos(alpha),-sin(alpha),-sin(alpha)*d],
        [sin(th)*sin(alpha),cos(th)*sin(alpha),cos(alpha),cos(alpha)*d],
        [0,0,0,1]])


def all_frames(theta):
    #finding the transformation matrices of all frames
    frames=[T_B0]
    for i in range(5):
        frames.append(frames[-1] @ link_transform(ALPHA[i], A[i], D[i], theta[i]))
    frames.append(frames[-1] @ T_5T)
    return frames


def fk(theta):
    #finding the position and orientation of the gripper
    return all_frames(theta)[-1]

def pitch(theta):
    #gripper angle with respect to the horizontal
    return theta[1] + theta[2] + theta[3] - pi/2

#inverse kinematics
def ik_all(p,phi,roll):
    #p is the gripper position, phi is the pitch angle and roll is theta5
    #finding all possible IK solutions
    x, y, z = np.asarray(p) - T_B0[:3, 3]

    #finding the gripper offsets using the roll angle
    tx = XT*cos(roll) - YT*sin(roll)
    ty = XT*sin(roll) + YT*cos(roll)

    #checking the sideways offset of the gripper
    c=-(D4 + ty)
    if x**2 + y**2 < c**2:
        return []

    solutions=[]
    for front in (1, -1):                      #checking both arm directions
        rho=front*sqrt(x**2 + y**2 - c**2)
        th1=arctan2(y, x) - arctan2(c,rho)

        #finding the wrist position from the gripper position
        r=rho - A1 - L5*cos(phi) + tx*sin(phi)
        h=z - L5*sin(phi) - tx*cos(phi)

        #using the cosine rule to find theta3
        c3=(r**2 + h**2 - A2**2 - A3**2)/(2*A2*A3)
        if abs(c3) > 1:
            continue                   #point is not reachable
        for elbow in (-1, 1):                #elbow up and elbow down
            s3=elbow*sqrt(1 - c3**2)
            th3=arctan2(s3, c3)
            th2=arctan2(h, r) - arctan2(A3*s3, A2 + A3*c3)
            th4=phi + pi/2 - th2 - th3
            solutions.append(np.array([th1, th2, th3, th4, roll]))
    return solutions

def ik(p, phi, roll, theta_near=None):
    #choosing a solution within the joint limits and closest to theta_near if given
    good=[s for s in ik_all(p, phi, roll) if inside_limits(theta_to_q(s))]
    if not good:
        raise ValueError(f"no solution for p={p}")
    if theta_near is None:
        return q_to_theta(theta_to_q(good[0]))
    q_near= theta_to_q(theta_near)
    best=min(good, key=lambda s: np.linalg.norm(theta_to_q(s) - q_near))
    return q_to_theta(theta_to_q(best))

#Jacobian
def jacobian(theta):
    #finding the 6x5 Jacobian with linear and angular parts
    frames=all_frames(theta)
    p=frames[-1][:3, 3]
    J= np.zeros((6, 5))
    for i in range(5):
        z = frames[i+1][:3, 2]            #joint axis
        o = frames[i+1][:3, 3]              #joint position
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J

def rho(theta):
    #finding the distance from the base axis in the arm plane
    t2,t23,phi= theta[1], theta[1] + theta[2], pitch(theta)
    tx=XT*cos(theta[4]) - YT*sin(theta[4])
    return A1 + A2*cos(t2) + A3*cos(t23) + L5*cos(phi) - tx*sin(phi)

def task_det(theta):
    #calculating the determininant to check for singularities
    return -rho(theta)*A2*A3*sin(theta[2])

def manipulability(theta):
    #using the linear part of the Jacobian to find manipulability
    Jv=jacobian(theta)[:3]
    return sqrt(max(np.linalg.det(Jv @ Jv.T), 0))

#trajectory generation
def cubic(t, tf):
    #using cubic time scaling as in lecture 7
    #initial and final velocites are zero
    t =np.clip(t, 0, tf)
    return 3*(t/tf)**2 - 2*(t/tf)**3


def line(p0, p1, s):
    return np.asarray(p0) + s*(np.asarray(p1) - np.asarray(p0))


def circle(center, radius, s):
    #creating a circular path in the xy plane
    a=2*pi*s
    return np.asarray(center) + radius*np.array([cos(a), sin(a), 0])