import numpy as np
from numba import njit, prange
from abc import ABC, abstractmethod
import scipy

adjusted_G = 4*np.pi**2  # Makes earth orbit 1 time unit with distance in AU and mass in solar masses
dt = 1/1000
initial_theta = 1.0

class Body:
    def __init__(self, name, mass, radius, posvec, velvec, colour = (1.0, 1.0, 0.0)):
        self._Name = name
        self._mass = mass
        self._radius = radius
        self._posvec = np.array(posvec)
        self._velvec = np.array(velvec)
        self._colour = colour
        self._currentSim = None
        self._id = None

    def _addToSim(self, sim, id):
        self._currentSim = sim
        self._id = id
    def Name(self):
        return self._Name
    def mass(self):
        return self._mass
    def radius(self):
        return self._radius
    def colour(self):
        return self._colour
    def posvec(self):
        if not self._currentSim:
            return self._posvec
        else:
            return self._currentSim.posvec(self._id)
    def velvec(self):
        if not self._currentSim:
            return self._velvec
        else:
            return self._currentSim.velvec(self._id)
    def accvec(self):
        if not self._currentSim:
            return np.array([0,0,0])
        else:
            return self._currentSim.accvec(self._id)
    

def calc_barnes_hut(theta):
    pass


@njit(cache=True, parallel=True, fastmath=True)
def calc_accelerations_njit(posvecs, masses, G, theta):
    n = len(masses)
    accelerations = np.zeros((n, 3))
    for i in prange(n):
        for j in range(n):
            if i != j:
                dx = posvecs[j,0] - posvecs[i,0]
                dy = posvecs[j,1] - posvecs[i,1]
                dz = posvecs[j,2] - posvecs[i,2]
                r2 = dx*dx + dy*dy + dz*dz
                f = G * masses[j] / (r2 * np.sqrt(r2))
                accelerations[i,0] += f*dx
                accelerations[i,1] += f*dy
                accelerations[i,2] += f*dz
    return accelerations

@njit(cache=True, parallel=True, fastmath=True)
def RK4_time_step(posvecs, velvecs, masses, G, dt, accelerationCalc, accvecs, theta):
    K1r = velvecs.copy()
    K1v = accelerationCalc(posvecs, masses, G, theta)
    K2r = velvecs + K1v * dt / 2
    K2v = accelerationCalc(posvecs + K1r * dt / 2, masses, G, theta)
    K3r = velvecs + K2v * dt / 2
    K3v = accelerationCalc(posvecs + K2r * dt / 2, masses, G, theta)
    K4r = velvecs + K3v * dt
    K4v = accelerationCalc(posvecs + K3r * dt, masses, G, theta)
    posvecs += (K1r + 2*K2r + 2*K3r + K4r) * dt / 6
    velvecs += (K1v + 2*K2v + 2*K3v + K4v) * dt / 6
    accvecs[:] = accelerationCalc(posvecs, masses, G, theta)

@njit(cache=True, parallel=True, fastmath=True)
def LF_time_step(posvecs, velvecs, masses, G, dt, accelerationCalc, accvecs, theta):
    accvecs[:] = accelerationCalc(posvecs, masses, G, theta)
    velvecs += 0.5 * accvecs * dt
    posvecs += velvecs * dt
    accvecs[:] = accelerationCalc(posvecs, masses, G, theta)
    velvecs += 0.5 * accvecs * dt

@njit(cache=True, parallel=True, fastmath=True)
def detect_collisions(posvecs, radii):
    n = len(radii)
    collided = []
    for i in prange(n):
        for j in range(i+1, n):
            dx = posvecs[i, 0] - posvecs[j, 0]
            dy = posvecs[i, 1] - posvecs[j, 1]
            dz = posvecs[i, 2] - posvecs[j, 2]
            rs = radii[i] + radii[j]
            if dx*dx + dy*dy + dz*dz < rs*rs:
                collided.append((i, j))
    return collided


class Integrator(ABC):
    @abstractmethod
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc, accvecs, theta):
        """Integratpr needs to undergo timestepping"""
    @classmethod
    def name(cls):
        return cls.Name

class LeapfrogIntegrator(Integrator):
    Name = "Leapfrog"
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc, accvecs, theta):
        LF_time_step(posvecs, velvecs, masses, G, dt, accelerationCalc.njit, accvecs, theta)

class RK4(Integrator):
    Name = "RK4"
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc, accvecs, theta):
        RK4_time_step(posvecs, velvecs, masses, G, dt, accelerationCalc.njit, accvecs, theta)

class AccelerationCalc(ABC):
    def __init__(self, func, theta):
        self.njit = func
        self._theta = float(theta)
    @classmethod
    def name(cls):
        return cls.Name
    def update_theta(self, theta):
        self.theta = float(theta)
    def theta(self):
        return self._theta
class NoOptimisation(AccelerationCalc):
    Name = "NoOptimisation"
    def __init__(self, theta = 0.0):
        super().__init__(calc_accelerations_njit, theta)
    
class BarnesHut(AccelerationCalc):
    Name = "BarnesHut"
    def __init__(self, theta):
        super().__init__(calc_barnes_hut, theta)

class CollisionsHandler(ABC):
    Name = ""
    @abstractmethod
    def handle_collisions(self, sim):
        "Will modifiy the simulation and return the energy lost"
    @classmethod
    def name(cls):
        return cls.Name

class PointMasses(CollisionsHandler):
    Name = "PointMasses"
    def handle_collisions(self, sim):
        return 0.0

class InelasticCollisions(CollisionsHandler):
    Name = "InelasticCollisions"
    def __init__(self, detector = detect_collisions):
        self._detector = detector
    def handle_collisions(self, sim):
        collisions = self._detector(sim.posvecs(), sim.radii())
        if len(collisions) == 0:
            return 0.0
        return sim.merge(collisions)
        
class Sim:
    def __init__(self, G, dt, integrator, accelerationCalc):
        self._G = G
        self._dt = dt
        self._integrator = integrator
        self._accelerationCalc = accelerationCalc
        self._masses = np.empty(0)
        self._posvecs = np.empty((0, 3))
        self._velvecs = np.empty((0, 3))
        self._accvecs = np.empty((0,3))
        self._bodies = []
        self._time = 0
        self._simstart = False
        self._radii = np.empty(0)

    #SIM EDITTING
    def add_body(self, body):
        self._bodies.append(body)
        self._posvecs = np.vstack((self._posvecs, body.posvec()))
        self._velvecs = np.vstack((self._velvecs, body.velvec()))
        self._masses = np.append(self._masses, body.mass())
        self._accvecs = np.vstack((self._accvecs, body.accvec()))
        self._radii = np.append(self._radii, body.radius())
        body._addToSim(self, len(self._bodies)-1)
    def step(self):
        self._integrator.time_step(self._posvecs, self._velvecs, self._masses, self._G, self._dt, self._accelerationCalc, self._accvecs, initial_theta)
        self._time += self._dt
    def start_sim(self):
        self._accvecs[:] = self._accelerationCalc.njit(self._posvecs,self._masses,self._G, initial_theta)
        self._simstart = True
    def merge(self, collisions):
        keep = np.ones(len(self._masses), dtype=bool)
        new = []
        E_lost = 0.0
        for i,j in collisions:
    def set_time(self, time):
        self._time = time

    #Individual body getters
    def posvec(self, id):
        return self._posvecs[id]
    def velvec(self, id):
        return self._velvecs[id]
    def accvec(self, id):
        return self._accvecs[id]

    #All body getters
    def radii(self):
        return self._radii
    def posvecs(self):
        return self._posvecs
    def bodies(self):
        return self._bodies

    #Sim settings getters
    def G(self):
        return self._G
    def dt(self):
        return self._dt
    def integrator(self):
        return self._integrator
    def acceleration_calc(self):
        return self._accelerationCalc
    def time(self):
        return self._time