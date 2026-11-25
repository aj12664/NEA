import numpy as np
from numba import njit
from abc import ABC, abstractmethod
import scipy

adjusted_G = 4*np.pi**2  # Makes earth orbit 1 time unit with distance in AU and mass in solar masses
dt = 1/1000

class Body:
    def __init__(self, Num, mass, radius, posvec, velvec, colour = (1.0, 1.0, 0.0)):
        self._Num = Num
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
    def Num(self):
        return self._Num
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

@njit(cache=True, parallel=True)
def find_space_size(posvecs):
    min_pos = np.min(posvecs, axis=0)
    max_pos = np.max(posvecs, axis=0)
    center = (min_pos + max_pos) / 2
    Range = max(max_pos - min_pos)
    #Make sure no bodies sit on edge of space and ensure range is not zero
    Range *= 1.001
    Range += 1e-9
    return center, Range

@njit(cache=True, parallel=True)
def make_child(i, parent, octant, node_centre, node_r, node_mass, node_COM, node_bodies, node_children):
    pass
@njit(cache=True, parallel=True)
def build_barnes_hut_tree(posvecs, masses, center, Range, node_centre, node_r, node_mass, node_COM, node_bodies, node_children):
    node_centre[0] = center
    node_r[0] = Range
    node_mass[0] = 0
    node_COM[0] = np.zeros(3)
    node_bodies[0] = -2
    node_children[0] = np.array([-1, -1, -1, -1, -1, -1, -1, -1])
    max_nodes = node_r.shape[0]
    count = 1


        
    
@njit(cache=True, parallel=True)
def _calc_accelerations_barnes_hut(posvecs, masses, G, theta):
    pass

@njit(cache=True, parallel=True)
def _calc_accelerations_njit_direct(posvecs, masses, G):
    n = len(masses)
    accelerations = np.zeros((n, 3))
    for i in range(n):
        for j in range(n):
            if i != j:
                accelerations[i] += (G * masses[j] * (posvecs[j]-posvecs[i])) / ((np.linalg.norm(posvecs[j]-posvecs[i]))**3)
    return accelerations

@njit(cache=True, parallel=True)
def _rk4_time_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc):
    K1r = velvecs
    K1v = accelerationCalc.calc_accelerations(posvecs, masses, G)
    K2r = velvecs + K1v * dt / 2
    K2v = accelerationCalc.calc_accelerations(posvecs + K1r * dt / 2, masses, G)
    K3r = velvecs + K2v * dt / 2
    K3v = accelerationCalc.calc_accelerations(posvecs + K2r * dt / 2, masses, G)
    K4r = velvecs + K3v * dt
    K4v = accelerationCalc.calc_accelerations(posvecs + K3r * dt, masses, G)
    posvecs += (K1r + 2*K2r + 2*K3r + K4r) * dt / 6
    velvecs += (K1v + 2*K2v + 2*K3v + K4v) * dt / 6

@njit(cache=True, parallel=True)
def _leapfrog_half_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc):
    velvecs += accelerationCalc.calc_accelerations(posvecs, masses, G) * dt / 2

@njit(cache=True, parallel=True)
def _leapfrog_time_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc):
    posvecs += velvecs * dt
    velvecs += accelerationCalc.calc_accelerations(posvecs, masses, G) * dt

class Integrator(ABC):
    def half_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        pass
    @abstractmethod
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        """Integratpr needs to undergo timestepping"""

class LeapfrogIntegrator(Integrator):
    def half_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        _leapfrog_half_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc)

    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        _leapfrog_time_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc)

class RK4(Integrator):
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        _rk4_time_step_njit(posvecs, velvecs, masses, G, dt, accelerationCalc)

class AccelerationCalc(ABC):
    @abstractmethod
    def calc_accelerations(self, posvecs, masses, G):
        """Acceleration must be calculated"""

class NoOptimisation(AccelerationCalc):
    def calc_accelerations(self, posvecs, masses, G):
        return _calc_accelerations_njit_direct(posvecs, masses, G)

class BarnesHut(AccelerationCalc):
    def __init__(self, theta):
        self.theta = theta
        self.node_centre = None
        self.node_r = None
        self.node_mass = None
        self.node_COM = None
        self.node_bodies = None
        self.node_children = None
        self.stack = None
        self.accelerations = None
        self.capcity = 0

    def _build_arrays(self, n):
        if n > self.capcity:
            MAX_NODES = max(1000, 20 * n)
            self.capcity = n
            self.node_centre = np.empty((MAX_NODES, 3), dtype=np.float64)
            self.node_r = np.empty(MAX_NODES, dtype=np.float64)
            self.node_mass = np.empty(MAX_NODES, dtype=np.float64)
            self.node_COM = np.empty((MAX_NODES, 3), dtype=np.float64)
            self.node_bodies = np.empty((MAX_NODES, n), dtype=np.int64)
            self.node_children = np.empty((MAX_NODES, 8), dtype=np.int64)
            self.stack = np.empty(MAX_NODES, dtype=np.int64)
            self.accelerations = np.empty((n, 3), dtype=np.float64)
    def calc_accelerations(self, posvecs, masses, G):
        return _calc_accelerations_barnes_hut(posvecs, masses, G, self.theta)
    
class Sim:
    def __init__(self, G, dt, integrator, accelerationCalc):
        self._G = G
        self._dt = dt
        self._integrator = integrator
        self._accelerationCalc = accelerationCalc
        self._masses = np.empty(0)
        self._posvecs = np.empty((0, 3))
        self._velvecs = np.empty((0, 3))
        self._bodies = []
        self._time = 0
        self._simstart = False
    def add_body(self, body):
        self._bodies.append(body)
        self._posvecs = np.vstack((self._posvecs, body.posvec()))
        self._velvecs = np.vstack((self._velvecs, body.velvec()))
        self._masses = np.append(self._masses, body.mass())
        body._addToSim(self, len(self._bodies)-1)
    def step(self):
        self._integrator.time_step(self._posvecs, self._velvecs, self._masses, self._G, self._dt, self._accelerationCalc)
        self._time += self._dt
    def start_sim(self):
        self._integrator.half_step(self._posvecs, self._velvecs, self._masses, self._G, self._dt, self._accelerationCalc)
    def bodies(self):
        return self._bodies
    def posvec(self, id):
        return self._posvecs[id]
    def velvec(self, id):
        return self._velvecs[id]