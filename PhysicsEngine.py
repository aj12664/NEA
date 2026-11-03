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

class Integrator(ABC):
    def half_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        pass
    @abstractmethod
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        """Integratpr needs to undergo timestepping"""

class LeapfrogIntegrator(Integrator):
    def half_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        velvecs += accelerationCalc.calc_accelerations(posvecs, masses, G) * dt / 2
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        posvecs += velvecs * dt
        velvecs += accelerationCalc.calc_accelerations(posvecs, masses, G) * dt

class RK4(Integrator):
    def time_step(self, posvecs, velvecs, masses, G, dt, accelerationCalc):
        K1r = velvecs
        K1v = accelerationCalc.calc_accelerations(posvecs, masses, G)
        K2r = velvecs + K1v * dt / 2
        K2v = accelerationCalc.calc_accelerations(posvecs + K1r * dt / 2, masses, G)
        K3r = velvecs + K2v * dt / 2
        K3v = accelerationCalc.calc_accelerations(posvecs + K2r * dt / 2, masses, G)
        K4r = velvecs + K3v * dt
        K4v = accelerationCalc.calc_accelerations(posvecs + K3r * dt, masses, G)
        self._njit_rk4_update(posvecs, velvecs, K1r, K2r, K3r, K4r, K1v, K2v, K3v, K4v, dt)

    @staticmethod
    @njit
    def _njit_rk4_update(posvecs, velvecs, K1r, K2r, K3r, K4r, K1v, K2v, K3v, K4v, dt):
        posvecs += (K1r + 2*K2r + 2*K3r + K4r) * dt / 6
        velvecs += (K1v + 2*K2v + 2*K3v + K4v) * dt / 6

class AccelerationCalc(ABC):
    @abstractmethod
    def calc_accelerations(self, posvecs, masses, G):
        """Acceleration must be calculated"""

class NoOptimisation(AccelerationCalc):
    def calc_accelerations(self, posvecs, masses, G):
        return self._calc_accelerations_njit(posvecs, masses, G)
    
    @staticmethod
    @njit
    def _calc_accelerations_njit(posvecs, masses, G):
        n = len(masses)
        accelerations = np.zeros((n,3))
        for i in range(n):
            for j in range(n):
                if i != j:
                    accelerations[i] += (G * masses[j] * (posvecs[j]-posvecs[i])) / ((np.linalg.norm(posvecs[j]-posvecs[i]))**3)
        return accelerations

class BarnesHut(AccelerationCalc):
    def __init__(self, theta):
        self.theta = theta
    
    def calc_accelerations(self, posvecs, masses, G):
        return self._calc_accelerations_barnes_hut(posvecs, masses, G, self.theta)

    @staticmethod
    @njit    
    def _calc_accelerations_barnes_hut(posvecs, masses, G, theta):
        pass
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