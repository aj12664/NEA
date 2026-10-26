import numpy as np
from numba import njit
from abc import ABC, abstractmethod

adjusted_G = 4*np.pi**2  # Makes earth orbit 1 time unit with distance in AU and mass in solar masses
dt = 1/1000

class Body:
    def __init__(self, Num, mass, radius, posvec, velvec, colour = (1.0, 1.0, 0.0)):#Defauly YELLOW!!!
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
#Getters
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
#Still need Json implementation


class Integrator(ABC):
    def half_step(self, posvecs, velvecs, masses, G, dt):
        pass
    @abstractmethod
    def time_step(self, posvecs, velvecs, masses, G, dt):
        """Integratpr needs to undergo timestepping"""

class LeapfrogIntegrator(Integrator):
    def half_step(self, posvecs, velvecs, masses, G, dt):
        velvecs += calc_accelerations(posvecs, masses, G) * dt / 2
    def time_step(self, posvecs, velvecs, masses, G, dt):
        posvecs += velvecs * dt
        velvecs += calc_accelerations(posvecs, masses, G) * dt

class RK4(Integrator):
    def time_step(self, posvecs, velvecs, masses, G, dt):
        K1r = velvecs
        K1v = calc_accelerations(posvecs, masses, G)
        K2r = velvecs + K1v * dt / 2
        K2v = calc_accelerations(posvecs + K1r * dt / 2, masses, G)
        K3r = velvecs + K2v * dt / 2
        K3v = calc_accelerations(posvecs + K2r * dt / 2, masses, G)
        K4r = velvecs + K3v * dt
        K4v = calc_accelerations(posvecs + K3r * dt, masses, G)
        posvecs += (K1r + 2*K2r + 2*K3r + K4r) * dt / 6
        velvecs += (K1v + 2*K2v + 2*K3v + K4v) * dt / 6

class Sim:
    def __init__(self, G, dt, integrator):
        self._G = G
        self._dt = dt
        self._integrator = integrator
        self._masses = np.empty(0, dtype=np.float64)
        self._posvecs = np.empty((0, 3))
        self._velvecs = np.empty((0, 3))
        self._bodies = []
        self._time = 0
        self._simstart = False
    def add_body(self, body):
