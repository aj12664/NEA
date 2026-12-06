import json
import numpy as np
import os

from PhysicsEngine import Body, Sim, RK4, LeapfrogIntegrator, NoOptimisation, BarnesHut

#Converters

def vec_to_list(vec):
    return vec.tolist()

def list_to_vec(list):
    return np.array(list)

def bodies_to_data(body, velvec = None):
    if velvec is None:
        velvec = body.velvec()
    return BodyData(body.Name(), body.mass(), body.radius(), vec_to_list(body.posvec()), vec_to_list(velvec), list(body.colour()))

def data_to_bodies(body_data, Body):
    return Body(body_data.name(), body_data.mass(), body_data.rad(), list_to_vec(body_data.pos()), list_to_vec(body_data.vel()), tuple(body_data.colour()))


def sim_to_data(sim, steps_per_frame, paused, theta):
    settings = SimSettings(sim.integrator().name(), sim.acceleration_calc().name(), sim.dt(), steps_per_frame, sim.G(), paused, theta)
    bodies = []
    for i, body in enumerate(sim.bodies()):
        bodies.append(bodies_to_data(body, sim.velvec(i)))
    return SimData(settings, bodies, sim.time())

def data_to_sim(data):
    settings = data.settings
    integrator = None
    accelerationCalc = None
    if settings.integrator == RK4.name():
        integrator = RK4()
    elif settings.integrator == LeapfrogIntegrator.name():
        integrator = LeapfrogIntegrator()
    if integrator is None:
        print("Integrator not in JSON")
        quit()
    if settings.acc_calc == BarnesHut.name():
        accelerationCalc = BarnesHut(settings.theta)
    elif settings.acc_calc == NoOptimisation.name():
        accelerationCalc = NoOptimisation(settings.theta)
    if accelerationCalc is None:
        print("Acceleration calculator not in JSON")
        quit()
    sim = Sim(settings.G, settings.time_step, integrator, accelerationCalc)
    for body_data in data.bodies:
        sim.add_body(data_to_bodies(body_data, Body))
    sim.set_time(data.sim_time)
    return sim


class SimSettings():
    def __init__(self, integrator, acc_calc, time_step, steps_per_frame, G, paused, theta):
        self.integrator = integrator
        self.acc_calc = acc_calc
        self.time_step = time_step
        self.steps_per_frame = steps_per_frame
        self.G = G
        self.paused = paused
        self.theta = theta
    def to_dict(self):
        sim_data = {
            "integrator" : self.integrator,
            "acc_calc" : self.acc_calc,
            "time_step" : self.time_step,
            "steps_per_frame" : self.steps_per_frame,
            "G" : self.G,
            "paused" : self.paused,
            "theta" : self.theta
        }
        return sim_data

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

class BodyData():
    def __init__(self, name, mass, radius, posvec, velvec, colour):
        self._name = name
        self._mass = mass
        self._pos = posvec
        self._vel = velvec
        self._radius = radius
        self._colour = colour

    def to_dict(self):
        body_data = {
            "name" : self._name,
            "mass" : self._mass,
            "posvec" : self._pos,
            "velvec" : self._vel,
            "radius" : self._radius,
            "colour" : self._colour
        }
        return body_data

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def name(self):
        return self._name
    def mass(self):
        return self._mass
    def pos(self):
        return self._pos
    def vel(self):
        return self._vel
    def rad(self):
        return self._radius
    def colour(self):
        return self._colour


class SimData():
    def __init__(self, settings, bodies, sim_time):
        self.settings = settings
        self.bodies = bodies
        self.sim_time = sim_time

    def to_dict(self):
        bodies = []
        for body in self.bodies:
            bodies.append(body.to_dict())
        sim_data = {
            "settings" : self.settings.to_dict(),
            "bodies" : bodies,
            "sim_time" : self.sim_time

        }
        return sim_data

    @classmethod
    def from_dict(cls, data):
        settings =  SimSettings.from_dict(data["settings"])
        bodies = []
        for body in data["bodies"]:
            bodies.append(BodyData.from_dict(body))

        sim_time = data.get("sim_time", 0.0)
        return cls(settings, bodies, sim_time)


class SaveManager():
    def __init__(self, save_dir = "Saved Sims"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def save(self, data, filename):
        filepath = os.path.join(self.save_dir, filename)

        with open(filepath, "w") as file:
            json.dump(data.to_dict(), file, indent=4)

    def load(self, filename):
        filepath = os.path.join(self.save_dir, filename)

        with open(filepath, "r") as file:
            data = json.load(file)
        sim_data = SimData.from_dict(data)

        return sim_data