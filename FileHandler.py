import json

class SimSettings():
    def __init__(self, integrator, acc_calc, time_step, steps_per_frame, G, paused):
        self.integrator = integrator
        self.acc_calc = acc_calc
        self.time_step = time_step
        self.steps_per_frame = steps_per_frame
        self.G = G
        self.paused = paused

    def to_dict(self):
        sim_data = {
            "integrator" : self.integrator,
            "acceleration_calculator" : self.acc_calc,
            "time_step" : self.time_step,
            "steps_per_frame" : self.steps_per_frame,
            "gravitational_constant" : self.G,
            "paused" : self.paused
        }
        return sim_data

    def from_dict(self, data):
        return SimSettings(**data)

class BodyData():
    def __init__(self, name, mass, radius, posvec, velvec, colour, id):
        self.name = name
        self.id = id
        self.mass = mass
        self.pos = posvec
        self.vel = velvec
        self.radius = radius
        self.colour = colour

    def to_dict(self):
        body_data = {
            "name" : self.name,
            "id" : self.id,
            "mass" : self.mass,
            "pos" : self.pos,
            "vel" : self.vel,
            "radius" : self.radius,
            "colour" : self.colour
        }
        return body_data

    def from_dict(self, data):
        return BodyData(**data)


class SimData():
    def __init__(self, settings, bodies, sim_time):
        self.settings = settings
        self.bodies = bodies
        self.sim_time = sim_time

    def to_dict(self):
        bodies = []
        for body in self.bodies:
            bodies.append({body.to_dict()})
        sim_data = {
            "settings" : self.settings.to_dict(),
            "bodies" : bodies,
            "sim_time" : self.sim_time

        }
        return self.sim_data

    def from_dict(self, data):
        settings =  SimSettings.from_dict(data["settings"])
        bodies = []
        for body in data["bodies"]:
            bodies.append(BodyData.from_dict(body))

        sim_time = data.get("simulation_time", 0.0)
        return SimData(settings, bodies, sim_time)