import pygame
from pygame.locals import *
from Graphics import *
from PhysicsEngine import *
from FileHandler import SaveManager, sim_to_data, data_to_sim


WIDTH = 600
HEIGHT = 300
FPS = 60
STEPS_PER_FRAME = 1

UPDATES = 0

def assemble_solar_system(sim):
    sun = Body(0, 1.0, 0.00465, (0, 0, 0), (0, -0.00337, 0), (1.0, 1.0, 0.0))
    mercury = Body(1, 1.660e-7, 1.631e-5, (0.387, 0, 0), (0, 10.100, 0), (0.5, 0.5, 0.5))
    venus = Body(2, 2.448e-6, 4.045e-5, (0.723, 0, 0), (0, 7.389, 0), (1.0, 0.5, 0.0))
    earth = Body(3, 3.003e-6, 4.259e-5, (1.0, 0, 0), (0, 6.283, 0), (0.0, 0.5, 1.0))
    moon = Body(4, 3.694e-8, 1.161e-5, (1.00257, 0, 0), (0, 6.499, 0), (0.5, 0.5, 0.5))
    mars = Body(5, 3.227e-7, 2.266e-5, (1.524, 0, 0), (0, 5.090, 0), (1.0, 0.0, 0.0))
    jupiter = Body(6, 9.543e-4, 4.673e-4, (5.2, 0, 0), (0, 2.755, 0), (1.0, 0.5, 0.0))
    saturn = Body(7, 2.857e-4, 3.893e-4, (9.58, 0, 0), (0, 2.030, 0), (1.0, 1.0, 0.5))
    uranus = Body(8, 4.365e-5, 1.695e-4, (19.2, 0, 0), (0, 1.434, 0), (0.5, 1.0, 1.0))
    neptune = Body(9, 5.149e-5, 1.646e-4, (30.1, 0, 0), (0, 1.146, 0), (0.0, 0.0, 1.0))
    sim.add_body(sun)
    sim.add_body(mercury)
    sim.add_body(venus)
    sim.add_body(earth)
    sim.add_body(moon)
    sim.add_body(mars)
    sim.add_body(jupiter)
    sim.add_body(saturn)
    sim.add_body(uranus)
    sim.add_body(neptune)

def assemlbe_random_system(sim, num_bodies):
    for i in range(num_bodies):
        mass = np.random.uniform(1e-5, 1e-2)
        radius = np.random.uniform(1e-10, 1e-9)
        pos = np.random.uniform(-5, 5, size=3)
        vel = np.random.uniform(-0.01, 0.01, size=3)
        body = Body(i, mass, radius, pos, vel)
        sim.add_body(body)

class APP():
    def __init__(self):
        START_POS = (0, 0, 15)
        FOV = 45
        NEAR_CLIP = 0.1
        FAR_CLIP = 1000.0
        SENS = 0.005
        SPEED = 0.5
        AMBIENT_LIGHT = (0.15, 0.15, 0.15)
        DIFFUSE_LIGHT = (0.9, 0.9, 0.9)
        SPECULAR_LIGHT = (0.2, 0.2, 0.2)
        pygame.init()
        self._window = pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL | RESIZABLE)
        pygame.display.set_caption("Solar System Sim")
        self._shader = Shaders(VERTEX_SHADER, FRAGMENT_SHADER)
        self._sphere_mesh = SphereMesh(2)
        self._vector_mesh = VectorMesh(18)
        self._camera = Camera(START_POS, 0, 0, FOV, WIDTH/HEIGHT, NEAR_CLIP, FAR_CLIP, SENS, SPEED)
        self._light = DirectionalLight((-1.0, -1.0, -1.0), AMBIENT_LIGHT, DIFFUSE_LIGHT, SPECULAR_LIGHT)
        self._renderer = Renderer(self._shader, self._sphere_mesh, self._vector_mesh, self._camera, self._light)
        self._renderer.resize(WIDTH, HEIGHT)
        self._integrator = LeapfrogIntegrator()
        self._accelerationCalc = NoOptimisation()
        self._sim = Sim(adjusted_G, dt, self._integrator, self._accelerationCalc)
        self._saves = SaveManager()
        self._steps_per_frame = STEPS_PER_FRAME
        #assemble_solar_system(self._sim)
        assemlbe_random_system(self._sim, 3000)
        self._sim.start_sim()
        self._clock = pygame.time.Clock()
        self._running = True
        self._paused = False

    def _handle_inputs(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                self._running = False
            if event.type == pygame.VIDEORESIZE:
                self._renderer.resize(event.w, event.h)
            if event.type == pygame.MOUSEMOTION and pygame.mouse.get_pressed()[0]:
                self._camera.turn(event.rel[0], event.rel[1])
            if event.type == MOUSEWHEEL:
                self._camera.move_forward(event.y)
            if event.type == pygame.KEYDOWN:
                if event.key == K_SPACE:
                    self._paused = not self._paused
                if event.key == K_5:
                    self._save_sim()
                if event.key == K_9:
                    self._load_sim()
    def _update(self):
        global UPDATES
        UPDATES += 1
        if not self._paused:
            for i in range(self._steps_per_frame):
                self._sim.step()
    def run(self):
        while self._running:
            self._handle_inputs()
            self._update()
            self._renderer.render_frame(self._sim)
            pygame.display.flip()
            self._clock.tick(FPS)
        self._quit()
    def _quit(self):
        self._renderer.cleanup()
        pygame.quit()

    def _save_sim(self, filename="tempsave.json"):
        self._saves.save(sim_to_data(self._sim, self._steps_per_frame, self._paused), filename)

    def _load_sim(self, filename="tempsave.json"):
        data = self._saves.load(filename)
        self._sim = data_to_sim(data)
        self._sim.start_sim()
        self._steps_per_frame = data.settings.steps_per_frame
        self._paused = data.settings.paused

if __name__ == "__main__":
    app = APP()
    app.run()



