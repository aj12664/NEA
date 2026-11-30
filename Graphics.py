from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import ctypes
from abc import ABC, abstractmethod

#Shaders

VERTEX_SHADER = """
#version 330
//Variables we bring: on top is the vector position of our VBOs that will be passed in to location 0, bottom is the normal of the vector for lighting put into location 1
layout(location = 0) in vec3 attribute_Position;
layout(location = 1) in vec3 attribute_Normal;

/*All matrices: the top matrix is the model matrix and describes all transofrmations rolled into one rotation translation and scalars, this transforms the vector stored in the VBO to position in 3D space in the sim
The veiw matrix is defined by the camera matrix and decides how the coordinates are defined by the camera rotation so that we rotate the entire sim not the cameras veiw
Projection matrix determines if how the 3D coordinates are porojected onto a 2D screen and if points are rendered*/
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

//Data that is passed out of the shader after being calculated in the void
out vec3 fragPosition;
out vec3 normal;

//Applied to every vertex
void main(){
    fragPosition = vec3(model * vec4(attribute_Position, 1.0));
    // Ensures lighting is calculated correctly even if non uniform transforms are applied
    normal = mat3(transpose(inverse(model))) * attribute_Normal;
    //Passed directly to openGL to tell it where to draw vertex
    gl_Position = projection * view * model * vec4(attribute_Position, 1.0);
}
"""

FRAGMENT_SHADER = """
#version  330 core
//Variables coming directly from vertex shader
in vec3 fragPosition;
in vec3 normal;

out vec4 fragColours;

//I am doing phong shading and thus I need 3 light sources
uniform vec3 ambientLight;
uniform vec3 diffuseLight;
uniform vec3 specularLight;
//Ambient is light thus that even if a body occults the light source we can still see the dark side of said body
//Diffuse lighting calculated off rough surfaces using angle between light source and normal
//Specular provides highlights and is dependant on shineness of object

uniform float shininess;
uniform vec3 colour;
uniform vec3 lightDir;
uniform vec3 viewPosition;

void main(){
    //evaluating the lighting using phong reflection model
    vec3 ambient = ambientLight * colour;
    // This is the component of abient light done

    vec3 Norm = normalize(normal);
    vec3 LightDir = normalize(-lightDir);
    float difference = max(dot(Norm, LightDir), 0.0);
    vec3 diffuse = diffuseLight * difference * colour;
    // This will calculate the diffues component finding the dot product between the normal of the fragment and the light direction too find how much light will be represented

    vec3 viewDirection = normalize(viewPosition - fragPosition);
    vec3 reflectDirection = reflect(-LightDir, Norm);
    float spec = pow(max(dot(viewDirection, reflectDirection), 0.0), shininess);
    vec3 specular = specularLight * spec;
    //This will find the specular component of light and will ensure that we have highlights on our objects

    //Final calculation which sums all the lighting to get a complete colour to represent the specific fragment
    fragColours = vec4(ambient + diffuse + specular, 1.0);
}
"""
#Setting up matrices for shaders

def perspective_matrix(FOV, aspect_ratio, far_clip, near_clip):
    focalLength = 1.0 / np.tan(np.radians(FOV) / 2.0)
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = focalLength / aspect_ratio
    mat[1, 1] = focalLength
    mat[2, 2] = (far_clip + near_clip) / (near_clip - far_clip)
    mat[2, 3] = (2 * far_clip * near_clip) / (near_clip - far_clip)
    mat[3, 2] = -1.0
    return mat

def translation_matrix(translation):
    mat = np.identity(4, dtype=np.float32)
    mat[0, 3] = translation[0]
    mat[1, 3] = translation[1]
    mat[2, 3] = translation[2]
    return mat

def rotation_matrix(vector):
    direc = np.asarray(vector, dtype=np.float32)
    direc = direc / np.linalg.norm(direc)
    if abs(direc[1]) < 0.99:
        ref = np.array([0, 1, 0], dtype=np.float32)
    else:
        ref = np.array([1, 0, 0], dtype=np.float32)
    right = np.cross(ref, direc)
    right /= np.linalg.norm(right)
    up = np.cross(direc, right)
    mat = np.identity(4, dtype=np.float32)
    mat[0:3, 0] = right
    mat[0:3, 1] = up
    mat[0:3, 2] = direc
    return mat

def scale_matrix(SF):
    sm = np.identity(4, dtype=np.float32)
    sm[0, 0] = SF
    sm[1, 1] = SF
    sm[2, 2] = SF
    return sm

def look_at_matrix(cam, target, True_up):
    target = np.asarray(target, dtype=np.float32)
    cam = np.asarray(cam, dtype=np.float32)
    True_up = np.asarray(True_up, dtype=np.float32)
    nonNormForward = target - cam
    forward = nonNormForward / np.linalg.norm(nonNormForward)
    nonNormRight = np.cross(forward, True_up)
    right = nonNormRight / np.linalg.norm(nonNormRight)
    up = np.cross(right, forward)
    camera = np.zeros((4,4), dtype=np.float32)
    camera[0, 0:3] = right
    camera[1, 0:3] = up
    camera[2, 0:3] = -forward
    camera[3,3] = 1
    camera[0, 3] = -np.dot(right, cam)
    camera[1, 3] = -np.dot(up, cam)
    camera[2, 3] = np.dot(forward, cam)
    return camera


class Shaders():
    def __init__(self, vertex_shader, fragment_shader):
        self._shader = compileProgram(compileShader(vertex_shader, GL_VERTEX_SHADER),compileShader(fragment_shader, GL_FRAGMENT_SHADER))
    def use(self):
        glUseProgram(self._shader)

    def pass_mat(self, shaderName, matrix):
        matrix = np.asarray(matrix, dtype=np.float32)
        glUniformMatrix4fv(glGetUniformLocation(self._shader, shaderName), 1, GL_TRUE, matrix)
    def pass_vec(self, shaderName, vector):
        vector = np.asarray(vector, dtype=np.float32)
        glUniform3fv(glGetUniformLocation(self._shader, shaderName), 1, vector)
    def pass_float(self, shaderName, value):
        glUniform1f(glGetUniformLocation(self._shader, shaderName), value)
    def pass_int(self, shaderName, value):
        glUniform1i(glGetUniformLocation(self._shader, shaderName), value)
    def pass_bool(self, shaderName, value):
        glUniform1i(glGetUniformLocation(self._shader, shaderName), int(value))
    def delete(self):
        glDeleteProgram(self._shader)

class Mesh(ABC):
    def __init__(self):
        self.vao = None
        self.vbo = None
        self.ebo = None
        self.passToGPU()

    def passToGPU(self):
        #Makes mathematics easier by combining into one array
        Data = np.hstack((self.vertices, self.normals)).astype(np.float32).flatten()
        #Generates VBO VAO and EBO objects
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)
        #Binds VAO
        glBindVertexArray(self.vao)
        #Uploads vertices to GPU
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, Data.nbytes, Data, GL_STATIC_DRAW)
        #Uploads indices to GPU
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)
        #Position and normal attributes passed to the shader
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * Data.itemsize, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * Data.itemsize, ctypes.c_void_p(int(3 * Data.itemsize)))

        #Unbind VAO and VBO so that there are no modifications
        glBindVertexArray(0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def deleteFromGPU(self):
        #This ensures that the GPU memory is freed when the object is deleted
        if self.vbo is not None:
            glDeleteBuffers(1, self.vbo)
            self.vbo = None
            
        if self.ebo is not None:
            glDeleteBuffers(1, self.ebo)
            self.ebo = None
            
        if self.vao is not None:
            glDeleteVertexArrays(1, self.vao)
            self.vao = None

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, len(self.indices), GL_UNSIGNED_INT, ctypes.c_void_p(0))
        glBindVertexArray(0)

class SphereMesh(Mesh):
    def __init__(self, sf):
        BASE_STACKS = 9
        BASE_SECTORS = 18
        self.radius = 1.0
        self.sf = sf
        self.stacks = int(sf * BASE_STACKS)
        self.sectors = int(sf * BASE_SECTORS)
        self.vertices, self.normals, self.indices = self.generate_sphere_mesh(self.stacks, self.sectors)
        super().__init__()

    def generate_sphere_mesh(self, stacks, sectors):
        svertices = []
        snormals = []
        triangles = []
        for i in range(stacks+1):
            #Defines the current phi angle based on the current stack making sure angle goes from -pi by 2  to pi by 2
            phi = (np.pi * i / stacks) - (np.pi / 2)
            for j in range(sectors+1):
                #Defines current theta angle based on current sector going from 0 to 2pi
                theta = (2*j*np.pi)/sectors

                #Defines vertices based on current angles
                x = (self.radius * np.cos(phi) * np.cos(theta))
                y = (self.radius * np.cos(phi) * np.sin(theta))
                z = self.radius * np.sin(phi)

                svertices.append([x,y,z])
                snormals.append([x/self.radius, y/self.radius, z/self.radius])
        
        for i in range(stacks):
            for j in range(sectors):
                #Assembles the the triangles from our vertices A B C D
                # This is verticy A
                k1 = i * (sectors + 1) + j
                # This is verticy C
                k2 = k1 + sectors + 1
                #K1 + 1 is verticy B
                #K2 + 1 is verticy D
                triangles.append([k1, k2, k1+1])
                triangles.append([k2, k2+1, k1+1])
        
        return np.array(svertices, dtype=np.float32), np.array(snormals, dtype=np.float32), np.array(triangles, dtype=np.int32).flatten()

class VectorMesh(Mesh):
    def __init__(self, sectors):
        BASE_C_RADIUS = 2
        BASE_C_LENGTH = 20
        BASE_CO_HEIGHT = 8
        self._sectors = sectors
        self._cylinder_length = BASE_C_LENGTH
        self._cylinder_radius = BASE_C_RADIUS
        self._cone_height = BASE_CO_HEIGHT
        self._cone_radius = self._cone_height / 2
        self.vertices, self.normals, self.indices = self.generate_vector_mesh(self._sectors)
        super().__init__()

    def generate_vector_mesh(self, sectors):
        #Cylinder
        cvertices = []
        cnormals = []
        ctriangles = []
        thetas = 2 * np.pi * np.arange(sectors + 1) / sectors
        #Cylinder body
        for i in range(sectors + 1):
            x = np.cos(thetas[i])
            y = np.sin(thetas[i])
            #Bottom
            cvertices.append([self._cylinder_radius * x, self._cylinder_radius * y, 0])
            cnormals.append([x, y, 0])
            #Top
            cvertices.append([self._cylinder_radius * x, self._cylinder_radius * y, self._cylinder_length])
            cnormals.append([x, y, 0])
        
        cvertices.append([0,0,0])
        cnormals.append([0,0,-1])
        middle = len(cvertices) - 1
        for i in range(sectors):
            k = i * 2
            ctriangles.append([k, k+2, k+1])
            ctriangles.append([k+1, k+2, k+3])

            #Cylinder bottom
            ctriangles.append([k, k+2, middle])

        #Cone
        for i in range(sectors+1):
            x = np.cos(thetas[i])
            y = np.sin(thetas[i])

            cvertices.append([self._cone_radius * x, self._cone_radius * y, self._cylinder_length])
            n = np.hypot(self._cone_height, self._cone_radius)
            cnormals.append([x * self._cone_height / n, y * self._cone_height / n, self._cone_radius / n])
        #Cone top
        cvertices.append([0, 0, self._cylinder_length + self._cone_height])
        cnormals.append([0, 0, 1])

        top = len(cvertices) - 1
        for i in range(sectors):
            k = middle + i + 1
            k1 = i * 2 + 1
            ctriangles.append([k, k+1, top])

            #Cone bottom
            ctriangles.append([k, k1, k+1])
            ctriangles.append([k+1, k1, k1+2])

        return np.array(cvertices, dtype=np.float32), np.array(cnormals, dtype=np.float32), np.array(ctriangles, dtype=np.int32).flatten()

class Camera():
    def __init__(self, pos, yaw, pitch, FOV, aspect_ratio, near_clip, far_clip, sens, speed):
        self._pos = np.asarray(pos, dtype=np.float32)
        self._yaw = yaw
        self._pitch = pitch
        self._FOV = FOV
        self._aspect_ratio = aspect_ratio
        self._near_clip = near_clip
        self._far_clip = far_clip
        self._sens = sens
        self._speed = speed

    def _front(self):
        #Converts angles to direction vector#
        x = np.sin(self._yaw) * np.cos(self._pitch)
        y = np.sin(self._pitch)
        z = -np.cos(self._yaw) * np.cos(self._pitch)
        return np.array([x, y, z])
    def pos(self):
        return self._pos
    def view_matrix(self):
        return look_at_matrix(self._pos, self._pos + self._front(), np.array([0,1,0]))
    def projection_matrix(self):
        return perspective_matrix(self._FOV, self._aspect_ratio, self._far_clip, self._near_clip)
    def set_aspect_ratio(self, width, height):
        if height == 0:
            height = 1
        self._aspect_ratio = width / height
    def turn(self, dx, dy):
        self._yaw += dx * self._sens
        self._pitch -= dy * self._sens
        #Stops going to pi to prevent division by zero
        self._pitch = max(-1.55334, min(1.55334, self._pitch))
    def move_forward(self, ds):
        self._pos += self._front() * ds * self._speed
    def reset(self, pos, dir):
        self._pos = np.asarray(pos, dtype=np.float32)
        dnonNorm = np.asarray(dir, dtype=np.float32) - self._pos
        d = dnonNorm / np.linalg.norm(dnonNorm)
        self._yaw = np.atan2(d[0], -d[2])
        self._pitch = np.asin(d[1])


class DirectionalLight():
    def __init__(self, dir, ambient_light, diffuse_light, specular_light):
        dir = np.asarray(dir, dtype=np.float32)
        self.direction = np.array(dir/np.linalg.norm(dir), dtype=np.float32)
        self.ambient_light = np.array(ambient_light, dtype=np.float32)
        self.diffuse_light = np.array(diffuse_light, dtype=np.float32)
        self.specular_light = np.array(specular_light, dtype=np.float32)

    def pass_to_shader(self, shader):
        shader.pass_vec("lightDir", self.direction)
        shader.pass_vec("ambientLight", self.ambient_light)
        shader.pass_vec("diffuseLight", self.diffuse_light)
        shader.pass_vec("specularLight", self.specular_light)

class Renderer():
    def __init__(self, shader, sphere_mesh, vector_mesh, cam, light):
            self._shader = shader
            self._sphere_mesh = sphere_mesh
            self._vector_mesh = vector_mesh
            self._cam = cam
            self._light = light

            glEnable(GL_DEPTH_TEST)
            self._shader.use()
            self._light.pass_to_shader(shader)
            self._shader.pass_float("shininess", 32)

    def render_frame(self, simulation):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._shader.use()
        self._shader.pass_mat("view", self._cam.view_matrix())
        self._shader.pass_mat("projection", self._cam.projection_matrix())
        self._shader.pass_vec("viewPosition", self._cam.pos())
        for body in simulation.bodies():
            self._draw_body(body)
            self._draw_vector(body, body.velvec(), (1.0, 0.0, 0.0))
            self._draw_vector(body, body.accvec(), (0.0, 0.0, 1.0))

    def _display_radius(self, body):
        MIN_RADIUS = 0.03
        MAX_RADIUS = 0.3
        SF = 2000.0
        return min(max(body.radius() * SF, MIN_RADIUS), MAX_RADIUS)

    def _draw_body(self, body):
        model = np.dot(translation_matrix(body.posvec()), scale_matrix(self._display_radius(body)))
        self._shader.pass_mat("model", model)
        self._shader.pass_vec("colour", body.colour())
        self._sphere_mesh.draw()

    def _draw_vector(self, body, vector, colour):
        MIN_LENGTH = 0.02
        MAX_LENGTH = 0.2
        magnitude = np.linalg.norm(vector)
        if magnitude < 1e-12:
            return
        length = min(max(0.5 * np.log10(1 + magnitude), MIN_LENGTH), MAX_LENGTH)
        direction = vector / magnitude
        start = body.posvec() + direction * self._display_radius(body)
        model = np.dot(translation_matrix(start),np.dot(rotation_matrix(direction), scale_matrix(length / 28)))
        self._shader.pass_mat("model", model)
        self._shader.pass_vec("colour", colour)
        self._vector_mesh.draw()
    
    def resize(self, width, height):
        glViewport(0, 0, width, height)
        self._cam.set_aspect_ratio(width, height)

    def cleanup(self):
        self._sphere_mesh.deleteFromGPU()
        self._vector_mesh.deleteFromGPU()
        self._shader.delete()
