from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import ctypes

#Shaders

VERTEX_SHADER = """
#version 330
//Variables we bring: on top is the vector position of our VBOs that will be passed in to location 0, bottom is the normal of the vector for lighting put into location 1
location(location = 0) in vec3 attribute_Position;
location(location = 1) in vec3 attribute_Normal;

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
    normal = mat3(transpose(inverse(model)));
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

class SphereMesh():
    def __init__(self, radius, sf):
        BASE_STACKS = 9
        BASE_SECTORS = 18
        self.radius = radius
        self.sf = sf
        self.stacks = sf * BASE_STACKS
        self.sectors = sf * BASE_SECTORS
        self.vertices, self.normals, self.indices = self.generate_sphere_mesh(radius, self.stacks, self.sectors)
        self.vao = None
        self.vbo = None
        self.ebo = None
        self.passToGPU()

    def generate_sphere_mesh(radius, stacks, sectors):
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
                x = (radius * np.cos(phi) * np.cos(theta))
                y = (radius * np.cos(phi) * np.sin(theta))
                z = radius * np.sin(phi)

                svertices.append([x,y,z])
                snormals.append([x/radius, y/radius, z/radius])
        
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

    def passToGPU(self):
        #Makes mathematics easier by combining into one array
        sphereData = np.hstack((self.vertices, self.normals)).astype(np.float32)
        #Generates VBO VAO and EBO objects
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)
        #Binds VAO
        glBindVertexArray(self.vao)
        #Uploads vertices to GPU
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, sphereData.nbytes, sphereData, GL_STATIC_DRAW)
        #Uploads indices to GPU
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, self.indices.nbytes, self.indices, GL_STATIC_DRAW)
        #Position and normal attributes passed to the shader
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sphereData.itemsize, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sphereData.itemsize, ctypes.c_void_p(int(3 * sphereData.itemsize)))

        #Unbind VAO and VBO so that there are no modifications
        glBindVertexArray(0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
    def deleteFromGPU(self):
        #This ensures that the GPU memory is freed when the object is deleted
        if self.vbo is not None:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = None
            
        if self.ebo is not None:
            glDeleteBuffers(1, [self.ebo])
            self.ebo = None
            
        if self.vao is not None:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = None
        