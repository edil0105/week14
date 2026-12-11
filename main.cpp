// =====================================================================
//  КОМПЬЮТЕРЛІК ГРАФИКА — бір файлдық жоба
//
//  1-АПТА:    терезе, фон анимациясы, FPS
//  СЕМИНАР 4: uniform, dt, цикл "жаңарту (update)" және "сызу (draw)"
//  5-АПТА:    индекс буфері (EBO), glDrawElements
//  7-АПТА:    координаттар кеңістіктері, MVP
//  8-АПТА:    тереңдік буфері, back-face culling
//  9-АПТА:    камера моделі, LookAt, пернетақтамен жылжу
//  10-АПТА:   толық еркін камера — тінтуір (yaw/pitch), дөңгелек (fov)
//  11-АПТА:   текстуралар — stb_image, UV, орау, сүзгі, mipmap
//  12-АПТА:   бірнеше текстура, текстура бірліктері
//  13-АПТА:   нормальдар, normalMatrix, ambient + diffuse (Ламберт)
//  14-АПТА:   ТОЛЫҚ БЛИНН-ФОНГ — viewPos, Material/Light құрылымдары,
//             жарты бұрыш векторы, жылтырлық картасы, әлсіреу
//             - базалық:     viewPos, struct-тар, halfway, specularMap, Kc/Kl/Kq
//             - 1-тапсырма:  B — Фонг ↔ Блинн-Фонг
//             - 2-тапсырма:  [ / ] — shininess 2 … 256 (көбейту арқылы)
//             - 3-тапсырма:  жарық көзі сахна бойынша жүреді, ақ куб болып сызылады
//             - 4-тапсырма:  1 2 3 — әлсіреу жиындары (7 / 20 / 100), 0 — базалық
//             - 5-тапсырма:  4 5 6 — картамен / картасыз / терістелген карта
//             - қосымша:     Қ1 F1 F2 F3 (F4) — материалдар, Қ2 7 — түрлі-түсті жарық,
//                            Қ3 8 — екі жарық көзі, Қ4 9 — прожектор (фонарь)
//
//  Басқару:
//      Тінтуір / дөңгелек      — қарау / fov
//      W A S D, Space, Ctrl    — жүру, Shift — жүгіру
//      G                       — жарық көзін тоқтату / жүргізу
//      ← → ↑ ↓, PgUp / PgDn    — тоқтатылған жарық көзін жылжыту
//      B, [ ]                  — модель, shininess
//      0 1 2 3                 — әлсіреу: базалық / 7 / 20 / 100
//      4 5 6                   — жылтырлық картасы: бар / жоқ / терістелген
//      F1 F2 F3 F4             — резеңке / пластик / хром / әдепкі
//      7 8 9                   — түрлі-түсті жарық / екі көз / прожектор
//      H                       — шам кубы, T — кубтарды айналдыру
//      P                       — күйді консольге шығару
//      R                       — бәрін бастапқы күйге қайтару
//      I  K  M                 — invert Y / pitch шектеуі / тінтуір режимі
//      F12  ESC                — скриншот / шығу
//
//  Іске қосу:  ./build/bin/cg                — қалыпты режим
//              ./build/bin/cg --screenshots  — README-дегі скриншоттар
// =====================================================================

#include <glad/gl.h>      // МІНДЕТТІ: glad әрқашан GLFW-дан БҰРЫН
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>      // std::min / std::max (2-тапсырма)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif
#ifndef SCREENSHOT_DIR
#define SCREENSHOT_DIR "screenshots"
#endif

int gWidth = 800, gHeight = 600;

// =====================================================================
//  10-АПТА: КАМЕРА
// =====================================================================
struct Camera {
    glm::vec3 pos;
    glm::vec3 front;
    glm::vec3 up;
};

// 14-апта: кубтар z осі бойымен тізбектеліп тұр — камера қиғаш қарайды,
// әйтпесе алдыңғы куб артындағыларды жауып қалады
const glm::vec3 START_CAM_POS   (3.5f, 1.8f, 5.0f);
const glm::vec3 START_CAM_TARGET(0.0f, -0.3f, -3.0f);

Camera freeCam = { START_CAM_POS, glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f) };
glm::vec3& camPos   = freeCam.pos;
glm::vec3& camFront = freeCam.front;
glm::vec3& camUp    = freeCam.up;

const float START_FOV = 45.0f;

float yaw   = -90.0f;
float pitch =   0.0f;
float lastX = 400.0f;
float lastY = 300.0f;
bool  firstMouse = true;
float fov   = START_FOV;

const float FOV_MIN =  1.0f;
const float FOV_MAX = 90.0f;

bool pitchLimit = true;
bool invertY    = false;
// WSL-де (WSLg) курсорды ұстау дұрыс жұмыс істемейді — сүйреу режимінен бастаймыз
bool dragMode   = std::getenv("WSL_DISTRO_NAME") != nullptr;

float angle = 0.0f;   // кубтардың айналу бұрышы (T)

// =====================================================================
//  14-АПТА: ЖАРЫҚ ПЕН МАТЕРИАЛ КҮЙІ
// =====================================================================

// 4-тапсырма: дәрістегі кесте (+ базалық бөлімдегі жиын, қашықтығы ~50)
struct Attenuation {
    const char* name;
    float Kc, Kl, Kq;
};
const Attenuation ATTENUATIONS[] = {
    {"50 (базалық)", 1.0f, 0.09f,  0.032f },   // 0
    {"7",            1.0f, 0.7f,   1.8f   },   // 1
    {"20",           1.0f, 0.22f,  0.20f  },   // 2
    {"100",          1.0f, 0.045f, 0.0075f},   // 3
};

// Қ1: материал пресеттері. 0 — әдепкі (базалық бөлімдегі 1.0 / 32)
struct MaterialPreset {
    const char* name;
    float specular;
    float shininess;
};
const MaterialPreset MATERIALS[] = {
    {"әдепкі",  1.0f,  32.0f },
    {"резеңке", 0.1f,   4.0f },   // F1
    {"пластик", 0.6f,  32.0f },   // F2
    {"хром",    1.0f, 128.0f },   // F3
};

// 5-тапсырма: жылтырлық картасының режимі
const char* SPEC_MODE_NAMES[] = { "картамен", "картасыз vec3(1.0)", "терістелген" };

struct State {
    bool  blinn      = true;    // 1-тапсырма
    float shininess  = 32.0f;   // 2-тапсырма
    bool  moving     = true;    // 3-тапсырма
    int   att        = 0;       // 4-тапсырма: ATTENUATIONS индексі
    int   specMode   = 0;       // 5-тапсырма: 0 / 1 / 2
    int   material   = 0;       // Қ1
    bool  colorLight = false;   // Қ2
    bool  twoLights  = false;   // Қ3
    bool  spotlight  = false;   // Қ4
    bool  showLamp   = true;
    bool  rotate     = false;
};

State     st;
glm::vec3 lightPos(1.2f, 1.0f, 2.0f);
float     lightTime = 0.0f;     // жарық көзінің "сағаты" (G тоқтатқанда тұрып қалады)

// 3-тапсырма: PDF-тегі траектория
glm::vec3 movingLightPos(float t) {
    return glm::vec3(2.0f * sin(t * 0.7f),
                     1.0f + 0.5f * sin(t * 0.4f),
                     2.0f * cos(t * 0.7f));
}

// Қ3: екінші көз — орбитаның қарсы жағында
glm::vec3 secondLightPos(const glm::vec3& p) {
    return glm::vec3(-p.x, p.y, -p.z);
}

// Қ2: уақыт бойынша өзгеретін түс
glm::vec3 rainbowColor(float t) {
    return glm::vec3(sin(t * 2.0f) * 0.5f + 0.5f,
                     sin(t * 0.7f) * 0.5f + 0.5f,
                     sin(t * 1.3f) * 0.5f + 0.5f);
}

const glm::vec3 WHITE(1.0f, 1.0f, 1.0f);
const glm::vec3 RED  (1.0f, 0.15f, 0.1f);    // Қ3: бірінші көз
const glm::vec3 BLUE (0.15f, 0.35f, 1.0f);   // Қ3: екінші көз

// =====================================================================
//  Callback-тер (10-апта)
// =====================================================================
void updateCameraFront() {
    glm::vec3 dir;
    dir.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    dir.y = sin(glm::radians(pitch));
    dir.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    camFront = glm::normalize(dir);
}

// Камераны берілген нүктеге бұру: front → yaw/pitch
void aimCamera(const glm::vec3& pos, const glm::vec3& target) {
    camPos = pos;
    glm::vec3 d = glm::normalize(target - pos);
    pitch = glm::degrees(asin(d.y));
    yaw   = glm::degrees(atan2(d.z, d.x));
    updateCameraFront();
}

void mouse_callback(GLFWwindow* window, double xpos, double ypos) {
    if (dragMode && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) != GLFW_PRESS) {
        lastX = (float)xpos;
        lastY = (float)ypos;
        firstMouse = false;
        return;
    }
    if (firstMouse) {
        lastX = (float)xpos;
        lastY = (float)ypos;
        firstMouse = false;
    }

    float xoffset = (float)xpos - lastX;
    float yoffset = lastY - (float)ypos;
    if (invertY) yoffset = -yoffset;
    lastX = (float)xpos;
    lastY = (float)ypos;

    const float sensitivity = 0.1f;
    yaw   += xoffset * sensitivity;
    pitch += yoffset * sensitivity;

    if (yaw >  360.0f) yaw -= 360.0f;
    if (yaw < -360.0f) yaw += 360.0f;

    if (pitchLimit) {
        if (pitch >  89.0f) pitch =  89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    }
    updateCameraFront();
}

void scroll_callback(GLFWwindow*, double, double yoffset) {
    fov -= (float)yoffset;
    if (fov < FOV_MIN) fov = FOV_MIN;
    if (fov > FOV_MAX) fov = FOV_MAX;
}

void framebuffer_size_callback(GLFWwindow*, int width, int height) {
    if (width == 0 || height == 0) return;
    gWidth  = width;
    gHeight = height;
    glViewport(0, 0, width, height);
}

std::vector<unsigned char> readFramebuffer() {
    std::vector<unsigned char> pixels((size_t)gWidth * gHeight * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, gWidth, gHeight, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    return pixels;
}

void writePng(const std::string& path, int w, int h, const std::vector<unsigned char>& px) {
    stbi_flip_vertically_on_write(1);
    if (stbi_write_png(path.c_str(), w, h, 3, px.data(), w * 3))
        std::cout << "Скриншот: " << path << "\n";
    else
        std::cerr << "Скриншот сақталмады: " << path << "\n";
}

void saveScreenshot(const std::string& path) {
    writePng(path, gWidth, gHeight, readFramebuffer());
}

// Бір рет басу: перне басылған СӘТТЕ ғана true (10-аптадағы bNow && !bWas әдісі)
bool keyPressedOnce(GLFWwindow* window, int key) {
    static bool last[GLFW_KEY_LAST + 1] = {};
    bool now   = glfwGetKey(window, key) == GLFW_PRESS;
    bool fired = now && !last[key];
    last[key]  = now;
    return fired;
}

void applyMouseMode(GLFWwindow* window) {
    glfwSetInputMode(window, GLFW_CURSOR, dragMode ? GLFW_CURSOR_NORMAL : GLFW_CURSOR_DISABLED);
    firstMouse = true;
}

void resetCamera() {
    fov = START_FOV;
    aimCamera(START_CAM_POS, START_CAM_TARGET);
}

const char* yesNo(bool b) { return b ? "иә" : "жоқ"; }

void printState() {
    const Attenuation& a = ATTENUATIONS[st.att];
    std::printf("camPos = (%.2f, %.2f, %.2f)  yaw = %.1f  pitch = %.1f  fov = %.1f\n",
                camPos.x, camPos.y, camPos.z, yaw, pitch, fov);
    std::printf("lightPos = (%.2f, %.2f, %.2f)  жүріп тұр: %s\n",
                lightPos.x, lightPos.y, lightPos.z, yesNo(st.moving));
    std::printf("%s  shininess = %.1f  материал: %s  карта: %s\n",
                st.blinn ? "Блинн-Фонг" : "Фонг", st.shininess,
                MATERIALS[st.material].name, SPEC_MODE_NAMES[st.specMode]);
    std::printf("әлсіреу %s: Kc = %.3f  Kl = %.3f  Kq = %.4f\n", a.name, a.Kc, a.Kl, a.Kq);
    std::printf("түрлі-түсті: %s  екі көз: %s  прожектор: %s\n",
                yesNo(st.colorLight), yesNo(st.twoLights), yesNo(st.spotlight));
}

void toggle(bool& flag, const char* name) {
    flag = !flag;
    std::cout << name << ": " << (flag ? "ҚОСУЛЫ" : "ӨШІРУЛІ") << "\n";
}

void setMaterial(int i) {
    st.material  = i;
    st.shininess = MATERIALS[i].shininess;
    std::printf("Материал: %s (specular %.1f, shininess %.0f)\n",
                MATERIALS[i].name, MATERIALS[i].specular, MATERIALS[i].shininess);
}

// =====================================================================
//  Пернетақта — әр кадрда
// =====================================================================
void processInput(GLFWwindow* window, float dt) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    // --- Жылжу (9–10-апта) ---
    float camSpeed = 2.5f * dt;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) camSpeed *= 3.0f;

    glm::vec3 right = glm::normalize(glm::cross(camFront, camUp));
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camPos += camSpeed * camFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camPos -= camSpeed * camFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camPos -= camSpeed * right;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camPos += camSpeed * right;
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        camPos += camSpeed * glm::vec3(0.0f, 1.0f, 0.0f);
    if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
        camPos -= camSpeed * glm::vec3(0.0f, 1.0f, 0.0f);

    // --- 3-тапсырма: жарық көзі. G — тоқтату, тоқтаған кезде көрсеткілермен жылжыту ---
    if (keyPressedOnce(window, GLFW_KEY_G)) toggle(st.moving, "Жарық көзі жүріп тұр (3-тапсырма)");
    if (!st.moving) {
        float lightSpeed = 2.0f * dt;
        if (glfwGetKey(window, GLFW_KEY_LEFT)      == GLFW_PRESS) lightPos.x -= lightSpeed;
        if (glfwGetKey(window, GLFW_KEY_RIGHT)     == GLFW_PRESS) lightPos.x += lightSpeed;
        if (glfwGetKey(window, GLFW_KEY_UP)        == GLFW_PRESS) lightPos.z -= lightSpeed;
        if (glfwGetKey(window, GLFW_KEY_DOWN)      == GLFW_PRESS) lightPos.z += lightSpeed;
        if (glfwGetKey(window, GLFW_KEY_PAGE_UP)   == GLFW_PRESS) lightPos.y += lightSpeed;
        if (glfwGetKey(window, GLFW_KEY_PAGE_DOWN) == GLFW_PRESS) lightPos.y -= lightSpeed;
    }

    // --- 1-тапсырма: B ---
    if (keyPressedOnce(window, GLFW_KEY_B)) {
        st.blinn = !st.blinn;
        std::cout << "Модель: " << (st.blinn ? "Блинн-Фонг" : "Фонг") << "\n";
    }

    // --- 2-тапсырма: [ ] — көбейту арқылы, сондықтан 2…256 аралығы біркелкі жүріледі ---
    if (glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS)
        st.shininess = std::min(256.0f, st.shininess * (1.0f + 1.5f * dt));
    if (glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS)
        st.shininess = std::max(2.0f, st.shininess / (1.0f + 1.5f * dt));

    // --- 4-тапсырма: әлсіреу жиындары ---
    const int attKeys[] = { GLFW_KEY_0, GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3 };
    for (int i = 0; i < 4; i++) {
        if (keyPressedOnce(window, attKeys[i])) {
            st.att = i;
            const Attenuation& a = ATTENUATIONS[i];
            std::printf("Әлсіреу %s: Kc = %.1f  Kl = %.3f  Kq = %.4f\n", a.name, a.Kc, a.Kl, a.Kq);
        }
    }

    // --- 5-тапсырма: жылтырлық картасы ---
    const int specKeys[] = { GLFW_KEY_4, GLFW_KEY_5, GLFW_KEY_6 };
    for (int i = 0; i < 3; i++) {
        if (keyPressedOnce(window, specKeys[i])) {
            st.specMode = i;
            std::cout << "Жылтырлық картасы: " << SPEC_MODE_NAMES[i] << "\n";
        }
    }

    // --- Қосымша ---
    if (keyPressedOnce(window, GLFW_KEY_F1)) setMaterial(1);
    if (keyPressedOnce(window, GLFW_KEY_F2)) setMaterial(2);
    if (keyPressedOnce(window, GLFW_KEY_F3)) setMaterial(3);
    if (keyPressedOnce(window, GLFW_KEY_F4)) setMaterial(0);
    if (keyPressedOnce(window, GLFW_KEY_7)) toggle(st.colorLight, "Түрлі-түсті жарық (Қ2)");
    if (keyPressedOnce(window, GLFW_KEY_8)) toggle(st.twoLights,  "Екі жарық көзі (Қ3)");
    if (keyPressedOnce(window, GLFW_KEY_9)) toggle(st.spotlight,  "Прожектор (Қ4)");
    if (keyPressedOnce(window, GLFW_KEY_H)) toggle(st.showLamp,   "Шам кубы");
    if (keyPressedOnce(window, GLFW_KEY_T)) toggle(st.rotate,     "Кубтардың айналуы");

    // --- 10-аптадан қалған пернелер ---
    if (keyPressedOnce(window, GLFW_KEY_I)) {
        invertY = !invertY;
        std::cout << "invertY = " << (invertY ? "true" : "false") << "\n";
    }
    if (keyPressedOnce(window, GLFW_KEY_P)) printState();
    if (keyPressedOnce(window, GLFW_KEY_R)) {
        resetCamera();
        st = State();
        angle = 0.0f;
        std::cout << "Бәрі бастапқы күйде\n";
    }
    if (keyPressedOnce(window, GLFW_KEY_K)) {
        pitchLimit = !pitchLimit;
        if (pitchLimit) {
            if (pitch >  89.0f) pitch =  89.0f;
            if (pitch < -89.0f) pitch = -89.0f;
            updateCameraFront();
        }
        std::cout << "pitch шектеуі: " << (pitchLimit ? "ҚОСУЛЫ" : "ӨШІРУЛІ") << "\n";
    }
    if (keyPressedOnce(window, GLFW_KEY_M)) {
        dragMode = !dragMode;
        applyMouseMode(window);
        std::cout << "Тінтуір режимі: " << (dragMode ? "сүйреу (ЛКМ басулы)" : "FPS") << "\n";
    }
    if (keyPressedOnce(window, GLFW_KEY_F12)) {
        static int shot = 1;
        saveScreenshot(std::string(SCREENSHOT_DIR) + "/shot-" + std::to_string(shot++) + ".png");
    }
}

// =====================================================================
//  ШЕЙДЕРЛЕР
// =====================================================================
const char* vertexSrc = R"glsl(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aTexCoord;
layout (location = 2) in vec3 aNormal;

out vec3 FragPos;
out vec3 Normal;
out vec2 vTexCoord;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat3 normalMatrix;
uniform vec2 uvScale;        // еден үшін текстураны қайталау (кубтарда 1, 1)

void main() {
    FragPos     = vec3(model * vec4(aPos, 1.0));     // дүниелік кеңістік
    Normal      = normalMatrix * aNormal;
    vTexCoord   = aTexCoord * uvScale;
    gl_Position = projection * view * vec4(FragPos, 1.0);
}
)glsl";

// 14-апта: толық Блинн-Фонг. struct-тар uniform-нан ЖОҒАРЫ (2-жиі кететін қате).
const char* fragmentSrc = R"glsl(
#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 vTexCoord;

out vec4 FragColor;

struct Material {
    vec3  ambient;
    vec3  diffuse;
    vec3  specular;
    float shininess;
};

struct Light {
    vec3  position;
    vec3  ambient;
    vec3  diffuse;
    vec3  specular;
    float Kc, Kl, Kq;
};

uniform Material material;
uniform Light    light;
uniform Light    light2;          // Қ3: екінші жарық көзі
uniform bool     twoLights;       // Қ3

uniform vec3 viewPos;             // 1-қадам: render циклінде жаңарады

uniform sampler2D diffuseMap;     // 0-бірлік: container.png
uniform sampler2D specularMap;    // 1-бірлік: container_specular.png

uniform bool useBlinn;            // 1-тапсырма
uniform int  specMode;            // 5-тапсырма: 0 карта, 1 vec3(1.0), 2 терістелген

uniform bool  spotlight;          // Қ4: light — прожектор
uniform vec3  spotDir;            // прожектор қарайтын бағыт
uniform float cutOff;             // ішкі конус, cos(12.5°)
uniform float outerCutOff;        // сыртқы конус, cos(17.5°) — жұмсақ шет

vec3 specMapValue() {
    vec3 m = texture(specularMap, vTexCoord).rgb;
    if (specMode == 1) return vec3(1.0);         // а) картасыз
    if (specMode == 2) return vec3(1.0) - m;     // ә) терістелген
    return m;
}

vec3 calcLight(Light L, vec3 norm, vec3 viewDir, vec3 texColor, vec3 specMap, bool spot) {
    vec3 lightDir = normalize(L.position - FragPos);      // беттен жарыққа қарай

    // ambient
    vec3 ambient = L.ambient * material.ambient * texColor;

    // diffuse (13-апта, Ламберт)
    float diff   = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = L.diffuse * (diff * material.diffuse) * texColor;

    // specular: 1-тапсырма — Фонг немесе Блинн-Фонг
    float spec;
    if (useBlinn) {
        vec3 halfway = normalize(lightDir + viewDir);     // ҚОСУ (3-жиі кететін қате)
        spec = pow(max(dot(norm, halfway), 0.0), material.shininess);
    } else {
        vec3 reflectDir = reflect(-lightDir, norm);
        spec = pow(max(dot(reflectDir, viewDir), 0.0), material.shininess);
    }
    // Жарық беттің артында болса (diff = 0), дақ та болмауы керек
    if (diff <= 0.0) spec = 0.0;
    vec3 specular = L.specular * spec * material.specular * specMap;

    // Қ4: конустан тыс — тек ambient, шеті smoothstep-пен жұмсартылған
    if (spot) {
        float theta     = dot(lightDir, normalize(-spotDir));
        float intensity = smoothstep(outerCutOff, cutOff, theta);
        diffuse  *= intensity;
        specular *= intensity;
    }

    // 5-қадам: әлсіреу ҮШ құраушыға да (5-жиі кететін қате)
    float d   = length(L.position - FragPos);
    float att = 1.0 / (L.Kc + L.Kl * d + L.Kq * d * d);
    ambient  *= att;
    diffuse  *= att;
    specular *= att;

    return ambient + diffuse + specular;
}

void main() {
    vec3 norm     = normalize(Normal);
    vec3 viewDir  = normalize(viewPos - FragPos);         // беттен камераға қарай
    vec3 texColor = texture(diffuseMap, vTexCoord).rgb;
    vec3 specMap  = specMapValue();

    vec3 result = calcLight(light, norm, viewDir, texColor, specMap, spotlight);
    if (twoLights)
        result += calcLight(light2, norm, viewDir, texColor, specMap, false);

    FragColor = vec4(result, 1.0);
}
)glsl";

// --- 3-тапсырма: шам кубы — өте қарапайым шейдер ---
const char* lampVertexSrc = R"glsl(
#version 330 core
layout (location = 0) in vec3 aPos;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main() {
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
)glsl";

const char* lampFragmentSrc = R"glsl(
#version 330 core
out vec4 FragColor;
uniform vec3 lampColor;      // ақ; Қ2, Қ3-те жарықтың өз түсі
void main() {
    FragColor = vec4(lampColor, 1.0);
}
)glsl";

// Прицел үшін түсті шейдер
const char* colorVertexSrc = R"glsl(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
uniform mat4 model;
out vec3 vColor;
void main() {
    gl_Position = model * vec4(aPos, 1.0);
    vColor = aColor;
}
)glsl";

const char* colorFragmentSrc = R"glsl(
#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
)glsl";

GLuint compileShader(GLenum type, const char* src) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetShaderInfoLog(shader, 1024, nullptr, log);
        std::cerr << "Shader compile error:\n" << log << "\n";
    }
    return shader;
}

GLuint createShaderProgram(const char* vsSrc, const char* fsSrc) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetProgramInfoLog(program, 1024, nullptr, log);
        std::cerr << "Program link error:\n" << log << "\n";
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return program;
}

// =====================================================================
//  11-аптадағы loadTexture — СОЛ ҚАЛПЫНДА
// =====================================================================
unsigned int loadTexture(const char* path) {
    unsigned int id;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    stbi_set_flip_vertically_on_load(true);

    int w, h, n;
    unsigned char* data = stbi_load(path, &w, &h, &n, 0);
    if (data) {
        GLenum fmt = (n == 4) ? GL_RGBA : (n == 1) ? GL_RED : GL_RGB;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, fmt, GL_UNSIGNED_BYTE, data);
        glGenerateMipmap(GL_TEXTURE_2D);
        std::cout << path << "  " << w << "x" << h << "  арна: " << n << std::endl;
    } else {
        std::cerr << "Сурет жүктелмеді: " << path << std::endl;
    }
    stbi_image_free(data);
    return id;
}

// =====================================================================
//  ГЕОМЕТРИЯ — 13-аптадағы куб: поз + UV + нормаль (stride 8)
// =====================================================================
const float cubeVertices[] = {
    //  поз                   UV            нормаль
    // алдыңғы жақ (z = +0.5) → (0, 0, 1)
    -0.5f, -0.5f,  0.5f,   0.0f, 0.0f,   0.0f,  0.0f,  1.0f,
     0.5f, -0.5f,  0.5f,   1.0f, 0.0f,   0.0f,  0.0f,  1.0f,
     0.5f,  0.5f,  0.5f,   1.0f, 1.0f,   0.0f,  0.0f,  1.0f,
    -0.5f, -0.5f,  0.5f,   0.0f, 0.0f,   0.0f,  0.0f,  1.0f,
     0.5f,  0.5f,  0.5f,   1.0f, 1.0f,   0.0f,  0.0f,  1.0f,
    -0.5f,  0.5f,  0.5f,   0.0f, 1.0f,   0.0f,  0.0f,  1.0f,
    // артқы жақ (z = -0.5) → (0, 0, -1)
     0.5f, -0.5f, -0.5f,   0.0f, 0.0f,   0.0f,  0.0f, -1.0f,
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f,   0.0f,  0.0f, -1.0f,
    -0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   0.0f,  0.0f, -1.0f,
     0.5f, -0.5f, -0.5f,   0.0f, 0.0f,   0.0f,  0.0f, -1.0f,
    -0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   0.0f,  0.0f, -1.0f,
     0.5f,  0.5f, -0.5f,   0.0f, 1.0f,   0.0f,  0.0f, -1.0f,
    // сол жақ (x = -0.5) → (-1, 0, 0)
    -0.5f, -0.5f, -0.5f,   0.0f, 0.0f,  -1.0f,  0.0f,  0.0f,
    -0.5f, -0.5f,  0.5f,   1.0f, 0.0f,  -1.0f,  0.0f,  0.0f,
    -0.5f,  0.5f,  0.5f,   1.0f, 1.0f,  -1.0f,  0.0f,  0.0f,
    -0.5f, -0.5f, -0.5f,   0.0f, 0.0f,  -1.0f,  0.0f,  0.0f,
    -0.5f,  0.5f,  0.5f,   1.0f, 1.0f,  -1.0f,  0.0f,  0.0f,
    -0.5f,  0.5f, -0.5f,   0.0f, 1.0f,  -1.0f,  0.0f,  0.0f,
    // оң жақ (x = +0.5) → (1, 0, 0)
     0.5f, -0.5f,  0.5f,   0.0f, 0.0f,   1.0f,  0.0f,  0.0f,
     0.5f, -0.5f, -0.5f,   1.0f, 0.0f,   1.0f,  0.0f,  0.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   1.0f,  0.0f,  0.0f,
     0.5f, -0.5f,  0.5f,   0.0f, 0.0f,   1.0f,  0.0f,  0.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   1.0f,  0.0f,  0.0f,
     0.5f,  0.5f,  0.5f,   0.0f, 1.0f,   1.0f,  0.0f,  0.0f,
    // асты (y = -0.5) → (0, -1, 0)
    -0.5f, -0.5f, -0.5f,   0.0f, 0.0f,   0.0f, -1.0f,  0.0f,
     0.5f, -0.5f, -0.5f,   1.0f, 0.0f,   0.0f, -1.0f,  0.0f,
     0.5f, -0.5f,  0.5f,   1.0f, 1.0f,   0.0f, -1.0f,  0.0f,
    -0.5f, -0.5f, -0.5f,   0.0f, 0.0f,   0.0f, -1.0f,  0.0f,
     0.5f, -0.5f,  0.5f,   1.0f, 1.0f,   0.0f, -1.0f,  0.0f,
    -0.5f, -0.5f,  0.5f,   0.0f, 1.0f,   0.0f, -1.0f,  0.0f,
    // үсті (y = +0.5) → (0, 1, 0)
    -0.5f,  0.5f,  0.5f,   0.0f, 0.0f,   0.0f,  1.0f,  0.0f,
     0.5f,  0.5f,  0.5f,   1.0f, 0.0f,   0.0f,  1.0f,  0.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   0.0f,  1.0f,  0.0f,
    -0.5f,  0.5f,  0.5f,   0.0f, 0.0f,   0.0f,  1.0f,  0.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 1.0f,   0.0f,  1.0f,  0.0f,
    -0.5f,  0.5f, -0.5f,   0.0f, 1.0f,   0.0f,  1.0f,  0.0f,
};

const float crosshair[] = {
    -0.03f,  0.0f,  0.0f,   1.0f, 1.0f, 1.0f,
     0.03f,  0.0f,  0.0f,   1.0f, 1.0f, 1.0f,
     0.0f,  -0.03f, 0.0f,   1.0f, 1.0f, 1.0f,
     0.0f,   0.03f, 0.0f,   1.0f, 1.0f, 1.0f,
};

// --- Сахна ---
// 4-тапсырма: z = 0-ден z = −40-қа дейін 9 куб (қадамы 5). Біріншісі (0, 0, 0) —
// жарық көзі осының айналасында жүреді.
const int   ROW_COUNT = 9;
const float ROW_STEP  = 5.0f;

// Қосымша екі куб — жарық орбитасынан тыс, жанында
const glm::vec3 SIDE_CUBES[] = {
    glm::vec3(-3.2f, -0.3f, -2.0f),
    glm::vec3( 3.4f,  0.2f, -3.0f),
};

// Еден — жалпақ созылған куб (үсті y = −1.0). 1-тапсырмада жанама қарауға ыңғайлы.
const glm::vec3 FLOOR_POS  (0.0f, -1.05f, -18.0f);
const glm::vec3 FLOOR_SIZE (14.0f, 0.1f, 52.0f);
const glm::vec2 FLOOR_UV   (7.0f, 26.0f);           // әр тақтай 2 × 2

glm::mat4 rowCubeModel(int i) {
    glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -ROW_STEP * i));
    float a = glm::radians(25.0f) + (st.rotate ? angle * (0.4f + 0.1f * i) : 0.0f);
    return glm::rotate(m, a, glm::vec3(0.0f, 1.0f, 0.0f));
}

// =====================================================================
//  --screenshots: README-дегі скриншоттар
//  parts > 1 болса, бірнеше кадр бір кең суретке қатар жиналады
// =====================================================================
struct ShotStep {
    const char* file;
    int         part, parts;
    glm::vec3   camPos;
    glm::vec3   target;
    glm::vec3   light;
    float       time;                  // Қ2 түсі үшін
    void      (*setup)(State&);
};

const glm::vec3 V_MAIN (2.4f, 2.2f, 3.2f);           // негізгі кубқа жақын
const glm::vec3 T_MAIN (0.0f, -0.1f, 0.0f);
const glm::vec3 L_MAIN (-1.0f, 1.3f, -1.2f);         // куб артында: үстіңгі жақта дақ
const glm::vec3 V_FLOOR(0.0f, -0.6f, 5.0f);           // 1-тапсырма: еденге жақын, жанама
const glm::vec3 T_FLOOR(0.0f, -1.0f, -1.0f);
const glm::vec3 L_FLOOR(1.8f, -0.4f, -0.5f); 
const glm::vec3 V_ROW  (2.0f, 3.0f, 4.5f);            // 4-тапсырма: тізбек бойымен
const glm::vec3 T_ROW  (0.0f, -0.8f, -14.0f);
const glm::vec3 L_ROW  (0.4f, 0.9f, -2.5f);          // алғашқы екі кубтың арасында

const ShotStep SHOTS[] = {
    {"01-basic.png",            0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State&) {}},
    {"02-phong.png",            0,1, V_FLOOR, T_FLOOR, L_FLOOR, 0, [](State& s) { s.blinn = false; s.shininess = 8; s.specMode = 1; }},
    {"03-blinn.png",            0,1, V_FLOOR, T_FLOOR, L_FLOOR, 0, [](State& s) { s.shininess = 8; s.specMode = 1; }},
    {"04-shin-2.png",           0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.shininess = 2; }},
    {"05-shin-32.png",          0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.shininess = 32; }},
    {"06-shin-256.png",         0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.shininess = 256; }},
    {"07-light-moving.png",     0,3, V_MAIN,  T_MAIN,  movingLightPos(1.2f), 0, [](State&) {}},
    {"07-light-moving.png",     1,3, V_MAIN,  T_MAIN,  movingLightPos(3.0f), 0, [](State&) {}},
    {"07-light-moving.png",     2,3, V_MAIN,  T_MAIN,  movingLightPos(5.5f), 0, [](State&) {}},
    {"08-att-7.png",            0,1, V_ROW,   T_ROW,   L_ROW,   0, [](State& s) { s.att = 1; }},
    {"08b-att-20.png",          0,1, V_ROW,   T_ROW,   L_ROW,   0, [](State& s) { s.att = 2; }},
    {"09-att-100.png",          0,1, V_ROW,   T_ROW,   L_ROW,   0, [](State& s) { s.att = 3; }},
    {"10-no-specmap.png",       0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.specMode = 1; }},
    {"11-inverted-specmap.png", 0,1, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.specMode = 2; }},
    {"12-materials.png",        0,3, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.material = 1; s.shininess = 4; }},
    {"12-materials.png",        1,3, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.material = 2; s.shininess = 32; }},
    {"12-materials.png",        2,3, V_MAIN,  T_MAIN,  L_MAIN,  0, [](State& s) { s.material = 3; s.shininess = 128; }},
    {"13-color-light.png",      0,1, V_MAIN,  T_MAIN,  L_MAIN,  4.0f, [](State& s) { s.colorLight = true; }},
    {"14-two-lights.png",       0,1, glm::vec3(0.0f, 2.2f, 4.6f), T_MAIN, glm::vec3(1.5f, 0.8f, 1.3f), 0,
                                                                     [](State& s) { s.twoLights = true; }},
    {"15-spotlight.png",        0,1, glm::vec3(-1.2f, 1.4f, 4.0f), glm::vec3(0.5f, -1.0f, 0.3f), L_MAIN, 0,
                                                                     [](State& s) { s.spotlight = true; s.att = 3; }},
};
const int SHOT_COUNT = sizeof(SHOTS) / sizeof(SHOTS[0]);

// =====================================================================
//  14-апта: жарық құрылымын беру. Атаулар нүктемен: "light.ambient" т.с.с.
// =====================================================================
void setLight(GLuint shader, const std::string& name, const glm::vec3& pos,
              const glm::vec3& color, const Attenuation& a) {
    auto loc = [&](const char* field) {
        return glGetUniformLocation(shader, (name + "." + field).c_str());
    };
    glUniform3fv(loc("position"), 1, glm::value_ptr(pos));
    glUniform3fv(loc("ambient"),  1, glm::value_ptr(0.2f * color));
    glUniform3fv(loc("diffuse"),  1, glm::value_ptr(0.8f * color));
    glUniform3fv(loc("specular"), 1, glm::value_ptr(1.0f * color));
    glUniform1f (loc("Kc"), a.Kc);
    glUniform1f (loc("Kl"), a.Kl);
    glUniform1f (loc("Kq"), a.Kq);
}

// =====================================================================
//  MAIN
// =====================================================================
int main(int argc, char** argv) {
    bool screenshotMode = (argc > 1 && std::strcmp(argv[1], "--screenshots") == 0);

    if (!glfwInit()) {
        std::cerr << "GLFW іске қосылмады\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_DEPTH_BITS, 24);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(gWidth, gHeight,
                                          "Компьютерлік графика — 14-апта",
                                          nullptr, nullptr);
    if (!window) {
        std::cerr << "Терезе жасалмады. Видеокарта OpenGL 3.3-ті қолдамауы мүмкін.\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSwapInterval(1);

    if (gladLoadGL(glfwGetProcAddress) == 0) {
        std::cerr << "GLAD жүктелмеді\n";
        glfwTerminate();
        return -1;
    }

    applyMouseMode(window);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    if (glfwRawMouseMotionSupported())
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);

    glfwGetFramebufferSize(window, &gWidth, &gHeight);
    glViewport(0, 0, gWidth, gHeight);
    resetCamera();

    std::cout << "OpenGL: " << glGetString(GL_VERSION) << "\n";
    std::cout << "B — Фонг/Блинн, [ ] — shininess, G — жарықты тоқтату,\n"
                 "0 1 2 3 — әлсіреу, 4 5 6 — жылтырлық картасы,\n"
                 "F1 F2 F3 F4 — материал, 7 — түрлі-түсті, 8 — екі көз, 9 — прожектор,\n"
                 "H — шам, T — айналу, P — күй, R — бастапқы күй, M — тінтуір, F12 — скриншот\n";
    if (dragMode)
        std::cout << "WSL: сүйреу режимі — камераны бұру үшін ЛКМ басып тұрып тартыңыз (M — ауыстыру)\n";

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    GLuint shader      = createShaderProgram(vertexSrc, fragmentSrc);
    GLuint lampShader  = createShaderProgram(lampVertexSrc, lampFragmentSrc);
    GLuint colorShader = createShaderProgram(colorVertexSrc, colorFragmentSrc);

    // --- 13-аптадағы VAO: поз + UV + нормаль, stride 8. 14-аптада жаңа атрибут жоқ ---
    GLuint cubeVao, cubeVbo;
    glGenVertexArrays(1, &cubeVao);
    glGenBuffers(1, &cubeVbo);
    glBindVertexArray(cubeVao);
    glBindBuffer(GL_ARRAY_BUFFER, cubeVbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(cubeVertices), cubeVertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(float),
                          (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 8 * sizeof(float),
                          (void*)(5 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glBindVertexArray(0);

    GLuint crossVao, crossVbo;
    glGenVertexArrays(1, &crossVao);
    glGenBuffers(1, &crossVbo);
    glBindVertexArray(crossVao);
    glBindBuffer(GL_ARRAY_BUFFER, crossVbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(crosshair), crosshair, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    // --- 4-қадам: екі текстура, екі бірлік ---
    unsigned int diffuseTex  = loadTexture((std::string(ASSET_DIR) + "/container.png").c_str());
    unsigned int specularTex = loadTexture((std::string(ASSET_DIR) + "/container_specular.png").c_str());

    glUseProgram(shader);
    glUniform1i(glGetUniformLocation(shader, "diffuseMap"),  0);
    glUniform1i(glGetUniformLocation(shader, "specularMap"), 1);
    // Прожектор конусы (Қ4) — бұрыштың КОСИНУСЫ
    glUniform1f(glGetUniformLocation(shader, "cutOff"),      cos(glm::radians(12.5f)));
    glUniform1f(glGetUniformLocation(shader, "outerCutOff"), cos(glm::radians(17.5f)));

    GLint uModel   = glGetUniformLocation(shader, "model");
    GLint uNormal  = glGetUniformLocation(shader, "normalMatrix");
    GLint uUvScale = glGetUniformLocation(shader, "uvScale");

    double lastFrame  = glfwGetTime();
    double lastTitle  = 0.0;
    int    frame      = 0;
    int    shotIndex  = 0;
    int    shotLoaded = -1;
    float  colorTime  = 0.0f;
    std::vector<std::vector<unsigned char>> panels;   // скриншот бөліктері

    while (!glfwWindowShouldClose(window)) {
        double currentFrame = glfwGetTime();
        float  dt = (float)(currentFrame - lastFrame);
        lastFrame = currentFrame;

        // ------------------------- ЖАҢАРТУ ---------------------------
        if (screenshotMode) {
            const ShotStep& s = SHOTS[shotIndex];
            if (shotLoaded != shotIndex) {
                st = State();
                st.moving = false;
                s.setup(st);
                shotLoaded = shotIndex;
            }
            angle     = 0.0f;
            lightPos  = s.light;
            colorTime = s.time;
            fov       = 45.0f;
            aimCamera(s.camPos, s.target);
        } else {
            processInput(window, dt);
            if (st.rotate) angle += dt;
            colorTime = (float)currentFrame;
            // 3-тапсырма: жарық көзі сахна бойынша жүреді
            if (st.moving) {
                lightTime += dt;
                lightPos = movingLightPos(lightTime);
            }
        }

        // Жарықтың түсі: ақ; Қ2 — уақыт бойынша; Қ3 — қызыл мен көк
        glm::vec3 lightColor  = st.colorLight ? rainbowColor(colorTime)
                              : st.twoLights  ? RED : WHITE;
        glm::vec3 lightColor2 = BLUE;
        glm::vec3 lightPos2   = secondLightPos(lightPos);

        glm::mat4 view = glm::lookAt(camPos, camPos + camFront, camUp);
        glm::mat4 projection = glm::perspective(glm::radians(fov),
            (float)gWidth / (float)gHeight, 0.1f, 100.0f);

        // 2-тапсырма: ағымдағы мән терезе тақырыбында
        if (!screenshotMode && currentFrame - lastTitle > 0.25) {
            lastTitle = currentFrame;
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "%s | shininess %.1f | %s | әлсіреу %s | %s%s%s%s",
                          st.blinn ? "Блинн-Фонг" : "Фонг", st.shininess,
                          MATERIALS[st.material].name, ATTENUATIONS[st.att].name,
                          SPEC_MODE_NAMES[st.specMode],
                          st.colorLight ? " | түрлі-түсті" : "",
                          st.twoLights  ? " | екі көз" : "",
                          st.spotlight  ? " | прожектор" : "");
            glfwSetWindowTitle(window, buf);
        }

        // --------------------------- СЫЗУ ----------------------------
        glClearColor(0.05f, 0.06f, 0.09f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(shader);
        glUniformMatrix4fv(glGetUniformLocation(shader, "projection"), 1, GL_FALSE,
                           glm::value_ptr(projection));
        glUniformMatrix4fv(glGetUniformLocation(shader, "view"), 1, GL_FALSE,
                           glm::value_ptr(view));

        // 1-қадам: viewPos — render циклінде (1-жиі кететін қате)
        glUniform3fv(glGetUniformLocation(shader, "viewPos"), 1, glm::value_ptr(camPos));

        // 2-қадам: материал (Қ1 — specular пен shininess пресеттен)
        float ms = MATERIALS[st.material].specular;
        glUniform3f(glGetUniformLocation(shader, "material.ambient"),  1.0f, 1.0f, 1.0f);
        glUniform3f(glGetUniformLocation(shader, "material.diffuse"),  1.0f, 1.0f, 1.0f);
        glUniform3f(glGetUniformLocation(shader, "material.specular"), ms, ms, ms);
        glUniform1f(glGetUniformLocation(shader, "material.shininess"), st.shininess);

        // 2-қадам + 5-қадам: жарық. Қ4-те жарық көзі — камерадағы фонарь
        const Attenuation& att = ATTENUATIONS[st.att];
        glm::vec3 mainLightPos = st.spotlight ? camPos : lightPos;
        setLight(shader, "light",  mainLightPos, lightColor,  att);
        setLight(shader, "light2", lightPos2,    lightColor2, att);
        glUniform1i (glGetUniformLocation(shader, "twoLights"), st.twoLights);
        glUniform1i (glGetUniformLocation(shader, "spotlight"), st.spotlight);
        glUniform3fv(glGetUniformLocation(shader, "spotDir"), 1, glm::value_ptr(camFront));

        glUniform1i(glGetUniformLocation(shader, "useBlinn"), st.blinn);
        glUniform1i(glGetUniformLocation(shader, "specMode"), st.specMode);

        // 4-қадам: екі текстура екі БӨЛЕК бірлікке (4-жиі кететін қате)
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, diffuseTex);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, specularTex);

        glBindVertexArray(cubeVao);

        auto drawCube = [&](const glm::mat4& model, const glm::vec2& uv) {
            glUniformMatrix4fv(uModel, 1, GL_FALSE, glm::value_ptr(model));
            glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(model)));
            glUniformMatrix3fv(uNormal, 1, GL_FALSE, glm::value_ptr(normalMatrix));
            glUniform2fv(uUvScale, 1, glm::value_ptr(uv));
            glDrawArrays(GL_TRIANGLES, 0, 36);
        };
        const glm::vec2 ONE(1.0f, 1.0f);

        for (int i = 0; i < ROW_COUNT; i++)
            drawCube(rowCubeModel(i), ONE);
        for (int i = 0; i < 2; i++) {
            glm::mat4 m = glm::translate(glm::mat4(1.0f), SIDE_CUBES[i]);
            m = glm::rotate(m, glm::radians(-30.0f + 50.0f * i) + (st.rotate ? angle : 0.0f),
                            glm::vec3(0.3f, 1.0f, 0.0f));
            drawCube(m, ONE);
        }
        glm::mat4 floorModel = glm::scale(glm::translate(glm::mat4(1.0f), FLOOR_POS), FLOOR_SIZE);
        drawCube(floorModel, FLOOR_UV);

        // --- 3-тапсырма: жарық көзі — кішкентай ақ куб, бөлек қарапайым шейдер ---
        if (st.showLamp && !st.spotlight) {
            glUseProgram(lampShader);
            glUniformMatrix4fv(glGetUniformLocation(lampShader, "projection"), 1, GL_FALSE,
                               glm::value_ptr(projection));
            glUniformMatrix4fv(glGetUniformLocation(lampShader, "view"), 1, GL_FALSE,
                               glm::value_ptr(view));
            auto drawLamp = [&](const glm::vec3& pos, const glm::vec3& color) {
                glm::mat4 lampModel = glm::translate(glm::mat4(1.0f), pos);
                lampModel = glm::scale(lampModel, glm::vec3(0.12f));
                glUniformMatrix4fv(glGetUniformLocation(lampShader, "model"), 1, GL_FALSE,
                                   glm::value_ptr(lampModel));
                glUniform3fv(glGetUniformLocation(lampShader, "lampColor"), 1,
                             glm::value_ptr(color));
                glDrawArrays(GL_TRIANGLES, 0, 36);
            };
            drawLamp(lightPos, lightColor);
            if (st.twoLights) drawLamp(lightPos2, lightColor2);
        }

        // Прицел
        if (!screenshotMode) {
            glUseProgram(colorShader);
            float aspect = (float)gWidth / (float)gHeight;
            glm::mat4 crossModel = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / aspect, 1.0f, 1.0f));
            glUniformMatrix4fv(glGetUniformLocation(colorShader, "model"), 1, GL_FALSE,
                               glm::value_ptr(crossModel));
            glDisable(GL_DEPTH_TEST);
            glBindVertexArray(crossVao);
            glDrawArrays(GL_LINES, 0, 4);
            glEnable(GL_DEPTH_TEST);
        }

        if (screenshotMode && ++frame % 10 == 0) {
            const ShotStep& s = SHOTS[shotIndex];
            panels.push_back(readFramebuffer());
            if (s.part == s.parts - 1) {
                // Бөліктерді солдан оңға қатар қою
                int W = gWidth * s.parts;
                std::vector<unsigned char> out((size_t)W * gHeight * 3);
                for (int y = 0; y < gHeight; y++)
                    for (int p = 0; p < s.parts; p++)
                        std::memcpy(&out[((size_t)y * W + (size_t)p * gWidth) * 3],
                                    &panels[p][(size_t)y * gWidth * 3], (size_t)gWidth * 3);
                writePng(std::string(SCREENSHOT_DIR) + "/" + s.file, W, gHeight, out);
                panels.clear();
            }
            if (++shotIndex == SHOT_COUNT) glfwSetWindowShouldClose(window, true);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &cubeVao);
    glDeleteVertexArrays(1, &crossVao);
    glDeleteBuffers(1, &cubeVbo);
    glDeleteBuffers(1, &crossVbo);
    glDeleteTextures(1, &diffuseTex);
    glDeleteTextures(1, &specularTex);
    glDeleteProgram(shader);
    glDeleteProgram(lampShader);
    glDeleteProgram(colorShader);

    glfwTerminate();
    return 0;
}
