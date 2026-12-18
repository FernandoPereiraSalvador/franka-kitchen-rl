<div align="center">

# 🤖 Franka Kitchen - Reinforcement Learning

### Continuous Control with TD3 & SAC

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0081A5?style=for-the-badge)
![MuJoCo](https://img.shields.io/badge/MuJoCo-252525?style=for-the-badge)
![YAML](https://img.shields.io/badge/YAML-CB171E?style=for-the-badge&logo=yaml&logoColor=white)

<br>

<img src="./franka_kitchen.gif" width="480" alt="Franka Kitchen">

<br>

<sub>Fuente: Gymnasium Robotics · Farama Foundation</sub>

<br><br>

**Universidad Miguel Hernández de Elche**  
Grado en Ciencia de Datos e Inteligencia Artificial  
Introducción a la Inteligencia Artificial · 2026/2027

</div>

---

## 📖 Descripción

Este proyecto estudia la aplicación del aprendizaje por refuerzo profundo a la manipulación robótica en entornos con espacios de acciones continuos.

Se han implementado y comparado los algoritmos TD3 y SAC utilizando el entorno `FrankaKitchen-v1` de Gymnasium Robotics y el simulador físico MuJoCo.

El objetivo es analizar la capacidad de aprendizaje, la estabilidad y la eficiencia de ambos algoritmos mediante diferentes tareas y semillas de entrenamiento.

## 🎯 Tareas

| Tarea | Identificador | Objetivo |
|:---|:---|:---|
| Microondas | `microwave` | Abrir la puerta del microondas. |
| Interruptor | `light switch` | Accionar el interruptor de la luz. |
| Armario | `slide cabinet` | Desplazar la puerta corredera del armario. |

El agente recibe una observación de 59 componentes y genera nueve acciones continuas, siete correspondientes a las articulaciones del brazo y dos a los dedos de la pinza.

## 🧠 Algoritmos

### TD3 — Twin Delayed Deep Deterministic Policy Gradient

Algoritmo basado en una arquitectura actor-crítico que utiliza dos redes críticas, actualizaciones retardadas del actor y suavizado de la política objetivo para reducir la sobreestimación de los valores de acción.

### SAC — Soft Actor-Critic

Algoritmo basado en una política estocástica que incorpora la entropía en su función objetivo para favorecer la exploración. Se ha implementado el ajuste automático del parámetro de temperatura.

### Random Agent — Baseline

Agente que selecciona acciones aleatorias dentro del espacio de acciones permitido y sirve como referencia para evaluar el rendimiento de los métodos implementados.

## 📊 Resultados

Porcentaje de éxito obtenido en las pruebas finales de los modelos seleccionados mediante validación.

| Tarea | Random | TD3 | SAC |
|:---|:---:|:---:|:---:|
| Interruptor | 0 % | 63,3 % | **100 %** |
| Armario | 0 % | 66,7 % | **100 %** |
| Microondas | 0 % | 33,3 % | **100 %** |

Los resultados se han obtenido utilizando tres semillas de entrenamiento por algoritmo y tarea, con un presupuesto común de 100 000 pasos y diez episodios de prueba por modelo.

SAC obtuvo un mayor porcentaje de éxito en las tres tareas, aunque necesitó un mayor tiempo de entrenamiento. TD3 presentó una mayor variabilidad entre las diferentes semillas.

En el microondas también existen diferencias en la configuración de la recompensa de aprendizaje y el factor de descuento de ambos métodos.

## ⚙️ Instalación

### Requisitos

- Python 3.13
- Git
- pip
- CUDA (opcional)

### 1. Clonar el repositorio

```bash
git clone https://github.com/FernandoPereiraSalvador/franka-kitchen-rl.git
cd franka-kitchen-rl
```

### 2. Crear el entorno virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar las dependencias

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### 4. Comprobar la instalación

```bash
python3 random_agent.py
```

Este comando permite comprobar el funcionamiento del entorno mediante un agente que realiza acciones aleatorias.

## 🚀 Entrenamiento

Los hiperparámetros de cada experimento se definen mediante archivos YAML.

### TD3

Desde la raíz del proyecto.

**Interruptor**

```bash
python3 train.py --config configs/td3_light.yaml --seed 43 --steps 100000
```

**Armario**

```bash
python3 train.py --config configs/td3_slide.yaml --seed 43 --steps 100000
```

**Microondas**

```bash
python3 train.py --config configs/td3.yaml --seed 42 --steps 100000
```

### SAC

Acceder al directorio correspondiente.

```bash
cd sac
```

**Interruptor**

```bash
PYTHONPATH="..:../td3" python3 train.py --config configs/sac_light.yaml --seed 43 --steps 100000
```

**Armario**

```bash
PYTHONPATH="..:../td3" python3 train.py --config configs/sac_slide.yaml --seed 43 --steps 100000
```

**Microondas**

```bash
PYTHONPATH="..:../td3" python3 train.py --config configs/sac.yaml --seed 43 --steps 100000
```

Para volver al directorio principal:

```bash
cd ..
```

### Configuración experimental

| Parámetro | Valor |
|:---|:---:|
| Pasos de entrenamiento | 100 000 |
| Pasos máximos por episodio | 300 |
| Semillas por algoritmo y tarea | 3 |
| Replay Buffer | 200 000 |
| Batch size | 256 |
| Dimensión de las capas ocultas | 256 |
| Frecuencia de evaluación | 10 000 pasos |
| Episodios de validación | 5 |
| Episodios de prueba | 10 |

### Semillas de entrenamiento

| Tarea | TD3 | SAC |
|:---|:---:|:---:|
| Interruptor | 43, 44, 45 | 43, 44, 45 |
| Armario | 43, 44, 45 | 43, 44, 45 |
| Microondas | 42, 43, 44 | 42, 43, 44 |

Para reproducir los experimentos se debe ejecutar cada configuración utilizando las semillas correspondientes mediante el argumento `--seed`.

## 🧪 Evaluación

Durante el entrenamiento se utiliza Reward Shaping para proporcionar información adicional sobre la distancia al objetivo y el progreso de cada tarea.

La evaluación se realiza utilizando la recompensa original del entorno y sin ruido de exploración.

- **Validación:** semillas del 10001 al 10005.
- **Test:** semillas del 20001 al 20010.
- **Recompensa original:** 1 al completar la tarea y 0 en caso contrario.
- **Selección del modelo:** éxito, retorno, progreso y distancia al objetivo.

### Visualización de las políticas

Sustituir `NOMBRE_ENTRENAMIENTO` por la carpeta correspondiente a la ejecución que se desea visualizar.

**TD3**

```bash
python3 ver_politica.py \
    --run results/light_switch/NOMBRE_ENTRENAMIENTO \
    --checkpoint actor_best.pt \
    --split test
```

**SAC**

```bash
cd sac

PYTHONPATH="..:../td3" python3 ver_politica.py \
    --algo sac \
    --run results/light_switch/NOMBRE_ENTRENAMIENTO \
    --checkpoint actor_best.pt \
    --split test
```

Añadiendo el argumento `--headless` se puede realizar la evaluación sin abrir la ventana del simulador.

### Barrido de hiperparámetros

Desde la raíz del proyecto se pueden ejecutar los experimentos de ajuste de hiperparámetros de TD3 para la tarea del interruptor.

```bash
python3 pruebas.py barrido
```

Se han estudiado los siguientes parámetros:

| Hiperparámetro | Valores evaluados |
|:---|:---|
| Factor de descuento (γ) | 0.95, 0.97, 0.98, 0.99, 0.995 |
| Ruido de exploración (σ) | 0.05, 0.075, 0.10, 0.15, 0.20 |

Para realizar la comparación entre semillas del interruptor:

```bash
python3 pruebas.py semillas
```

Para ejecutar ambos experimentos:

```bash
python3 pruebas.py todo
```

## 📈 Métricas y gráficas

Para analizar el rendimiento de los algoritmos se han utilizado las siguientes métricas:

- Retorno medio durante el entrenamiento.
- Retorno medio en validación y test.
- Desviación típica entre semillas.
- Porcentaje de éxito.
- Eficiencia de muestras.
- Tiempo de entrenamiento.
- Distancia mínima al objetivo.
- Progreso máximo de la tarea.

Los resultados se almacenan en formato CSV y JSON. Las gráficas interactivas se generan mediante Plotly y se exportan en formato HTML.

| Archivo | Contenido |
|:---|:---|
| `train.csv` | Resultados de los episodios de entrenamiento. |
| `evaluation.csv` | Resultados de validación. |
| `losses.csv` | Evolución de las funciones de pérdida. |
| `summary.json` | Resumen del entrenamiento. |
| `actor_best.pt` | Modelo seleccionado mediante validación. |
| `resumen.csv` | Comparación de las métricas entre métodos. |
| `test_por_semilla.csv` | Resultados individuales de cada semilla. |
| `curvas.html` | Curvas de entrenamiento y validación. |
| `barrido.html` | Comparación de hiperparámetros de TD3. |

## 💻 Hardware

Los experimentos se han realizado en un ordenador portátil Acer Nitro con aceleración mediante CUDA.

![NVIDIA](https://img.shields.io/badge/NVIDIA-RTX_4060-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Ubuntu](https://img.shields.io/badge/Ubuntu-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)

## 📚 Referencias

- [Gymnasium Robotics — Franka Kitchen](https://robotics.farama.org/envs/franka_kitchen/franka_kitchen/)
- [MuJoCo Physics Engine](https://mujoco.org/)
- [PyTorch Documentation](https://pytorch.org/)
- [Fujimoto et al. (2018). Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html)
- [Haarnoja et al. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://proceedings.mlr.press/v80/haarnoja18b.html)
- [Haarnoja et al. (2018). Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905)
- [Material de prácticas de Introducción a la Inteligencia Artificial — Arturo Gil](https://github.com/4rtur1t0/Intro2AI)

---

## 👨‍💻 Autor

<div align="center">

### Fernando Pereira Salvador

Grado en Ciencia de Datos e Inteligencia Artificial  
Universidad Miguel Hernández de Elche

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/FernandoPereiraSalvador)
[![Portfolio](https://img.shields.io/badge/Portfolio-0078D4?style=for-the-badge&logo=googlechrome&logoColor=white)](https://fernandopereirasalvador.com/)

</div>
