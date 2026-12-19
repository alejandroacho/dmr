# Node 2 — worker del cluster (192.168.200.13)

Inventario de qué hay realmente en el nodo worker, de dónde sale cada cosa y qué
no está versionado. Sirve para reconstruirlo desde cero y para saber, sin entrar
por SSH, qué debería estar ahí.

**Verificado el 2026-09-10** contra la máquina (`gx10-45d8`). Los checksums de
los 22 ficheros desplegados coincidían byte a byte con este repo.

El montaje general de los dos nodos está en [README.md](README.md) → *Cluster
Setup*, que se ejecuta entero **desde Node 1**. Este documento cubre solo el
extremo del worker.

---

## 1. Qué corre hoy

| Elemento | Valor |
|---|---|
| Hostname | `gx10-45d8` |
| IP del cluster | `192.168.200.13/24` en `enp1s0f1np1` (MTU 1500) |
| Contenedor | `vllm_node`, imagen `vllm-node-b12x:latest` (`bbd336999292`) |
| PID 1 del contenedor | `sleep infinity` — el Gateway gestiona el *proceso*, nunca el contenedor |
| Política de reinicio | `restart=no` — **no vuelve solo tras un reboot** (ver §5) |
| Pesos montados | `~/hf-cache` → `/root/.cache/huggingface` |
| Unidades systemd activas | `node-forensics`, `thermal-guard` |

El Gateway alcanza este nodo por SSH y ejecuta `docker exec vllm_node …` para
levantar el rank headless — ver `_run_on_worker()` en
[gateway/orchestrator.py](gateway/orchestrator.py). El worker **no sirve la API**.

### Modelos que dependen de este nodo

| Modelo | Modo | Pesos en Node 2 |
|---|---|---|
| `deepseek-v4.1-flash` | `engine=tensorfold`: contenedor propio `dsv41-1214-exl3-tf` (rank 1), lo crea y lo borra `start.sh`/`stop.sh` desde Node 1 | ✅ checkpoint 1214 DERISKED completo (198 GiB) en `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`, copiado por `prepare.sh` desde Node 1, y tablas de Engram del rank 1 (~94 GiB) en `~/.cache/dsv41-tensorfold/engram-1589ebaa-r1/`. Ya no usa NFS |
| `qwen4-35b` | `engine=tensorfold`, **réplica propia**: contenedor `qwen4-cf-spark2`, lo crea y lo borra `start.sh`/`stop.sh` de `~/Qwen4-35B-FP8-DGX-Spark` **en este nodo**, lanzados por el Gateway por SSH. Sirve la API en `:8890` (la otra réplica corre en Node 1) | ✅ `~/hf-cache/hub/models--Blackfrost-AI--Cyber-Frost-35B-FP8` (~58 GiB), `models--Blackfrost-AI--Cyber-Frost-35B-DFlash2` y el `tokenizer-compat/` de `models--Qwen--Qwen4-35B-A3B-FP8` |
| `qwen3.8-flash-next` | `cluster_nodes=2`, rank headless aquí | ✅ `~/hf-cache/hub/models--local-inference-lab--Qwen3.8-Flash-Next-NVFP4` (revisión `7c4f1bc`, ~99 GiB) |
| `qwen3.5-122b` | `requires_ray_cluster=True`, Ray sobre los dos contenedores | ❌ no descargados **en ningún nodo** |
| `glm-5.3-flash` | `engine=tensorfold`: contenedor propio `glm53-flash-tf` (rank 1), lo crea y lo borra `start.sh`/`stop.sh` desde Node 1 | ✅ `~/hf-cache/hub/models--Mia-AiLab--GLM-5.3-Flash-EXL3-4bpw-TensorFold` (~176 GB) + `models--incoai--GLM-5.3-Flash-DFlash2`, copiados por `prepare.sh` |

DeepSeek-V4-Flash-0731 (vLLM) se retiró el 2026-11-18: sus pesos se borraron de los dos nodos para hacer sitio a DeepSeek-V4.1.

GLM-5.3-Flash no usa `vllm_node`: su rank 1 corre en su propio contenedor
(imagen `tensorfold-glm53:v0.6.0`, ~25 GB). La receta manda por SSH comandos con
sintaxis de bash, así que **el shell de login de `alejandroacho` en este nodo
tiene que ser bash** (`sudo chsh -s /bin/bash alejandroacho`); con `/bin/sh`
(dash) `prepare.sh` y `start.sh` fallan en el preflight.

---

## 2. Código que debe estar, y su fuente en git

Todo lo de abajo es copia literal de este repo. No hay nada escrito a mano en
el worker: si un checksum no coincide, alguien editó en caliente.

| Ruta en Node 2 | Fuente en el repo | Cómo llega |
|---|---|---|
| `~/Server/ops/` (12 ficheros) | [ops/](ops/) | `git clone` o copia del directorio |
| `/etc/systemd/system/node-forensics.service` | [ops/node-forensics.service](ops/node-forensics.service) | `sudo bash ops/install.sh` |
| `/etc/systemd/system/thermal-guard.service` | [ops/thermal-guard.service](ops/thermal-guard.service) | `sudo bash ops/install.sh` |
| `/etc/systemd/system/gpu-clock-cap.service` | [ops/gpu-clock-cap.service](ops/gpu-clock-cap.service) | `install.sh` (queda *disabled*, es excluyente con thermal-guard) |
| `/etc/systemd/system/idle-experiment.service` | [ops/idle-experiment.service](ops/idle-experiment.service) | `install.sh` |

`ops/install.sh` es idempotente y **sirve para los dos nodos sin editar nada**:
detecta el rol por la IP de `enp1s0f1np1` (.12 → head, .13 → worker) y escribe
el peer en un drop-in generado, `node-forensics.service.d/10-peer.conf`, que por
diseño **no** está en git. En Node 2 contiene `FORENSICS_PEER=192.168.200.12`.

Los CSV de `~/Server/ops/logs/` son datos, no código, y `ops/.gitignore` ya los
excluye. Correcto: son ~8 ficheros diarios de muestreo.

### Ficheros legacy que siguen en el worker

`~/reset_ray_node.sh`, `~/run_cluster.sh`, `~/check_ray_cluster_status.sh`,
`~/ray-node-worker.service` y `~/README_worker_node.md` son del montaje Ray
anterior. Coinciden con [ray-cluster/](ray-cluster/), pero ya no sirven a nada
—ver §5. Ocupan unos pocos KB.

---

## 3. Qué NO está en git (y no puede estarlo)

Esto es lo que se pierde si se reinstala el nodo. **No hay copia.**

| Qué | Dónde vive | Nota |
|---|---|---|
| `/etc/netplan/40-cx7.yaml` | solo en Node 2 | Asigna `192.168.200.13/24` a `enp1s0f1np1`. Sin esto no hay cluster |
| `~/.ssh/authorized_keys` | solo en Node 2 | 3 claves: `shared-cluster-key`, `blackwell-gateway->spark-worker`, `alejandroacho@Mac.lan`. La segunda es la que usa el Gateway (paso 6 del README); sin ella fallan los swaps a cualquier modelo de dos nodos |
| Imagen `vllm-node-b12x:latest` | Docker local | Se regenera con `./build-and-copy.sh --exp-b12x -c` desde Node 1 |
| Pesos de Qwen3.8 en `~/hf-cache` (~99 GiB) | disco local | Se recopian con `HF_HOME=~/hf-cache ./hf-download.sh local-inference-lab/Qwen3.8-Flash-Next-NVFP4 -c` |
| Pesos e imagen de GLM-5.3-Flash (~200 GB) | disco local | Se recopian desde Node 1 con `cd ~/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold && ./scripts/prepare.sh` |
| Pesos e imagen de DeepSeek-V4.1-1214 (~320 GB) | `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`, `~/.cache/dsv41-tensorfold/`, imagen `tensorfold-dsv41:dsv41-mul1-tp2-b8fada8cbca9` | Se rehacen desde Node 1 con `cd ~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks && DERISKED=1 ./scripts/prepare.sh`, que vuelve a descargar ~189 GiB de Engram (sus shards de origen se borraron tras empaquetarlos). La imagen se construye en Node 1 y se copia aquí |
| Receta, imagen y pesos de Qwen4-35B Cyber-Frost (~70 GB) | `~/Qwen4-35B-FP8-DGX-Spark` (con su `.env`: `CONTAINER_NAME=qwen4-cf-spark2`), imagen `tensorfold:source`, `~/hf-cache` | La receta y los pesos se copian de Node 1 por el enlace CX7 (`rsync`); la imagen se construye aquí con `./scripts/rebuild.sh` |
| Shell de login bash | `/etc/passwd` | `sudo chsh -s /bin/bash alejandroacho`; sin esto GLM no arranca |
| Drop-in `10-peer.conf` | generado | Lo rehace `ops/install.sh` |

Las claves y el netplan son los dos únicos elementos que exigen intervención
manual en una reinstalación. El resto se reconstruye desde Node 1.

---

## 4. Reconstruir el nodo desde cero

```bash
# En Node 2, una sola vez:
#  1. netplan: 192.168.200.13/24 en enp1s0f1np1
#  2. Docker + NVIDIA Container Toolkit
#  3. autorizar la clave del Gateway (desde Node 1):
#       ssh-copy-id -f -i ~/.ssh/id_spark_gateway.pub 192.168.200.13

# Vigilancia térmica y forense (en Node 2):
git clone <repo> ~/Server && sudo bash ~/Server/ops/install.sh

# Todo lo demás, desde Node 1:
cd ~/spark-vllm-docker
./build-and-copy.sh --exp-b12x -c                                    # imagen
HF_HOME=~/hf-cache ./hf-download.sh local-inference-lab/Qwen3.8-Flash-Next-NVFP4 -c
HF_HOME=~/hf-cache ./launch-cluster.sh -t vllm-node-b12x -d start  # contenedores vacíos
(cd ~/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold && ./scripts/prepare.sh)
(cd ~/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks && DERISKED=1 ./scripts/prepare.sh)
# Qwen4: la receta (sin su .env) y los pesos, por el enlace CX7; la imagen se construye en el worker
rsync -a --exclude .env ~/Qwen4-35B-FP8-DGX-Spark/ 192.168.200.13:Qwen4-35B-FP8-DGX-Spark/
rsync -a ~/hf-cache/hub/models--Blackfrost-AI--Cyber-Frost-35B-{FP8,DFlash2} ~/hf-cache/hub/models--Qwen--Qwen4-35B-A3B-FP8 192.168.200.13:hf-cache/hub/
ssh 192.168.200.13 'cd ~/Qwen4-35B-FP8-DGX-Spark && ./scripts/rebuild.sh'   # y su .env, ver la tabla de arriba
```

---

## 5. Deuda conocida en este nodo

- **`ray-node-worker.service` está `enabled` y hay que desactivarlo.** Se ejecuta
  en cada arranque, no encuentra `blackwell-vllm:latest` y falla — pero
  `run_cluster.sh` no comprueba el código de salida de `docker run`, así que
  systemd lo registra como `status=0/SUCCESS` y, con `RemainAfterExit=yes`, lo
  muestra como *active*. Hoy es inofensivo solo porque falta la imagen: si
  alguien la recupera, arrancaría un `ray-node-worker` con `--gpus all`
  compitiendo por la memoria unificada con `vllm_node`.
  ```bash
  sudo systemctl disable --now ray-node-worker
  ```

- **`~/.cache/huggingface` ocupa 157 GB huérfanos.** Es la caché de la era Ray:
  no está montada en `vllm_node`, ninguno de sus modelos
  (`Qwen3-Coder-Next-FP8` 75 G, `gemma-4-31B-it` 59 G, `Qwen3.6-35B-A3B-FP8`,
  y `Qwen3-4B` **duplicado** como `Qwen3-4b`, 7,5 G cada uno) es un modelo de
  cluster, y está sin tocar desde abril/mayo. En Node 1 esa limpieza ya se hizo
  —allí pesa 149 MB—; Node 2 se quedó atrás. Es `root:root`, requiere `sudo`.

- **Imagen dangling de 26,7 GB.** `docker image prune`. Los tags
  `eugr/spark-vllm-b12x` y `vllm-node-b12x` comparten ID: borrar uno no libera nada.

- **No hay keep-alive del contenedor en este nodo, y es correcto.** `vllm_node`
  corre con `restart=no` en ambos lados y el head es quien lo recrea, vía
  `vllm-cluster.timer` en Node 1 (verificado activo el 2026-09-10). Node 2 no
  debe tener unidades `vllm-cluster.*`, y no las tiene.

- **MTU 1500 en el enlace de 200 GbE.** Para NCCL suele configurarse a 9000. Sin
  medir el impacto aquí.

---

## 6. Verificación rápida

Desde Node 1:

```bash
# ¿Contenedor arriba en los dos lados?
docker ps --filter name=vllm_node
ssh 192.168.200.13 'docker ps --filter name=vllm_node'

# ¿El Gateway alcanza el worker con SU clave, no con la tuya?
docker exec blackwell-gateway ssh -i /ssh/id_spark -o BatchMode=yes \
  alejandroacho@192.168.200.13 hostname

# ¿Lo desplegado sigue coincidiendo con el repo?
ssh 192.168.200.13 'cd ~/Server/ops && md5sum *.py *.sh *.service' | sort
(cd ~/Server/ops && md5sum *.py *.sh *.service | sort)

# Log del rank 1 (modelos de vllm_node; los de TensorFold guardan el suyo en su launcher_log_dir)
ssh 192.168.200.13 'docker exec vllm_node tail -f /tmp/vllm_qwen3.8-flash-next_r1.log'
```
