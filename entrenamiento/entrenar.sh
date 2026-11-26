#!/usr/bin/env bash
# QLoRA de Qwen2.5-1.5B-Instruct (4 bits) para las dos tareas del agente, con mlx-lm.
# Lee los datos de generar_datos.py y deja el adaptador fuera del repo.
#
#   bash entrenamiento/entrenar.sh            # usa entrenamiento/lora.yaml
#   ITERS=300 bash entrenamiento/entrenar.sh  # cambia las iteraciones
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-/opt/anaconda3/envs/tesia/bin/python}"
DIR_MODELOS="${MMC_DIR_MODELOS:-$HOME/Proyectos/tesia-modelos}"
NOMBRE="${NOMBRE:-mmc-qwen15-lora}"
SALIDA="$DIR_MODELOS/adaptadores/$NOMBRE"
mkdir -p "$SALIDA" "$DIR_MODELOS/logs"

EXTRA=()
if [[ -n "${ITERS:-}" ]]; then EXTRA+=(--iters "$ITERS"); fi

"$PY" -m mlx_lm lora \
  -c entrenamiento/lora.yaml \
  --data "$DIR_MODELOS/datos/mlx" \
  --adapter-path "$SALIDA" \
  "${EXTRA[@]}" 2>&1 | tee "$DIR_MODELOS/logs/$NOMBRE.log"
