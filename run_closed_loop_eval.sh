#!/bin/bash
# Closed-loop NAVSIM evaluation for Alpamayo 1.5
# Uses warmup_two_stage which has reactive synthetic scenes
#
# Stage 1: open-loop scoring on real recorded scenes
# Stage 2: closed-loop reactive - model's stage-1 trajectory is executed,
#          new synthetic scene rendered with reactive traffic agents,
#          model is asked again from the new state

set -e

source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate

export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
export HF_HOME=/scratch3/jainil.bavishi/hf_cache
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd $NAVSIM_DEVKIT_ROOT

CACHE=/fast_scratch/autodp/navsim_workspace/exp/metric_cache_warmup_v2

# ── Step 1: Generate metric cache for warmup_two_stage (one-time, ~30 min) ──
if [ ! -d "$CACHE" ] || [ -z "$(ls -A $CACHE 2>/dev/null)" ]; then
    echo "=== Generating metric cache for warmup_two_stage ==="
    python -u navsim/planning/script/run_metric_caching.py \
        train_test_split=warmup_two_stage \
        metric_cache_path=$CACHE \
        worker=sequential \
        synthetic_sensor_path=$OPENSCENE_DATA_ROOT/warmup_two_stage/sensor_blobs \
        synthetic_scenes_path=$OPENSCENE_DATA_ROOT/warmup_two_stage/synthetic_scene_pickles
fi

# ── Step 2: Run closed-loop PDM scoring ──
echo ""
echo "=== Running closed-loop evaluation ==="
python -u navsim/planning/script/run_pdm_score.py \
    agent=alpamayo_agent \
    train_test_split=warmup_two_stage \
    worker=sequential \
    experiment_name=alpamayo_1_5_closed_loop \
    metric_cache_path=$CACHE \
    synthetic_sensor_path=$OPENSCENE_DATA_ROOT/warmup_two_stage/sensor_blobs \
    synthetic_scenes_path=$OPENSCENE_DATA_ROOT/warmup_two_stage/synthetic_scene_pickles
