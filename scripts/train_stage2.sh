#!/usr/bin/env bash
# NSARM Training - Stage 2: Full model fine-tuning
# End-to-end AR fine-tuning of the model on the Real-ISR task, starting from the
# Stage 1 checkpoint. The transformation network trained in Stage 1 is kept fixed
# (`finetune_type=Joint` opens every parameter except `map_transformer`).

set -x

# ============= Distributed Training Setup =============
SINGLE=1  # 1 = single node; comment out for multi-node
nproc_per_node=8

if [ ! -z "$SINGLE" ] && [ "$SINGLE" != "0" ]; then
  echo "[single node] SINGLE=$SINGLE"
  nnodes=1
  node_rank=0
  master_addr=127.0.0.1
  master_port=12345
else
  MASTER_NODE_ID=0
  master_addr=${MASTER_ADDR}
  master_port=${MASTER_PORT}
  nnodes=${WORLD_SIZE}
  node_rank=${RANK}
fi

# ============= Environment =============
export OMP_NUM_THREADS=8
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eth0
export COMPILE_GAN=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ============= Paths (MODIFY THESE) =============
BED=checkpoints
LOCAL_OUT=local_output
mkdir -p $BED
mkdir -p $LOCAL_OUT

wandb offline
exp_name=NSARM_stage2_full_finetune
bed_path=checkpoints/${exp_name}/
data_path='your/training/data/splits'          # folder containing 1.000_<count>.jsonl; same data used for all training stages
video_data_path=''
local_out_path=$LOCAL_OUT/${exp_name}

T5=path/to/T5
VAE=path/to/infinity_vae_d56_f8_14_patchify.pth
RESUME=checkpoints/NSARM_stage1_transform/slim-ckpt-last.pth  # Stage 1 output

torchrun \
--nproc_per_node=${nproc_per_node} \
--nnodes=${nnodes} \
--master_addr=${master_addr} \
--master_port=${master_port} \
--node_rank=${node_rank} \
train.py \
--ep=10 \
--tblr=4e-5 \
--lbs=2 \
--cum=4 \
--log_freq=10 \
--t5_path=${T5} \
--vae_type 14 \
--vae_ckpt=${VAE} \
--rush_resume=${RESUME} \
--save_model_iters_freq 1000 \
--opt=adamw \
--sche=lin0 \
--fp16=2 \
--ada=0.9_0.97 \
--tini=-1 \
--tclip=5 \
--flash=0 \
--alng=5e-06 \
--saln=1 \
--cos=1 \
--enable_checkpointing=full-block \
--local_out_path ${local_out_path} \
--task_type='t2i' \
--bed=${bed_path} \
--data_path=${data_path} \
--video_data_path=${video_data_path} \
--exp_name=${exp_name} \
--pn 1M \
--model=8bc8 \
--workers=2 \
--short_cap_prob 0.5 \
--online_t5=1 \
--use_streaming_dataset 1 \
--iterable_data_buffersize 300 \
--Ct5=2048 \
--wp 0.00000001 \
--wpe=1 \
--dynamic_resolution_across_gpus 1 \
--enable_dynamic_length_prompt 1 \
--reweight_loss_by_scale 0 \
--add_lvl_embeding_only_first_block 1 \
--rope2d_each_sa_layer 1 \
--rope2d_normalized_by_hw 2 \
--use_fsdp_model_ema 0 \
--always_training_scales 100 \
--use_bit_label 1 \
--zero=3 \
--checkpoint_type='torch' \
--prefetch_factor=2 \
--noise_apply_requant 0 \
--noise_apply_strength 0 \
--noise_apply_layers 0 \
--use_flex_attn=True \
--pad=128 \
--apply_spatial_patchify 1 \
--finetune_type 'Joint' \
--finetune_type_on '' \
--data_deg 'realesrgan' \
--which_cond 'LQ' \
--adjust_type ''
