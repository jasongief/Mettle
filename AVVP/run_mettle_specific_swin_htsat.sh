TASK_TYPE='AVVP'
SEED=1
LR=3e-4 
BS=16
AUDIO_TOKEN_NUM=1
VIS_TOKEN_NUM=1
ALIGN_DIM=256
A_DISTILL_LAYER_NUM=1
V_DISTILL_LAYER_NUM=1
LOSS_WEI_V=1

MMPYR_LEVELS=1
MMPYR_HID_DIM=256 
MMPYR_FFN_DIM=1024
MMPYR_HEAD=8

START_TUNE_LAYER=0 

STEPSIZE=5
GAMMA=0.5

NET_VERSION='swinL_htsat'
NET_TYPE='swin'
VERSION="${NET_VERSION}_mmpyrlvls${MMPYR_LEVELS}hid${MMPYR_HID_DIM}ffn${MMPYR_FFN_DIM}_lossvwei${LOSS_WEI_V}_bs${BS}_lr${LR}_step${STEPSIZE}gamma${GAMMA}_avtoken${AUDIO_TOKEN_NUM}${VIS_TOKEN_NUM}_avditillayers${A_DISTILL_LAYER_NUM}${V_DISTILL_LAYER_NUM}_distilldim${ALIGN_DIM}"
LOG_DIR=./train_logs/${TASK_TYPE}_${VERSION}.log
echo saving log to ${LOG_DIR}

#! for swin-large
CUDA_VISIBLE_DEVICES=0 python3 -u main_mettle_specific_swin_htsat.py \
	--batch_size=${BS} --lr=${LR} --epochs=30 \
	--mode=train \
	--seed=${SEED} \
	--vis_encoder_type=${NET_TYPE} --checkpoint=${VERSION} --start_tune_layers=${START_TUNE_LAYER} \
	--side_attn_head_num=8 --psp_thr_val=0.095 \
	--swin_aligned_av_embed_dim=${ALIGN_DIM} \
    --version_show=${VERSION} \
    --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
	--a_distill_layer_num=${A_DISTILL_LAYER_NUM} --v_distill_layer_num=${V_DISTILL_LAYER_NUM} \
	--loss_wei_v=${LOSS_WEI_V} \
    --stepsize=${STEPSIZE} --gamma=${GAMMA} \
	--levels=${MMPYR_LEVELS} --hid_dim=${MMPYR_HID_DIM} --ffn_dim=${MMPYR_FFN_DIM}  --mmp_head=${MMPYR_HEAD} \
	&> ${LOG_DIR}