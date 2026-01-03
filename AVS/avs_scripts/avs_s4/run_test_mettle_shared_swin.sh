
TASK_TYPE='AVS'
LR=1e-4
BS=8
AUDIO_TOKEN_NUM=4
VIS_TOKEN_NUM=4
A_DISTILL_LAYER_NUM=1
V_DISTILL_LAYER_NUM=2
DECAY_EPOCH=5
DECAY=0.5
ALIGN_DIM=256
ADAPTER_DOWNSAMPLE=4
NUM_CONV_GROUP=2

NET_VERSION='visadapterv2_test'
PRETRAINED_MODEL_PATH="./train_logs/S4_swinL_20250130-115809/checkpoints/S4_swinL_best.pth"


VERSION="swinLarge${NET_VERSION}_bs${BS}_lr${LR}_avtoken${AUDIO_TOKEN_NUM}${VIS_TOKEN_NUM}_decay${DECAY_EPOCH}rate${DECAY}_test2"
LOG_DIR=./logs/${TASK_TYPE}_${VERSION}.log
echo saving log to ${LOG_DIR}

CUDA_VISIBLE_DEVICES=2 python3 -u test.py --early_stop=20 --visual_backbone=swin \
    --session_name=S4_swinL --mask_pooling_type=avg --max_epoches=35  \
    --lr=${LR} --decay_epoch=${DECAY_EPOCH} --decay=${DECAY} \
    --tpavi_va_flag=1 --tpavi_stages 0 1 2 3 \
    --train_batch_size=${BS} --test_batch_size=1 \
    --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
    --swin_aligned_av_embed_dim=${ALIGN_DIM} \
    --audio_length=1 \
    --is_before_layernorm=0 \
    --a_distill_layer_num=${A_DISTILL_LAYER_NUM} --v_distill_layer_num=${V_DISTILL_LAYER_NUM} \
    --weight=${PRETRAINED_MODEL_PATH} \
    --Adapter_downsample=${ADAPTER_DOWNSAMPLE} --num_conv_group=${NUM_CONV_GROUP} \
    # --save_pred_mask \
    # > ${LOG_DIR} 2>&1
