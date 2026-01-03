
TASK_TYPE='AVSMS3'
LR=1e-4
BS=4
AUDIO_TOKEN_NUM=1
VIS_TOKEN_NUM=1
DECAY_EPOCH=65
DECAY=1
ALIGN_DIM=512
A_DISTILL_LAYER_NUM=1
V_DISTILL_LAYER_NUM=1
NET_VERSION='swinL'
# NET_VERSION='swinL_htsat'
ADAPTER_DOWNSAMPLE=4
NUM_CONV_GROUP=2
VERSION="swinL${NET_VERSION}_bs${BS}_lr${LR}_avtoken${AUDIO_TOKEN_NUM}${VIS_TOKEN_NUM}_avditillayers${A_DISTILL_LAYER_NUM}${V_DISTILL_LAYER_NUM}_decay${DECAY_EPOCH}rate${DECAY}_distilldim${ALIGN_DIM}_test"
LOG_DIR=./test_logs/${TASK_TYPE}_${VERSION}.log
echo saving log to ${LOG_DIR}


PRETRAINED_WEIGHTS="/home/jinxing.zhou/AVS/avs_scripts/avs_ms3/train_logs/MS3_swinL_20250203-175249/checkpoints/MS3_swinL_best.pth"


CUDA_VISIBLE_DEVICES=3 python3 -u test_htast.py --early_stop=20 --visual_backbone=swin \
    --session_name=MS3_swinL --mask_pooling_type=avg --max_epoches=60  \
    --lr=${LR} --decay_epoch=${DECAY_EPOCH} --decay=${DECAY} \
    --tpavi_va_flag=1 --tpavi_stages 0 1 2 3 \
    --train_batch_size=${BS} --val_batch_size=1 \
    --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
    --swin_aligned_av_embed_dim=${ALIGN_DIM} \
    --a_distill_layer_num=${A_DISTILL_LAYER_NUM} --v_distill_layer_num=${V_DISTILL_LAYER_NUM} \
    --version_show=${VERSION} \
    --is_before_layernorm=1 --is_multimodal=1 --is_bn=0 \
    --Adapter_downsample=${ADAPTER_DOWNSAMPLE} --num_conv_group=${NUM_CONV_GROUP} \
    --audio_length=1 --a_distill_token_dim=${ALIGN_DIM} --v_distill_token_dim=${ALIGN_DIM} \
    --weights=${PRETRAINED_WEIGHTS} \
    --save_pred_mask
    > ${LOG_DIR} 2>&1