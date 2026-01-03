
TASK_TYPE='AVQA'
SEED=42 

LR=3e-4
BS=32
ACCUM_ITR=1
AUDIO_TOKEN_NUM=4
VIS_TOKEN_NUM=4
DECAY_EPOCH=8
DECAY=0.1
a_start_tune_layers=0
v_start_tune_layers=0


PSP_THRESHOLD=0.095

LOSS_WEI=0.5
NET_VERSION='v4'
VERSION="swinLarge${NET_VERSION}_psp_thr${PSP_THRESHOLD}_seed${SEED}_bs${BS}_lr${LR}_accum${ACCUM_ITR}_begintune${a_start_tune_layers}${v_start_tune_layers}_avtoken${AUDIO_TOKEN_NUM}${VIS_TOKEN_NUM}_decay${DECAY_EPOCH}rate${DECAY}_lossw${LOSS_WEI}_rep"

LOG_DIR=./logs/tmp_${TASK_TYPE}_${VERSION}.log
echo saving log to ${LOG_DIR}

#! swin large (both)
# CUDA_VISIBLE_DEVICES=1 nohup python3 -u net_grd_avst/main_avst.py --seed=${SEED} --audio_dir=/data/yanbo/Dataset/AVQA/vggish \
#  --batch-size=${BS} --early_stop=20 --epochs=50 --checkpoint=${VERSION} --num_workers=16  \
#  --video_res14x14_dir=avqa/dataset --wandb=0  \
#  --mode='train' --log-interval=200 --lr=${LR} --decay_epoch=${DECAY_EPOCH} --decay=${DECAY} \
#  --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
#  --side_attn_head_num=8 --psp_thr_val=${PSP_THRESHOLD} --loss_weight=${LOSS_WEI} \
#  --not_use_cts_loss=0 --swin_aligned_av_embed_dim=512 \
#  --accum_itr 4 \
#   # > ${LOG_DIR} 2>&1 &



#! swin-htsat
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -u net_grd_avst/main_avst_swin_htsat.py --seed=${SEED} --audio_dir=/data/yanbo/Dataset/AVQA/vggish \
 --batch-size=${BS} --early_stop=20 --epochs=60 --checkpoint=${VERSION} --num_workers=16  \
 --video_res14x14_dir=/home/avqa/avmoe_data/frames --wandb=0  \
 --mode='train' --log-interval=200 --lr=${LR} --decay_epoch=${DECAY_EPOCH} --decay=${DECAY} \
 --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
 --side_attn_head_num=8 --psp_thr_val=${PSP_THRESHOLD} --loss_weight=${LOSS_WEI} \
 --not_use_cts_loss=0 --swin_aligned_av_embed_dim=512 \
 --accum_itr=${ACCUM_ITR} \
 --a_start_tune_layers=${a_start_tune_layers} \
 --v_start_tune_layers=${v_start_tune_layers} \
> ${LOG_DIR} 2>&1 \
