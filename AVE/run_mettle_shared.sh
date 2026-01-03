TASK_TYPE='AVE'
LR=4e-4
BS=16
AUDIO_TOKEN_NUM=1
VIS_TOKEN_NUM=1
ALIGN_DIM=256
A_DISTILL_LAYER_NUM=1
V_DISTILL_LAYER_NUM=1

NET_VERSION='swinL_best'
NET_TYPE='swin'
# NET_TYPE='vit' # use this net type to run 'Vit-L-16'
VERSION="${NET_TYPE}_${NET_VERSION}_bs${BS}_lr${LR}_avtoken${AUDIO_TOKEN_NUM}${VIS_TOKEN_NUM}_avditillayers${A_DISTILL_LAYER_NUM}${V_DISTILL_LAYER_NUM}_adapterdsmple${ADAPTER_DOWNSAMPLE}_group${NUM_CONV_GROUP}_distilldim${ALIGN_DIM}"
LOG_DIR=./train_logs/${TASK_TYPE}_${VERSION}.log
echo saving log to ${LOG_DIR}

#! for Swin-V2-L
CUDA_VISIBLE_DEVICES=0 python3 -u main_mettle_shared.py --Adapter_downsample=8 --accum_itr=2 \
	--batch_size=${BS} --decay=0.35 --decay_epoch=3 --early_stop=6 --epochs=20 --is_audio_adapter_p1=1 --is_audio_adapter_p2=0 \
	--is_audio_adapter_p3=0 --is_before_layernorm=1 --is_bn=1 --is_fusion_before=1 --is_gate=0  \
	--is_post_layernorm=1 --is_vit_ln=0 --lr=${LR} \
	--mode=train \
	--model=MMIL_Net --num_conv_group=2  --num_workers=16 \
	--vis_encoder_type=${NET_TYPE} --checkpoint=${VERSION} --start_tune_layers=0 \
	--side_attn_head_num=8 --psp_thr_val=0.095 \
	--swin_aligned_av_embed_dim=256 \
    --version_show=${VERSION} \
    --audio_token_num=${AUDIO_TOKEN_NUM} --visual_token_num=${VIS_TOKEN_NUM} \
    --a_distill_layer_num=${A_DISTILL_LAYER_NUM} --v_distill_layer_num=${V_DISTILL_LAYER_NUM} \
# 	# &> ${LOG_DIR} 

# #! for ViT-L-16
# uncomment following commands to run Mettle model using Vit-L-16
# the model version should also be changed 'net_mettle_vit' in main_mettle_shared.py
CUDA_VISIBLE_DEVICES=1 python3 -u main_mettle_shared.py --Adapter_downsample=8 --accum_itr=2 \
	--batch_size=16 --decay=0.35 --decay_epoch=3 --early_stop=20 --epochs=50 --is_audio_adapter_p1=1 --is_audio_adapter_p2=0 \
	--is_audio_adapter_p3=0 --is_before_layernorm=1 --is_bn=1 --is_fusion_before=1 --is_gate=0  \
	--is_post_layernorm=1 --is_vit_ln=0 \
	--mode=train --lr=${LR} \
	--model=MMIL_Net --num_conv_group=2 --num_tokens=2 --num_workers=16 \
	--vis_encoder_type=${NET_TYPE} --checkpoint=${VERSION} --start_tune_layers=0 \
	--audio_token_num=1 --visual_token_num=1 --side_attn_head_num=8 --psp_thr_val=0.095 &> ${LOG_DIR}
# # #  &> ${LOG_DIR}


