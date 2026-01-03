import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from nets.MPAM import MultimodalPyramidAttentionalModule as MMP
from nets.Transformer import *
import timm

from einops import rearrange, repeat
import numpy as np
import copy
from ipdb import set_trace


from .htsat import HTSAT_Swin_Transformer
import nets.esc_config as esc_config
from .utils import do_mixup, get_mix_lambda, do_mixup_label


class PSP(nn.Module):
	"""Postive Sample Propagation module"""

	def __init__(self, a_dim=256, v_dim=256, hidden_dim=2014, out_dim=256):
		super(PSP, self).__init__()
		self.v_L1 = nn.Linear(v_dim, hidden_dim, bias=False)
		self.v_L2 = nn.Linear(v_dim, hidden_dim, bias=False)
		self.v_fc = nn.Linear(v_dim, out_dim, bias=False)
		self.a_L1 = nn.Linear(a_dim, hidden_dim, bias=False)
		self.a_L2 = nn.Linear(a_dim, hidden_dim, bias=False)
		self.a_fc = nn.Linear(a_dim, out_dim, bias=False)
		self.activation = nn.ReLU()
		# self.activation = nn.LeakyReLU()
		self.relu = nn.ReLU()
		self.dropout = nn.Dropout(p=0.1) # default=0.1
		self.layer_norm = nn.LayerNorm(out_dim, eps=1e-6)

		layers = [self.v_L1, self.v_L2, self.a_L1, self.a_L2, self.a_fc, self.v_fc]
		self.init_weights(layers)

	def init_weights(self, layers):
		for layer in layers:
			nn.init.xavier_uniform(layer.weight)
			# nn.init.orthogonal(layer.weight)
			# nn.init.kaiming_normal_(layer.weight, mode='fan_in')

	def forward(self, a_fea, v_fea, thr_val):
		# a_fea: [bs, 10, 256]
		# v_fea: [bs, 10, 256]
		# thr_val: the hyper-parameter for pruing process
		v_branch1 = self.dropout(self.activation(self.v_L1(v_fea))) #[bs, 10, hidden_dim]
		v_branch2 = self.dropout(self.activation(self.v_L2(v_fea)))
		a_branch1 = self.dropout(self.activation(self.a_L1(a_fea)))
		a_branch2 = self.dropout(self.activation(self.a_L2(a_fea)))

		beta_va = torch.bmm(v_branch2, a_branch1.permute(0, 2, 1)) # row(v) - col(a), [bs, 10, 10]
		beta_va /= torch.sqrt(torch.FloatTensor([v_branch2.shape[2]]).cuda())

		beta_va = F.relu(beta_va) # ReLU
		beta_av = beta_va.permute(0, 2, 1) # transpose

		sum_v_to_a = torch.sum(beta_va, dim=-1, keepdim=True)
		beta_va = beta_va / (sum_v_to_a + 1e-8) # [bs, 10, 10]
		gamma_va = (beta_va > thr_val).float() * beta_va
		sum_v_to_a = torch.sum(gamma_va, dim=-1, keepdim=True)  # l1-normalization
		gamma_va = gamma_va / (sum_v_to_a + 1e-8)

		sum_a_to_v = torch.sum(beta_av, dim=-1, keepdim=True)
		beta_av = beta_av / (sum_a_to_v + 1e-8)
		gamma_av = (beta_av > thr_val).float() * beta_av
		sum_a_to_v = torch.sum(gamma_av, dim=-1, keepdim=True)
		gamma_av = gamma_av / (sum_a_to_v + 1e-8)
		# set_trace()

		a_pos = torch.bmm(gamma_va, a_branch2)
		v_psp = v_fea + a_pos
		v_pos = torch.bmm(gamma_av, v_branch1)
		a_psp = a_fea + v_pos

		v_psp = self.dropout(self.relu(self.v_fc(v_psp)))
		a_psp = self.dropout(self.relu(self.a_fc(a_psp)))
		v_psp = self.layer_norm(v_psp)
		a_psp = self.layer_norm(a_psp)

		a_v_fuse = torch.mul(v_psp + a_psp, 0.5)
		# set_trace()
		return a_v_fuse, a_psp, v_psp


class TransformerBlock(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, num_heads=8):
		super().__init__()
		self.norm1 = nn.LayerNorm(dim)
		self.norm2 = nn.LayerNorm(dim)
		self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
		self.proj = nn.Linear(patch_token_num, learnable_modal_token_num)
		
	def forward(self, q, k):
		# q: [B, learnable_num_tokens, D], learnable audio/visual token
		# k,v: [B, L, D] - patch token
		# set_trace()
		q = self.norm1(q)
		k = self.norm1(k)
		ori_v = self.proj(k.permute(0,2,1).contiguous()).permute(0,2,1) # [B, learnable_modal_token_num,D]
		attn_out, _ = self.attn(q, k, k) # [learnable_num_tokens, B, D]
		out = attn_out + ori_v 
		out = self.norm2(out) # [learnable_num_tokens, B, D] 
		return out
	

class DistillNet(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, blk_num=4, num_heads=8):
		super().__init__()
		blk = TransformerBlock(dim, patch_token_num, learnable_modal_token_num, num_heads=num_heads)
		distill_layers = []
		for i in range(blk_num):
			distill_layers += [copy.deepcopy(blk)]
		self.distill_net = nn.Sequential(*distill_layers)
	
	def forward(self, q, k):
		for i in range(len(self.distill_net)):
			q = self.distill_net[i](q, k)
		return q
		


class AVVPNet(nn.Module):
	def __init__(self, opt, head, hidden_size, ffn_dim, n_channels):
		super(AVVPNet, self).__init__()
		self.opt = opt
		self.swin = timm.create_model('swinv2_large_window12_192_22k', pretrained=True)
		
		esc_config.dataset_path = "your processed audioset folder"
		esc_config.dataset_type = "audioset"
		esc_config.balanced_data = True
		esc_config.loss_type = "clip_bce"
		esc_config.sample_rate = 32000
		esc_config.hop_size = 320 
		esc_config.classes_num = 527
		# esc_config.checkpoint_path = os.path.join(opt.root_path, "DG-SCT/checkpoints/AudioSet/")
		esc_config.checkpoint_path = "pretrained_models/HTSAT/checkpoints/AudioSet/HTSAT_AudioSet_Saved_1.ckpt"
		self.htsat = HTSAT_Swin_Transformer(
			spec_size=esc_config.htsat_spec_size,
			patch_size=esc_config.htsat_patch_size,
			in_chans=1,
			num_classes=esc_config.classes_num,
			window_size=esc_config.htsat_window_size,
			config = esc_config,
			depths = esc_config.htsat_depth,
			embed_dim = esc_config.htsat_dim,
			patch_stride=esc_config.htsat_stride,
			num_heads=esc_config.htsat_num_head
		)
		checkpoint_path = esc_config.checkpoint_path
		tmp = torch.load(checkpoint_path, map_location='cpu')
		tmp = {k[10:]:v for k, v in tmp['state_dict'].items()}
		# set_trace()
		self.htsat.load_state_dict(tmp, strict=True)
		# print("")
		
		self.MMP = MMP(self.opt.hid_dim, ffn_dim, n_channels, nhead=head)
		
		self.fc_prob = nn.Linear(self.opt.swin_aligned_av_embed_dim, 25)
		self.fc_frame_att = nn.Linear(self.opt.swin_aligned_av_embed_dim, 25)
		self.fc_av_att = nn.Linear(self.opt.swin_aligned_av_embed_dim, 25)
		

		### ------------> for swin 
		hidden_list = []
		down_in_dim = []
		down_out_dim = []
		self.audio_tokens_list = nn.ParameterList([])
		self.visual_tokens_list = nn.ParameterList([])
		self.proj_align_a_list = nn.ModuleList([])
		self.proj_align_v_list = nn.ModuleList([])
		self.weight_a_list = nn.ModuleList([])
		self.weight_v_list = nn.ModuleList([])
		self.align_av_embed_dim = self.opt.swin_aligned_av_embed_dim
		self.audio_patch_num_init = 4096 # ??
		self.visual_patch_num_init = 2304
		#! for swin large
		self.audio_patch_num_list = []
		self.visual_patch_num_list = []
		self.a_learn_token_num_list = []
		self.v_learn_token_num_list = []
		for idx_layer, my_blk in enumerate(self.swin.layers):
			if not isinstance(my_blk.downsample, nn.Identity):
				down_in_dim.append(my_blk.downsample.reduction.in_features)
				down_out_dim.append(my_blk.downsample.reduction.out_features)
			visual_patch_num = self.visual_patch_num_init // (4 ** idx_layer)
			# for blk in my_blk.blocks:
			self.visual_patch_num_list.append(visual_patch_num)
			# hidden_d_size = blk.norm1.normalized_shape[0]
			hidden_d_size = my_blk.blocks[0].norm1.normalized_shape[0]
			hidden_list.append(hidden_d_size)
			v_learn_token_num = self.opt.visual_token_num
			self.v_learn_token_num_list.append(v_learn_token_num)
			visual_token_tmp = nn.Parameter(torch.randn(v_learn_token_num, hidden_d_size).cuda())
			nn.init.xavier_uniform_(visual_token_tmp)
			self.visual_tokens_list.append(visual_token_tmp)

		self.hidden_list = hidden_list #[192, 384, 768, 1536]


		a_hidden_list = []
		for idx_layer, my_blk in enumerate(self.htsat.layers):
			audio_patch_num = self.audio_patch_num_init // (4 ** idx_layer)
			self.audio_patch_num_list.append(audio_patch_num)
			hidden_d_size = my_blk.blocks[0].norm1.normalized_shape[0]
			a_hidden_list.append(hidden_d_size)
			a_learn_token_num = self.opt.audio_token_num
			self.a_learn_token_num_list.append(a_learn_token_num)
			audio_token_tmp = nn.Parameter(torch.randn(a_learn_token_num, hidden_d_size).cuda())
			nn.init.xavier_uniform_(audio_token_tmp)
			self.audio_tokens_list.append(audio_token_tmp)
		self.a_hidden_list = a_hidden_list #  [96, 192, 384, 768]

		for i in range(len(hidden_list)): 
			proj_v_tmp = nn.Linear(hidden_list[i], self.align_av_embed_dim, bias=False)
			# proj_v_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
			self.proj_align_v_list.append(proj_v_tmp)
		for i in range(len(a_hidden_list)):
			proj_a_tmp = nn.Linear(a_hidden_list[i], self.align_av_embed_dim, bias=False)
			# proj_v_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
			self.proj_align_a_list.append(proj_a_tmp)
			# self.proj_align_v_list.append(proj_v_tmp)


		self.audio_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(dim=a_hidden_list[i], patch_token_num=self.audio_patch_num_list[i], learnable_modal_token_num=self.opt.audio_token_num, blk_num=self.opt.a_distill_layer_num,  num_heads=self.opt.side_attn_head_num)
		for i in range(len(a_hidden_list))])
		self.vis_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(dim=hidden_list[i], patch_token_num=self.visual_patch_num_list[i], learnable_modal_token_num=self.opt.visual_token_num, blk_num=self.opt.v_distill_layer_num, num_heads=self.opt.side_attn_head_num)
		for i in range(len(hidden_list))])



	def forward(self, audio, vis, visual_st, mixup_lambda=None,):
		# f_a = self.fc_a(audio)
		# # 2d and 3d visual feature
		# vid_s = self.fc_v(visual).permute(0, 2, 1).unsqueeze(-1)
		# vid_s = F.avg_pool2d(vid_s, (8, 1)).squeeze(-1).permute(0, 2, 1)
		# vid_st = self.fc_st(visual_st)
		# f_v = torch.cat((vid_s, vid_st), dim=-1)
		# f_v = self.fc_fusion(f_v)
		b,t,c,w,h = vis.shape
		vis = rearrange(vis, 'b t c w h -> (b t) c w h') 
		f_v = self.swin.patch_embed(vis) # (b*t, 2304=48*48=192/patch_size-4, 192-embed-dim)
		# audio = repeat(audio, 'b t len dim -> b t c len dim', c=3)
		# audio = rearrange(audio, 'b t c w h -> (b t) c w h')
		# f_a = self.swin.patch_embed(audio) # (b*t, 2304, 192)
		
		audio = audio.view(audio.size(0)*audio.size(1), -1)
		# waveform = audio
		audio = self.htsat.spectrogram_extractor(audio)
		audio = self.htsat.logmel_extractor(audio)        
		audio = audio.transpose(1, 3)
		audio = self.htsat.bn0(audio)
		audio = audio.transpose(1, 3)
		if self.htsat.training:
			audio = self.htsat.spec_augmenter(audio)
		if self.htsat.training and mixup_lambda is not None:
			audio = do_mixup(audio, mixup_lambda)

		if audio.shape[2] > self.htsat.freq_ratio * self.htsat.spec_size:
			audio = self.htsat.crop_wav(audio, crop_size=self.htsat.freq_ratio * self.htsat.spec_size)
			audio = self.htsat.reshape_wav2img(audio)
		else: # this part is typically used, and most easy one
			audio = self.htsat.reshape_wav2img(audio)
		frames_num = audio.shape[2]
		f_a = self.htsat.patch_embed(audio)
		if self.htsat.ape:
			f_a = f_a + self.htsat.absolute_pos_embed
		f_a = self.htsat.pos_drop(f_a)   
		# print("f_a.shape: ", f_a.shape) # [bt, 4096, 96]
		#! other method also utilizes visual 3D features

		f_v_main_list = []
		#! main swin branch
		idx_block = 0
		with torch.no_grad():
			for layer_id, my_blk in enumerate(self.swin.layers):
				for blk_id, blk in enumerate(my_blk.blocks):
					f_v = blk(f_v) # [bt, num_token, dim]
				if idx_block != 3:
					f_v_main_list.append(f_v.clone())
				else:
					f_v_main_list.append(self.swin.norm(f_v).clone())
				f_v = my_blk.downsample(f_v)
				idx_block += 1

		f_a_main_list = []
		idx_block = 0
		with torch.no_grad():
			for _, my_blk_a in enumerate(self.htsat.layers) :
				for blk_a in my_blk_a.blocks:
					f_a, _ = blk_a(f_a) # [bt, num_token, dim]
				if idx_block != 3:
					f_a_main_list.append(f_a.clone())
				else:
					f_a_main_list.append(self.htsat.norm(f_a).clone())
				if my_blk_a.downsample is not None:
					f_a = my_blk_a.downsample(f_a)
				idx_block += 1

		# f_v_main_list: [bt, 2304, 192] x (2); [bt, 576, 384] x (2); \
		# [bt, 144, 768] x (18), [bt, 36, 1536] x (2)
		# f_a_main_list: [bt, 4096, 192] ; [bt, 1024, 192] ; \
		# [bt, 256, 384], [bt, 64, 768]


		audio_token_list, visual_token_list = [], []
		for i in range(len(self.audio_tokens_list)):
			audio_token_list.append(repeat(self.audio_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		for i in range(len(self.visual_tokens_list)):
			visual_token_list.append(repeat(self.visual_tokens_list[i], 'len dim -> bt len dim', bt=f_v.shape[0])) # (b*t, ada_audio_token_num, dim?)

		#! side branch
		blk_id_in_net = 0
		idx_layer = 0
		f_v_side_list = []
		for idx_layer in range(len(self.visual_tokens_list)):
			if idx_layer >= self.opt.start_tune_layers:
				side_v_token = visual_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_v_side = self.vis_adapter_blocks_p1[idx_layer](side_v_token, f_v_main_list[idx_layer])
				f_v_side = self.proj_align_v_list[idx_layer](f_v_side) # [bt,learnable_num_token, D]
				f_v_side_list.append(f_v_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]
		
		f_a_side_list = []
		for idx_layer in range(len(self.audio_tokens_list)):
			if idx_layer >= self.opt.start_tune_layers:
				side_a_token = audio_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_a_side = self.audio_adapter_blocks_p1[idx_layer](side_a_token, f_a_main_list[idx_layer]) # [learnable_num_token, bt, D_i]
				f_a_side = self.proj_align_a_list[idx_layer](f_a_side) # [bt,learnable_num_token, D]
				f_a_side_list.append(f_a_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]

		gate_f_a_side = torch.cat(f_a_side_list, dim=1).mean(2).mean(1) # [bt, dim]
		gate_f_v_side = torch.cat(f_v_side_list, dim=1).mean(2).mean(1) # [bt, dim]
		
		gate_f_a = rearrange(gate_f_a_side, '(b t) dim -> b t dim', b=b) # [b, t, dim]
		gate_f_v = rearrange(gate_f_v_side, '(b t) dim -> b t dim', b=b) # [b, t, dim]
		gate_f_v, gate_f_a = self.MMP(gate_f_v, gate_f_a)
		x = torch.cat([gate_f_v.unsqueeze(-2), gate_f_a.unsqueeze(-2)], dim=-2)
		frame_prob = torch.sigmoid(self.fc_prob(x))

		# attentive MMIL pooling
		frame_att = torch.softmax(self.fc_frame_att(x), dim=1)
		av_att = torch.softmax(self.fc_av_att(x), dim=2)
		temporal_prob = (frame_att * frame_prob)
		global_prob = (temporal_prob * av_att).sum(dim=2).sum(dim=1)

		a_prob = temporal_prob[:, :, 0, :].sum(dim=1)
		v_prob = temporal_prob[:, :, 1, :].sum(dim=1)

		return global_prob, a_prob, v_prob, frame_prob