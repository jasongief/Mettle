import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import copy
import math
from ipdb import set_trace

from torch import Tensor
from typing import Optional, Any
from einops import rearrange, repeat

from timm.models.vision_transformer import Attention
import timm
import loralib as lora
from .my_layers import PHMLinear
from transformers.activations import get_activation


from .htsat import HTSAT_Swin_Transformer
import nets.esc_config as esc_config
from .utils import do_mixup, get_mix_lambda, do_mixup_label



torch.manual_seed(0)
np.random.seed(0)
torch.cuda.manual_seed(0)
torch.cuda.manual_seed_all(0)


from nets.ast_models import ASTModel
from nets.my_vit import my_vit

def _get_clones(module, N):
	return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class VisualAdapter(nn.Module):
	"""Conventional Adapter layer, in which the weights of up and down sampler modules
	are parameters and are optimized."""
	def __init__(self, input_dim, output_dim, adapter_kind, dim_list=None, layer_idx=0, reduction_factor=16, opt=None ,use_bn=True, use_gate=False):
		super().__init__()
		self.adapter_kind = adapter_kind
		self.use_bn = use_bn
		self.is_multimodal = opt.is_multimodal
		self.opt = opt

		# if use_gate:
		# 	self.gate = nn.Parameter(torch.zeros(1))
		# else:
		# 	self.gate = None

		if adapter_kind == "bottleneck" and self.is_multimodal:
			self.down_sample_size = input_dim // reduction_factor
			### -----> attention 
			# self.my_tokens = nn.Parameter(torch.rand((self.opt.num_tokens, input_dim))) # latent tokens
			# self.gate_av = nn.Parameter(torch.zeros(1))
			### <------
			# self.activation = nn.ReLU(inplace=True)
			self.activation = nn.GELU()
			self.down_sampler = nn.Conv2d(input_dim, self.down_sample_size, 1, groups=self.opt.num_conv_group, bias=False)
			self.up_sampler = nn.Conv2d(self.down_sample_size, output_dim, 1, groups=self.opt.num_conv_group, bias=False)
			nn.init.xavier_uniform_(self.down_sampler.weight, gain=0.1)
			nn.init.xavier_uniform_(self.up_sampler.weight, gain=0.1)

			if use_bn:
				self.bn1 = nn.BatchNorm2d(self.down_sample_size)
				self.bn2 = nn.BatchNorm2d(output_dim)
			### -------> yb: add
			if self.opt.is_before_layernorm:
				self.ln_before = nn.LayerNorm(output_dim)
			if self.opt.is_post_layernorm:
				self.ln_post = nn.LayerNorm(output_dim)
			### <---------

		elif adapter_kind == "bottleneck":
			self.down_sample_size = input_dim // reduction_factor
			self.activation = nn.ReLU(inplace=True)
			self.down_sampler = nn.Conv2d(input_dim, self.down_sample_size, 1, groups=self.opt.num_conv_group, bias=False)
			# nn.init.zeros_(self.down_sampler) # yb:for lora
			self.up_sampler = nn.Conv2d(self.down_sample_size, output_dim, 1, groups=self.opt.num_conv_group, bias=False)
			if use_bn:
				self.bn1 = nn.BatchNorm2d(self.down_sample_size)
				self.bn2 = nn.BatchNorm2d(output_dim)
			### -------> yb: add
			if self.opt.is_before_layernorm:
				self.ln_before = nn.LayerNorm(output_dim)
			if self.opt.is_post_layernorm:
				self.ln_post = nn.LayerNorm(output_dim)
			### <---------

		elif adapter_kind == "basic":
			self.activation = nn.ReLU(inplace=True)
			# self.conv = nn.Conv2d(input_dim, output_dim, 1, bias=False)
			self.conv = nn.Linear(input_dim, output_dim, bias=False)
			if use_bn:
				self.bn = nn.BatchNorm1d(output_dim)
		elif adapter_kind == "cma" and self.is_multimodal:
			if use_bn:
				self.bn = nn.BatchNorm2d(output_dim)
			if self.opt.is_before_layernorm:
				self.ln_before = nn.LayerNorm(output_dim)
			if self.opt.is_post_layernorm:
				self.ln_post = nn.LayerNorm(output_dim)
		else:
			raise NotImplementedError


	def forward(self, modal_token, side_token=None):
		if self.adapter_kind == "cma" and self.is_multimodal:
			att_m2s = torch.bmm(modal_token, side_token.permute(0, 2, 1)) # [b, 2304=patch_num, num_of_latent_token]
			att_m2s = F.softmax(att_m2s, dim=-1)
			model_token_res = torch.bmm(att_m2s, side_token) # [b, 2304, d]
			if self.opt.is_before_layernorm:
				# x = self.ln_before(x.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)
				model_token_res = self.ln_before(model_token_res)
			if self.use_bn:
				output = self.bn(model_token_res)


		if self.adapter_kind == "bottleneck" and self.is_multimodal:
			att_m2s = torch.bmm(modal_token, side_token.permute(0, 2, 1)) # [b, 2304=patch_num, num_of_latent_token]
			att_m2s = F.softmax(att_m2s, dim=-1)
			model_token_res = torch.bmm(att_m2s, side_token) # [b, 2304, d]
			### <----------
			if self.opt.is_before_layernorm:
				# x = self.ln_before(x.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)
				model_token_res = self.ln_before(model_token_res)

			z = self.down_sampler(model_token_res.permute(0,2,1).unsqueeze(-1))# [bt, down_sample_dim, num_token, 1]
			# z = z.unsqueeze(-1) # [bt, down_sample_dim, num_token]
			## <----
			if self.use_bn:
				z = self.bn1(z)
			z = self.activation(z)
			output = self.up_sampler(z) # [bt, up_sample_dim, num_token, 1]
			if self.use_bn:
				output = self.bn2(output)
	
		elif self.adapter_kind == "bottleneck":
			if self.opt.is_before_layernorm:
				x = self.ln_before(x.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)
			z = self.down_sampler(x)
			if self.use_bn:
				z = self.bn1(z)
			output = self.up_sampler(z)
			if self.use_bn:
				output = self.bn2(output)
			
		elif self.adapter_kind == "basic":
			output = self.conv(x)
			if self.use_bn:
				output = self.bn(rearrange(output, 'N C L -> N L C') )
				output = rearrange(output, 'N L C -> N C L')


		if self.opt.is_post_layernorm:
			output = self.ln_post(output.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)

		# if self.gate is not None:
		# 	output = self.gate * output
		return output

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
		return a_v_fuse, v_psp, a_psp




class TransformerBlock(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, num_heads=8):
		super().__init__()
		self.norm1 = nn.LayerNorm(dim)
		self.norm2 = nn.LayerNorm(dim)
		self.attn = nn.MultiheadAttention(dim, num_heads)
		self.proj = nn.Linear(patch_token_num, learnable_modal_token_num)
		
	def forward(self, q, k, v):
		# q: [learnable_num_tokens, B, D], learnable audio/visual token
		# k,v: [L, B, D] -  patch token
		q = self.norm1(q)
		k = self.norm1(k)
		v = self.norm1(v)
		ori_v = self.proj(v.permute(1,2,0).contiguous()).permute(2,0,1) # [learnable_modal_token_num, B, D]
		attn_out, _ = self.attn(q, k, v) # [learnable_num_tokens, B, D]
		out = attn_out + ori_v
		out = self.norm2(out) # [learnable_num_tokens, B, D] 
		return out
	

class MMIL_Net(nn.Module):

	def __init__(self, opt):
		super(MMIL_Net, self).__init__()
		self.opt = opt
		# choose which ViTs you want
		if opt.vis_encoder_type == 'swin':
			self.swin = timm.create_model('swinv2_large_window12_192_22k', pretrained=True)
			# self.swin = timm.create_model('swinv2_base_window12_192_22k', pretrained=True)
			# self.swin = timm.create_model('swin_large_patch4_window7_224', pretrained=True)
			# self.swin = timm.create_model('swin_large_patch4_window7_224', pretrained=True)
			# self.swin = timm.create_model('swinv2_large_window12to16_192to256_22kft1k', pretrained=True)
			# self.swin = timm.create_model('swinv2_large_window12to24_192to384_22kft1k', pretrained=True)
		elif opt.vis_encoder_type == 'vit':
			self.ViT = my_vit(name='vit_large_patch16_224_in21k')
			# self.ViT = my_vit(name='vit_base_patch16_224_in21k')
			# self.ViT = my_vit(name='vit_tiny_patch16_224_in21k')
			# self.ViT = my_vit(name='vit_small_patch16_224_in21k')

	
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
		self.htsat.load_state_dict(tmp, strict=True)
		
		self.psp = PSP(a_dim=self.opt.swin_aligned_av_embed_dim, v_dim=self.opt.swin_aligned_av_embed_dim, hidden_dim=self.opt.swin_aligned_av_embed_dim, out_dim=256)
		self.mlp_class = nn.Linear(256, 64, bias=False) # swinv2-Base and vit-large
		self.mlp_class_2 = nn.Linear(64, 29, bias=False)
		
		hidden_list = []
		down_in_dim = []
		down_out_dim = []
		#! swin: 4 layers, blocks_num: [2, 2, 18, 2]
		self.audio_tokens_list = nn.ParameterList([])
		self.visual_tokens_list = nn.ParameterList([])
		self.proj_a2v_list = nn.ModuleList([])
		self.task_tokens_list = []
		self.proj_align_a_list = nn.ModuleList([])
		self.proj_align_v_list = nn.ModuleList([])
		self.align_av_embed_dim = self.opt.swin_aligned_av_embed_dim 
		self.audio_patch_num_init = 4096
		self.visual_patch_num_init = 2304
		#! for swin large
		self.audio_patch_num_list = []
		self.visual_patch_num_list = []
		if opt.vis_encoder_type == 'swin':
			## ------------> for swin 
			for idx_layer, my_blk in enumerate(self.swin.layers) :
				if not isinstance(my_blk.downsample, nn.Identity):
					down_in_dim.append(my_blk.downsample.reduction.in_features)
					down_out_dim.append(my_blk.downsample.reduction.out_features)
				visual_patch_num = self.visual_patch_num_init // (4 ** idx_layer)
				for blk in my_blk.blocks:
					self.visual_patch_num_list.append(visual_patch_num)
					hidden_d_size = blk.norm1.normalized_shape[0] # original lavish
					# hidden_d_size = blk.attn.qkv.in_features
					hidden_list.append(hidden_d_size)
					proj_v_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
					self.proj_align_v_list.append(proj_v_tmp)
					visual_token_tmp = nn.Parameter(torch.randn(opt.visual_token_num, hidden_d_size).cuda())
					nn.init.xavier_uniform_(visual_token_tmp)
					self.visual_tokens_list.append(visual_token_tmp)
			self.hidden_list = hidden_list # [192, 384, 768, 1536]
     
			a_hidden_list = []
			for idx_layer, my_blk in enumerate(self.htsat.layers):
				for blk in my_blk.blocks: 
					audio_patch_num = self.audio_patch_num_init // (4 ** idx_layer)
					self.audio_patch_num_list.append(audio_patch_num)
					hidden_d_size = blk.norm1.normalized_shape[0]
					a_hidden_list.append(hidden_d_size)
					
					proj_a_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
					self.proj_align_a_list.append(proj_a_tmp)
					audio_token_tmp = nn.Parameter(torch.randn(opt.audio_token_num, hidden_d_size).cuda())
					nn.init.xavier_uniform_(audio_token_tmp)
					self.audio_tokens_list.append(audio_token_tmp)
			self.a_hidden_list = a_hidden_list #  [96, 192, 384, 768]
     
			# set_trace()


		if opt.vis_encoder_type == 'vit':
			raise NotImplementedError


		if self.opt.is_audio_adapter_p1: 
			self.audio_adapter_blocks_p1 = nn.ModuleList([
				TransformerBlock(dim=a_hidden_list[i], patch_token_num=self.audio_patch_num_list[i], learnable_modal_token_num=self.opt.audio_token_num, num_heads=self.opt.side_attn_head_num)
			for i in range(len(a_hidden_list))])
			self.vis_adapter_blocks_p1 = nn.ModuleList([
				TransformerBlock(dim=hidden_list[i], patch_token_num=self.visual_patch_num_list[i], learnable_modal_token_num=self.opt.visual_token_num, num_heads=self.opt.side_attn_head_num)
			for i in range(len(hidden_list))])


	def forward_swin(self, audio, vis, rand_train_idx=12, stage='eval', mixup_lambda=None):
		# audio: [bs, T, h_a, w_a], mel-spectgram after resizing
		# vis:   [bs, T, 3, h_v, w_v], here h_a = h_v = w_a = w_v = 192
	   ##### ----------> swin
		# set_trace()	   
		b,t,c,w,h = vis.shape
		vis = rearrange(vis, 'b t c w h -> (b t) c w h') 
		f_v = self.swin.patch_embed(vis) # (b*t, 2304=48*48=192/patch_size-4, 192-embed-dim)
       
		audio = audio[0]
		audio = audio.view(audio.size(0)*audio.size(1), -1)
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


		f_v_main_list = []
		#! main swin branch
		with torch.no_grad():
			for layer_id, my_blk in enumerate(self.swin.layers):
				for blk_id, blk in enumerate(my_blk.blocks):
					f_v = blk(f_v) # [bt, num_token, dim]
					f_v_main_list.append(f_v.clone())
				f_v = my_blk.downsample(f_v)
		
		f_a_main_list = []
		with torch.no_grad():
			for _, my_blk_a in enumerate(self.htsat.layers) :
				for blk_a in my_blk_a.blocks:
					f_a, _ = blk_a(f_a) # [bt, num_token, dim]
					f_a_main_list.append(f_a.clone())
				if my_blk_a.downsample is not None:
					f_a = my_blk_a.downsample(f_a)
		# f_v_main_list: [bt, 2304, 192] x (2); [bt, 576, 384] x (2); \
		# [bt, 144, 768] x (18), [bt, 36, 1536] x (2)
  
		#! prepare task-specific tokens, audio tokens
		audio_token_list, visual_token_list = [], []
		for i in range(len(self.audio_tokens_list)):
			audio_token_list.append(repeat(self.audio_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		for i in range(len(self.visual_tokens_list)):
			visual_token_list.append(repeat(self.visual_tokens_list[i], 'len dim -> bt len dim', bt=f_v.shape[0])) # (b*t, ada_audio_token_num, dim?)

		#! side branch
		blk_id_in_net = 0
		idx_layer = 0
		f_a_side_list = []
		f_v_side_list = []
		for idx_layer in range(len(self.audio_tokens_list)):
			if idx_layer >= self.opt.start_tune_layers:
				side_a_token = audio_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_a_side = self.audio_adapter_blocks_p1[idx_layer](side_a_token.permute(1,0,2), f_a_main_list[idx_layer].permute(1,0,2), f_a_main_list[idx_layer].permute(1,0,2)) # [learnable_num_token, bt, D]
				f_a_side = self.proj_align_a_list[idx_layer](f_a_side.permute(1,0,2).contiguous()) # [bt,learnable_num_token, D]
				f_a_side_list.append(f_a_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]
		for idx_layer in range(len(self.visual_tokens_list)):
			if idx_layer >= self.opt.start_tune_layers:
				side_v_token = visual_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_v_side = self.vis_adapter_blocks_p1[idx_layer](side_v_token.permute(1,0,2), f_v_main_list[idx_layer].permute(1,0,2), f_v_main_list[idx_layer].permute(1,0,2))
				f_v_side = self.proj_align_v_list[idx_layer](f_v_side.permute(1,0,2).contiguous()) # [bt,learnable_num_token, D]
				f_v_side_list.append(f_v_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]
		
		gate_f_a_side = torch.cat(f_a_side_list, dim=1).mean(2).mean(1) # [bt, dim]
		gate_f_v_side = torch.cat(f_v_side_list, dim=1).mean(2).mean(1) # [bt, dim]
		
		gate_f_a = rearrange(gate_f_a_side, '(b t) dim -> b t dim', b=b) # [b, t, dim]
		gate_f_v = rearrange(gate_f_v_side, '(b t) dim -> b t dim', b=b) # [b, t, dim]
		out_av, _, _ = self.psp(gate_f_a, gate_f_v, thr_val=self.opt.psp_thr_val)

		p_av = self.mlp_class(out_av)
		# f_a = rearrange(audio, 'b t dim -> (b t) dim')
		# p_av = nn.ReLU()(p_av)
		p_av = self.mlp_class_2(p_av)
		# due to BCEWithLogitsLoss
		p_av = F.softmax(p_av, dim=-1)
		p_av = rearrange(p_av, 'b t dim -> (b t) dim')

		return p_av


	def forward(self, audio, vis, rand_train_idx=12, stage='eval'):
		if self.opt.vis_encoder_type == 'swin':
			return self.forward_swin(audio, vis, rand_train_idx=12, stage='eval')
		if self.opt.vis_encoder_type == 'vit':
			return self.forward_vit(audio, vis, rand_train_idx=12, stage='eval')