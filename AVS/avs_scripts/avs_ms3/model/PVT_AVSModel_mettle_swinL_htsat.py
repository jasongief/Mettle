import torch
import torch.nn as nn
import torchvision.models as models
from model.TPAVI import TPAVIModule
from ipdb import set_trace
import timm
import torch.nn.functional as F
from einops import rearrange, repeat
import math
import copy

from .htsat import HTSAT_Swin_Transformer
import model.esc_config as esc_config
from .utils import do_mixup, get_mix_lambda, do_mixup_label


class VisualAdapter_V2(nn.Module):
	"""Conventional Adapter layer, in which the weights of up and down sampler modules
	are parameters and are optimized."""

	def __init__(self, input_dim, output_dim, adapter_kind='bottleneck', dim_list=None, layer_idx=0, reduction_factor=4, opt=None ,use_bn=True, use_gate=False):
		super().__init__()
		self.adapter_kind = adapter_kind
		self.use_bn = use_bn
		self.is_multimodal = opt.is_multimodal
		self.opt = opt

		if use_gate:
			self.gate = nn.Parameter(torch.zeros(1))
		else:
			self.gate = None

		# if adapter_kind == "bottleneck" and self.is_multimodal:
		if adapter_kind == "bottleneck":
			self.down_sample_size = input_dim // reduction_factor

			### <------
			self.activation = nn.ReLU(inplace=True)
			self.down_sampler = nn.Conv2d(input_dim, self.down_sample_size, 1, groups=self.opt.num_conv_group, bias=False)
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
		else:
			raise NotImplementedError


	def forward(self, v_patch_token,  v_distill_token, a_distill_token):
		# v_patch_token: [BT, 2304, 192], v/a_distill_token: [BT, v/a_learn_token_num, 192]
		# if self.adapter_kind == "bottleneck" and self.is_multimodal:
		if self.is_multimodal:
			### -------> high dim att
			# cross-modal
			att_v2atk = torch.bmm(v_patch_token, a_distill_token.permute(0,2,1)) # [BT, 2304, a_learn_token_num] 
			att_v2atk = F.softmax(att_v2atk, dim=-1)
			va_token_res = torch.bmm(att_v2atk, a_distill_token) # [BT, 2304, 192]
			v_patch_token = v_patch_token + va_token_res # [BT, 2304, 192]
			# self-modal
			att_v2vtk = torch.bmm(v_patch_token, v_distill_token.permute(0,2,1)) # [BT, 2304, v_learn_token_num] 
			att_v2vtk = F.softmax(att_v2vtk, dim=-1)
			vv_token_res = torch.bmm(att_v2vtk, v_distill_token) # [BT, 2304, 192]
			v_patch_token = v_patch_token + vv_token_res # [BT, 2304, 192]
		else:
			# self-modal
			att_v2vtk = torch.bmm(v_patch_token, v_distill_token.permute(0,2,1)) # [BT, 2304, v_learn_token_num] 
			att_v2vtk = F.softmax(att_v2vtk, dim=-1)
			vv_token_res = torch.bmm(att_v2vtk, v_distill_token) # [BT, 2304, 192]
			v_patch_token = v_patch_token + vv_token_res # [BT, 2304, 192]
		output = v_patch_token
		if self.use_bn:
			output = self.bn2(output)
		if self.opt.is_post_layernorm:
			output = self.ln_post(output)
		return output



class SimplerTransformerBlock(nn.Module):
	def __init__(self, patch_dim, learn_token_dim, drop_rate=0.1, num_heads=8):
		super().__init__()
		self.proj_patch = nn.Linear(patch_dim, learn_token_dim)
		self.cross_attn = nn.MultiheadAttention(learn_token_dim, num_heads=num_heads, batch_first=True)
		self.relu = nn.ReLU()
		self.dropout = nn.Dropout(p=drop_rate) # default=0.1
		self.layer_norm = nn.LayerNorm(learn_token_dim, eps=1e-6)
	
	def forward(self, q, k):
		# q: [B, learnable_num_tokens, D], learnable audio/visual token
		# k=v: [B, L, D] -patch token
		k = self.proj_patch(k) # [B, L, learn_token_dim]
		#! add norm
		q = self.layer_norm(q)
		k = self.layer_norm(k)

		glb_k = k.mean(dim=1).unsqueeze(dim=1) # [BT, 1, learn_token_dim]
		out = self.cross_attn(query=q, key=k, value=k)[0] # # [bs, num_queries, d]
		# <- best
		out = self.dropout(self.relu(out)) 
		out = glb_k + out
		# best ->
		return out
	



class DistillNet(nn.Module):
	def __init__(self, patch_dim, learn_token_dim, blk_num=4, drop_rate=0.1, num_heads=8):
		super().__init__()
		blk = SimplerTransformerBlock(patch_dim, learn_token_dim, drop_rate=drop_rate, num_heads=num_heads)
		distill_layers = []
		for i in range(blk_num):
			distill_layers += [copy.deepcopy(blk)]
		self.distill_net = nn.Sequential(*distill_layers)
	
	def forward(self, q, k):
		for i in range(len(self.distill_net)):
			q = self.distill_net[i](q, k)
		return q
		

class Classifier_Module(nn.Module):
	def __init__(self, dilation_series, padding_series, NoLabels, input_channel):
		super(Classifier_Module, self).__init__()
		self.conv2d_list = nn.ModuleList()
		for dilation, padding in zip(dilation_series, padding_series):
			self.conv2d_list.append(nn.Conv2d(input_channel, NoLabels, kernel_size=3, stride=1, padding=padding, dilation=dilation, bias=True))
		for m in self.conv2d_list:
			m.weight.data.normal_(0, 0.01)

	def forward(self, x):
		out = self.conv2d_list[0](x)
		for i in range(len(self.conv2d_list)-1):
			out += self.conv2d_list[i+1](x)
		return out


class BasicConv2d(nn.Module):
	def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
		super(BasicConv2d, self).__init__()
		self.conv_bn = nn.Sequential(
			nn.Conv2d(in_planes, out_planes,
					  kernel_size=kernel_size, stride=stride,
					  padding=padding, dilation=dilation, bias=False),
			nn.BatchNorm2d(out_planes)
		)

	def forward(self, x):
		x = self.conv_bn(x)
		return x


class ResidualConvUnit(nn.Module):
	"""Residual convolution module.
	"""

	def __init__(self, features):
		"""Init.
		Args:
			features (int): number of features
		"""
		super().__init__()

		self.conv1 = nn.Conv2d(
			features, features, kernel_size=3, stride=1, padding=1, bias=True
		)
		self.conv2 = nn.Conv2d(
			features, features, kernel_size=3, stride=1, padding=1, bias=True
		)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, x):
		"""Forward pass.
		Args:
			x (tensor): input
		Returns:
			tensor: output
		"""
		out = self.relu(x)
		out = self.conv1(out)
		out = self.relu(out)
		out = self.conv2(out)

		return out + x

class FeatureFusionBlock(nn.Module):
	"""Feature fusion block.
	"""

	def __init__(self, features):
		"""Init.
		Args:
			features (int): number of features
		"""
		super(FeatureFusionBlock, self).__init__()

		self.resConfUnit1 = ResidualConvUnit(features)
		self.resConfUnit2 = ResidualConvUnit(features)

	def forward(self, *xs):
		"""Forward pass.
		Returns:
			tensor: output
		"""
		output = xs[0]

		if len(xs) == 2:
			output += self.resConfUnit1(xs[1])

		output = self.resConfUnit2(output)

		output = nn.functional.interpolate(
			output, scale_factor=2, mode="bilinear", align_corners=True
		)

		return output


class Interpolate(nn.Module):
	"""Interpolation module.
	"""

	def __init__(self, scale_factor, mode, align_corners=False):
		"""Init.
		Args:
			scale_factor (float): scaling
			mode (str): interpolation mode
		"""
		super(Interpolate, self).__init__()

		self.interp = nn.functional.interpolate
		self.scale_factor = scale_factor
		self.mode = mode
		self.align_corners = align_corners

	def forward(self, x):
		"""Forward pass.
		Args:
			x (tensor): input
		Returns:
			tensor: interpolated data
		"""

		x = self.interp(
			x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners
		)

		return x

class Pred_endecoder(nn.Module):
	# pvt-v2 based encoder decoder
	def __init__(self, channel=256, opt=None, config=None, vis_dim=[64, 128, 320, 512], tpavi_stages=[], tpavi_vv_flag=False, tpavi_va_flag=True):
		super(Pred_endecoder, self).__init__()
		self.cfg = config
		self.tpavi_stages = tpavi_stages
		self.tpavi_vv_flag = tpavi_vv_flag
		self.tpavi_va_flag = tpavi_va_flag
		self.vis_dim = vis_dim

		self.opt = opt
		
		self.relu = nn.ReLU(inplace=True)

		self.upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
		self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
		self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		self.upsample05 = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
		self.upsample025 = nn.Upsample(scale_factor=0.25, mode='bilinear', align_corners=True)

		self.conv4 = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], channel, self.vis_dim[3])
		self.conv3 = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], channel, self.vis_dim[2])
		self.conv2 = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], channel, self.vis_dim[1])
		self.conv1 = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], channel, self.vis_dim[0])

		self.path4 = FeatureFusionBlock(channel)
		self.path3 = FeatureFusionBlock(channel)
		self.path2 = FeatureFusionBlock(channel)
		self.path1 = FeatureFusionBlock(channel)


		self.x1_linear = nn.Linear(192,64)
		self.x2_linear = nn.Linear(384,128)
		self.x3_linear = nn.Linear(768,320)
		self.x4_linear = nn.Linear(1536,512)
		self.audio_linear = nn.Linear(self.opt.a_distill_token_dim, 128)

		# self.encoder_backbone = pvt_v2_b5() #!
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


		self.swin = timm.create_model('swinv2_large_window12_192_22k', pretrained=True)
		# self.swin = timm.create_model('swinv2_large_window12to16_192to256_22kft1k', pretrained=True)


		### ------------> for swin 
		hidden_list = []
		down_in_dim = []
		down_out_dim = []

		self.proj_align_a_list = nn.ModuleList([])
		self.proj_align_v_list = nn.ModuleList([])
		self.weight_a_list = nn.ModuleList([])
		self.weight_v_list = nn.ModuleList([])
		self.align_av_embed_dim = self.opt.swin_aligned_av_embed_dim 
		self.audio_patch_num_init = 4096 # ??
		self.visual_patch_num_init = 2304
		#! for swin large
		self.visual_patch_num_list = []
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
		self.hidden_list = hidden_list # [192, 384, 768, 1536]
		
		self.audio_patch_num_list = []
		a_hidden_list = []
		for idx_layer, my_blk in enumerate(self.htsat.layers):
			audio_patch_num = self.audio_patch_num_init // (4 ** idx_layer)
			self.audio_patch_num_list.append(audio_patch_num)
			hidden_d_size = my_blk.blocks[0].norm1.normalized_shape[0]
			a_hidden_list.append(hidden_d_size)
		self.a_hidden_list = a_hidden_list #  [96, 192, 384, 768]


		for i in range(len(hidden_list)): # 
			proj_a_tmp = nn.Linear(self.opt.a_distill_token_dim, hidden_list[i], bias=False)
			proj_v_tmp = nn.Linear(self.opt.v_distill_token_dim, hidden_list[i], bias=False)
			self.proj_align_a_list.append(proj_a_tmp)
			self.proj_align_v_list.append(proj_v_tmp)
		self.audio_tokens_list = nn.ParameterList([])
		self.a_learn_token_num_list = []
		a_learn_token_num = self.opt.audio_token_num
		for i in range(len(a_hidden_list)): # 前4 stage
			self.a_learn_token_num_list.append(a_learn_token_num)
			audio_token_tmp = nn.Parameter(torch.randn(a_learn_token_num, self.opt.a_distill_token_dim).cuda())
			nn.init.xavier_uniform_(audio_token_tmp)
			self.audio_tokens_list.append(audio_token_tmp)


		self.v_learn_token_num_list = []
		v_learn_token_num = self.opt.visual_token_num 
		self.v_learn_token_num_list.append(v_learn_token_num)
		self.visual_tokens_list = nn.ParameterList([])
		visual_token_tmp =  nn.Parameter(torch.randn(v_learn_token_num , self.opt.v_distill_token_dim))
		nn.init.xavier_uniform_(visual_token_tmp)
		self.visual_tokens_list.append(visual_token_tmp)

		self.audio_distill_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(patch_dim=a_hidden_list[i], learn_token_dim=self.opt.a_distill_token_dim, blk_num=self.opt.a_distill_layer_num, drop_rate=self.opt.distill_droprate, num_heads=self.opt.side_attn_head_num)
		for i in range(len(self.audio_tokens_list))])
		self.vis_distill_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(patch_dim=hidden_list[-1], learn_token_dim=self.opt.v_distill_token_dim, blk_num=self.opt.v_distill_layer_num, drop_rate=self.opt.distill_droprate, num_heads=self.opt.side_attn_head_num)
		for i in range(len(self.visual_tokens_list))])

		self.vis_firststage_adapter_blocks_p1 = nn.ModuleList([
			VisualAdapter_V2(input_dim=hidden_list[i], output_dim=hidden_list[i], adapter_kind="bottleneck", dim_list=hidden_list, layer_idx=i, reduction_factor=self.opt.Adapter_downsample, opt=opt, use_bn=self.opt.is_bn, use_gate=False)
			for i in range(len(hidden_list))])
		self.learn_h = self.learn_w = int(math.sqrt(self.opt.visual_token_num))
		self.ada_pool = nn.AdaptiveAvgPool2d((self.learn_h, self.learn_w))
		
		for i in self.tpavi_stages:
			setattr(self, f"tpavi_b{i+1}", TPAVIModule(in_channels=channel, mode='dot'))
			print("==> Build TPAVI block...")

		self.output_conv = nn.Sequential(
			nn.Conv2d(channel, 128, kernel_size=3, stride=1, padding=1),
			Interpolate(scale_factor=2, mode="bilinear"),
			nn.Conv2d(128, 32, kernel_size=3, stride=1, padding=1),
			nn.ReLU(True),
			nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
		)


	def pre_reshape_for_tpavi(self, x):
		# x: [B*5, C, H, W]
		_, C, H, W = x.shape
		try:
			x = x.reshape(-1, 5, C, H, W)
		except:
			print("pre_reshape_for_tpavi: ", x.shape)
		x = x.permute(0, 2, 1, 3, 4).contiguous() # [B, C, T, H, W]
		return x

	def post_reshape_for_tpavi(self, x):
		# x: [B, C, T, H, W]
		# return: [B*T, C, H, W]
		_, C, _, H, W = x.shape
		x = x.permute(0, 2, 1, 3, 4) # [B, T, C, H, W]
		x = x.view(-1, C, H, W)
		return x

	def tpavi_vv(self, x, stage):
		# x: visual, [B*T, C=256, H, W]
		tpavi_b = getattr(self, f'tpavi_b{stage+1}')
		x = self.pre_reshape_for_tpavi(x) # [B, C, T, H, W]
		x, _ = tpavi_b(x) # [B, C, T, H, W]
		x = self.post_reshape_for_tpavi(x) # [B*T, C, H, W]
		return x

	def tpavi_va(self, x, audio, stage):
		# x: visual, [B*T, C=256, H, W]
		# audio: [B*T, 128]
		# ra_flag: return audio feature list or not
		tpavi_b = getattr(self, f'tpavi_b{stage+1}')
		try:
			audio = audio.view(-1, 5, audio.shape[-1]) # [B, T, 128]
		except:
			print("tpavi_va: ", audio.shape)
		x = self.pre_reshape_for_tpavi(x) # [B, C, T, H, W]
		x, a = tpavi_b(x, audio) # [B, C, T, H, W], [B, T, C]
		x = self.post_reshape_for_tpavi(x) # [B*T, C, H, W]
		return x, a

	def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
		return block(dilation_series, padding_series, NoLabels, input_channel)

	def forward(self, x, audio_feature=None, mixup_lambda=None, is_training=False):
		# ---------> yb:add
		# set_trace()
		B, frame, C, H, W = x.shape
		x = x.view(B*frame, C, H, W)
		audio = audio_feature
		audio = audio.view(audio.size(0)*audio.size(1), -1)

		x = F.interpolate(x, mode='bicubic',size=[192,192])
		f_v = self.swin.patch_embed(x)
		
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

		idx_layer = 0
		multi_scale = []
		idx_block = 0
		#! main swin branch
		f_v_main_list = []
		with torch.no_grad():
			for _, my_blk in enumerate(self.swin.layers) :
				for blk in my_blk.blocks:
					f_v = blk(f_v) # [bt, num_token, dim]
				if idx_block != 3:
					f_v_main_list.append(f_v.clone())
				else:
					f_v_main_list.append(self.swin.norm(f_v).clone())
				f_v = my_blk.downsample(f_v)
				idx_block += 1

		f_a_main_list = []
		with torch.no_grad():
			for layer_idx, my_blk_a in enumerate(self.htsat.layers) :
				for blk_a in my_blk_a.blocks:
					f_a, _ = blk_a(f_a) # [bt, num_token, dim]
				f_a_main_list.append(f_a.clone())
				if my_blk_a.downsample is not None:
					f_a = my_blk_a.downsample(f_a)
		# f_a_main_list: [bt, 2304, 192] x (2); [bt, 576, 384] x (2); \
		# [bt, 144, 768] x (18), [bt, 36, 1536] x (2)

		audio_token_list, visual_token_list = [], []
		for i in range(len(self.audio_tokens_list)): # 4
			audio_token_list.append(repeat(self.audio_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		for i in range(len(self.visual_tokens_list)): # 1
			visual_token_list.append(repeat(self.visual_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		#! side branch
		f_a_side_list = []
		for idx_layer in range(len(self.audio_tokens_list)): # 4
			side_a_token = audio_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
			f_a_side = self.audio_distill_adapter_blocks_p1[idx_layer](side_a_token, f_a_main_list[idx_layer]) # [bt, learnable_num_token, D_distill_a]
			f_a_side_list.append(f_a_side.unsqueeze(1)) # [bt, 1, learnable_num_token, D_distill_a]

		avg_f_a_side = torch.cat(f_a_side_list, dim=1).mean(2).mean(1) # [bt, D], averaged audio feature
		avg_f_a_side_tmp = f_a_side_list[-1].squeeze(1)

		for idx_layer in range(len(self.visual_tokens_list)): # 1
			side_v_token = visual_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
			f_v_side = self.vis_distill_adapter_blocks_p1[idx_layer](side_v_token, f_v_main_list[-1]) # [bt, learnable_num_token, D_distill_v]
			
		f_v_side_list = []
		f_a_side_list = []
		for i in range(len(self.hidden_list)): # 4
			align_f_a_side = self.proj_align_a_list[i](avg_f_a_side_tmp) # [bt, learn_a_num, D_0/1/2/3]
			align_f_v_side = self.proj_align_v_list[i](f_v_side) # [bt, learn_v_num, D_0/1/2/3]
			f_a_side_list.append(align_f_a_side) # [bt, learnable_num_token, D_0/1/2]
			f_v_side_list.append(align_f_v_side) # [bt, learnable_num_token, D_0/1/2]

		new_f_a_main_list = []
		new_f_v_main_list = []
		for idx_layer in range(len(self.hidden_list)):
			new_f_v_main = self.vis_firststage_adapter_blocks_p1[idx_layer](f_v_main_list[idx_layer],  f_v_side_list[idx_layer], f_a_side_list[idx_layer])
			new_f_v_main = rearrange(new_f_v_main.permute(0, 2, 1), 'b d (H W) -> b d H W', H=int(math.sqrt(new_f_v_main.shape[1])))
			new_f_v_main = rearrange(new_f_v_main, 'b d h w -> b h w d')
			new_f_v_main_list.append(new_f_v_main)

		audio_feature = rearrange(avg_f_a_side, '(b t) d -> b t d', t=5)
		audio_feature = self.audio_linear(audio_feature) # [b, t, 128]

		x1 = self.x1_linear(new_f_v_main_list[0])
		x2 = self.x2_linear(new_f_v_main_list[1])
		x3 = self.x3_linear(new_f_v_main_list[2])
		x4 = self.x4_linear(new_f_v_main_list[3])

		x1 = F.interpolate(rearrange(x1, 'BF w h c -> BF c w h'), mode='bicubic',size=[56,56])
		x2 = F.interpolate(rearrange(x2, 'BF w h c -> BF c w h'), mode='bicubic',size=[28,28])
		x3 = F.interpolate(rearrange(x3, 'BF w h c -> BF c w h'), mode='bicubic',size=[14,14])
		x4 = F.interpolate(rearrange(x4, 'BF w h c -> BF c w h'), mode='bicubic',size=[7,7])

		conv1_feat = self.conv1(x1)    # BF x 256 x 56 x 56
		conv2_feat = self.conv2(x2)    # BF x 256 x 28 x 28
		conv3_feat = self.conv3(x3)    # BF x 256 x 14 x 14
		conv4_feat = self.conv4(x4)    # BF x 256 x  7 x  7
		# print(conv1_feat.shape, conv2_feat.shape, conv3_feat.shape, conv4_feat.shape)

		feature_map_list = [conv1_feat, conv2_feat, conv3_feat, conv4_feat]
		a_fea_list = [None] * 4

		if len(self.tpavi_stages) > 0:
			if (not self.tpavi_vv_flag) and (not self.tpavi_va_flag):
				raise Exception('tpavi_vv_flag and tpavi_va_flag cannot be False at the same time if len(tpavi_stages)>0, \
					tpavi_vv_flag is for video self-attention while tpavi_va_flag indicates the standard version (audio-visual attention)')
			for i in self.tpavi_stages:
				tpavi_count = 0
				conv_feat = torch.zeros_like(feature_map_list[i]).cuda()
				if self.tpavi_vv_flag:
					conv_feat_vv = self.tpavi_vv(feature_map_list[i], stage=i)
					conv_feat += conv_feat_vv
					tpavi_count += 1
				if self.tpavi_va_flag:
					conv_feat_va, a_fea = self.tpavi_va(feature_map_list[i], audio_feature, stage=i)
					conv_feat += conv_feat_va
					tpavi_count += 1
					a_fea_list[i] = a_fea
				conv_feat /= tpavi_count
				feature_map_list[i] = conv_feat # update features of stage-i which conduct non-local

		conv4_feat = self.path4(feature_map_list[3])            # BF x 256 x 14 x 14
		conv43 = self.path3(conv4_feat, feature_map_list[2])    # BF x 256 x 28 x 28
		conv432 = self.path2(conv43, feature_map_list[1])       # BF x 256 x 56 x 56
		conv4321 = self.path1(conv432, feature_map_list[0])     # BF x 256 x 112 x 112

		pred = self.output_conv(conv4321)   # BF x 1 x 224 x 224
		consist_loss = torch.Tensor([0])
		return pred, feature_map_list, a_fea_list, consist_loss




if __name__ == "__main__":
	import sys
	sys.path.append("AVS/avs_scripts/avs_s4")
	from base_options import BaseOptions
	args = BaseOptions().parse()

	imgs = torch.randn(16, 5, 3, 192, 192).cuda()
	audio = torch.randn(16, 5, 192, 192).cuda()
	# model = Pred_endecoder(channel=256)
	model = Pred_endecoder(channel=256, opt=args, tpavi_stages=[0,1,2,3], tpavi_va_flag=True,)
	model = model.cuda()
	# output = model(imgs)
	output = model(imgs, audio)
	set_trace()