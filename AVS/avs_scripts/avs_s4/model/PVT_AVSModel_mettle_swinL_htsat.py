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

from .models import EncoderLayer, Encoder, DecoderLayer, Decoder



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
		if self.is_multimodal:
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



class TransformerBlock(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, num_heads=8):
		super().__init__()
		self.norm1 = nn.LayerNorm(dim)
		self.norm2 = nn.LayerNorm(dim)
		self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
		self.patch_token_num = patch_token_num
		self.mlp = nn.Sequential(
			nn.Linear(dim, dim // 4),
			nn.GELU(),
			nn.Linear(dim // 4, dim)
		)
		learn_h = learn_w = int(math.sqrt(learnable_modal_token_num))
		self.proj = nn.Linear(patch_token_num, learnable_modal_token_num)
		
	def forward(self, q, k, v):
		# q: [B, learnable_num_tokens, D], learnable audio/visual token
		# k,v: [B, L, D] - patch token
		q = self.norm1(q)
		k = self.norm1(k)
		v = self.norm1(v)
		patch_H = patch_W = int(math.sqrt(self.patch_token_num))

		ori_v = self.proj(v.permute(0,2,1)).permute(0,2,1) # [B, learnable_modal_token_num, D]
		attn_out, _ = self.attn(q, k, v) # [B, learnable_num_tokens, D]
		out = attn_out + ori_v 
		out = self.norm2(out) # [B, learnable_num_tokens, D] 
		return out
	

class SimplerTransformerBlock(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, num_heads=8):
		super().__init__()
		self.norm1 = nn.LayerNorm(dim)
		self.norm2 = nn.LayerNorm(dim)
		self.patch_token_num = patch_token_num
		learn_h = learn_w = int(math.sqrt(learnable_modal_token_num))
		self.proj = nn.Linear(patch_token_num, learnable_modal_token_num)
		
	def forward(self, q, k, v):
		# q: [B, learnable_num_tokens, D], learnable audio/visual token
		# k,v: [B, L, D] -patch token
		# set_trace()
		ori_v = self.proj(v.permute(0,2,1)).permute(0,2,1) # [B, learnable_modal_token_num, D]
		q = self.norm1(q)
		k = self.norm1(k)
		# v = self.norm1(v)
		patch_H = patch_W = int(math.sqrt(self.patch_token_num))

		att_hid2mtk = torch.bmm(q, k.permute(0,2,1)) # [BT, a/v_learn_token_num, 最后 stage36] 
		att_hid2mtk = F.softmax(att_hid2mtk, dim=-1)
		attn_out = torch.bmm(att_hid2mtk, v) # [BT,  a/v_learn_token_num, D]

		out = attn_out + ori_v
		out = self.norm2(out) # [B, learnable_num_tokens, D] 
		return out


class DistillNet(nn.Module):
	def __init__(self, dim, patch_token_num, learnable_modal_token_num, blk_num=4, num_heads=8):
		super().__init__()
		# blk = TransformerBlock(dim, patch_token_num, learnable_modal_token_num, num_heads)
		blk = SimplerTransformerBlock(dim, patch_token_num, learnable_modal_token_num, num_heads)
		distill_layers = []
		for i in range(blk_num):
			distill_layers += [copy.deepcopy(blk)]
		self.distill_net = nn.Sequential(*distill_layers)
	
	def forward(self, q, k, v):
		for i in range(len(self.distill_net)):
			q = self.distill_net[i](q, k, v)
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


class RNNEncoder(nn.Module):
	def __init__(self, audio_dim, video_dim, d_model, num_layers):
		super(RNNEncoder, self).__init__()

		self.d_model = d_model
		self.audio_rnn = nn.LSTM(audio_dim, int(d_model / 2), num_layers=num_layers, batch_first=True,
									bidirectional=True, dropout=0.2)
		self.visual_rnn = nn.LSTM(video_dim, d_model, num_layers=num_layers, batch_first=True, bidirectional=True,
									dropout=0.2)

	def forward(self, audio_feature, visual_feature):
		audio_output, _ = self.audio_rnn(audio_feature)
		video_output, _ = self.visual_rnn(visual_feature)
		return audio_output, video_output

	
	
class CrossModalRelationAttModule(nn.Module):
	def __init__(self, input_dim, d_model, feedforward_dim):
		super(CrossModalRelationAttModule, self).__init__()

		self.decoder_layer = DecoderLayer(d_model=d_model, nhead=4, dim_feedforward=feedforward_dim)
		self.decoder = Decoder(self.decoder_layer, num_layers=1)

		self.affine_matrix = nn.Linear(input_dim, d_model)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, query_feature, memory_feature):
		query_feature = self.affine_matrix(query_feature)
		output = self.decoder(query_feature, memory_feature)

		return output
	
	
	
class InternalTemporalRelationModule(nn.Module):
	def __init__(self, input_dim, d_model, feedforward_dim):
		super(InternalTemporalRelationModule, self).__init__()
		self.encoder_layer = EncoderLayer(d_model=d_model, nhead=4, dim_feedforward=feedforward_dim)
		self.encoder = Encoder(self.encoder_layer, num_layers=2)

		self.affine_matrix = nn.Linear(input_dim, d_model)
		self.relu = nn.ReLU(inplace=True)
		# add relu here?

	def forward(self, feature):
		# feature: [seq_len, batch, dim]
		feature = self.affine_matrix(feature)
		feature = self.encoder(feature)

		return feature
	
	
class TemporalAttention(nn.Module):
	def __init__(self):
		super(TemporalAttention, self).__init__()
		self.gamma = 0.05
		self.video_input_dim = 256
		self.audio_input_dim = 128

		self.video_fc_dim = 256
		self.audio_fc_dim = 128
		self.d_model = 256

		self.v_fc = nn.ModuleList([nn.Linear(self.video_input_dim, self.video_fc_dim) for i in range(4)])
		
		self.relu = nn.ReLU()
		self.dropout = nn.Dropout(0.2)
		self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
		self.video_encoder = nn.ModuleList([InternalTemporalRelationModule(input_dim=512, d_model=self.d_model, feedforward_dim=1024) for i in range(4)])
		self.video_decoder = nn.ModuleList([CrossModalRelationAttModule(input_dim=512, d_model=self.d_model, feedforward_dim=1024) for i in range(4)]) 
		self.audio_encoder = nn.ModuleList([InternalTemporalRelationModule(input_dim=self.d_model, d_model=self.d_model, feedforward_dim=1024) for i in range(4)])
		self.audio_decoder = nn.ModuleList([CrossModalRelationAttModule(input_dim=self.d_model, d_model=self.d_model, feedforward_dim=1024) for i in range(4)])
		self.audio_visual_rnn_layer = nn.ModuleList([RNNEncoder(audio_dim=self.audio_input_dim, video_dim=self.video_input_dim, d_model=self.d_model, num_layers=1) for i in range(4)])

		self.audio_gated = nn.ModuleList([nn.Sequential(
						nn.Linear(self.d_model, 1),
						nn.Sigmoid()
					) for i in range(4)])
		self.video_gated = nn.ModuleList([nn.Sequential(
						nn.Linear(self.d_model, 1),
						nn.Sigmoid()
					) for i in range(4)])
		
	def forward(self, visual_feature_list, audio_feature):
		# shape for pvt-v2-b5
		# BF x 256 x 56 x 56
		# BF x 256 x 28 x 28
		# BF x 256 x 14 x 14
		# BF x 256 x  7 x  7
		# set_trace()

		bs = audio_feature.size(0)
		x1, x2, x3, x4 = visual_feature_list
		x1_ = self.avgpool(x1)
		x1_ = x1_.squeeze()
		x2_ = self.avgpool(x2)
		x2_ = x2_.squeeze()
		x3_ = self.avgpool(x3)
		x3_ = x3_.squeeze()
		x4_ = self.avgpool(x4)
		x4_ = x4_.squeeze()
		
		x1_ = x1_.view(bs, 5, -1)
		x2_ = x2_.view(bs, 5, -1)
		x3_ = x3_.view(bs, 5, -1)
		x4_ = x4_.view(bs, 5, -1)

		# optional, we add a FC here to make the model adaptive to different visual features (e.g., VGG ,ResNet)
		audio_rnn_input = audio_feature
		audio_feature = audio_feature.view(-1, audio_feature.size(-1))
		x1_, x2_, x3_, x4_ = [self.v_fc[i](x) for i, x in enumerate([x1_, x2_, x3_, x4_])]
		x1_, x2_, x3_, x4_ = [self.dropout(self.relu(x)) for x in [x1_, x2_, x3_, x4_]]
		# set_trace()
		
		visual_rnn_input = [x1_, x2_, x3_, x4_]

		audio_rnn_output1, visual_rnn_output1 = self.audio_visual_rnn_layer[0](audio_rnn_input, visual_rnn_input[0])
		audio_rnn_output2, visual_rnn_output2 = self.audio_visual_rnn_layer[1](audio_rnn_input, visual_rnn_input[1])
		audio_rnn_output3, visual_rnn_output3 = self.audio_visual_rnn_layer[2](audio_rnn_input, visual_rnn_input[2])
		audio_rnn_output4, visual_rnn_output4 = self.audio_visual_rnn_layer[3](audio_rnn_input, visual_rnn_input[3])
		
		audio_encoder_input1 = audio_rnn_output1.transpose(1, 0).contiguous()  # [5, B, 256]
		audio_encoder_input2 = audio_rnn_output2.transpose(1, 0).contiguous()  # [5, B, 256]
		audio_encoder_input3 = audio_rnn_output3.transpose(1, 0).contiguous()  # [5, B, 256]
		audio_encoder_input4 = audio_rnn_output4.transpose(1, 0).contiguous()  # [5, B, 256]
		
		visual_encoder_input1 = visual_rnn_output1.transpose(1, 0).contiguous()  # [5, B, 512]
		visual_encoder_input2 = visual_rnn_output2.transpose(1, 0).contiguous()  # [5, B, 512]
		visual_encoder_input3 = visual_rnn_output3.transpose(1, 0).contiguous()  # [5, B, 512]
		visual_encoder_input4 = visual_rnn_output4.transpose(1, 0).contiguous()  # [5, B, 512]

		# audio query
		video_key_value_feature1 = self.video_encoder[0](visual_encoder_input1)
		video_key_value_feature2 = self.video_encoder[1](visual_encoder_input2)
		video_key_value_feature3 = self.video_encoder[2](visual_encoder_input3)
		video_key_value_feature4 = self.video_encoder[3](visual_encoder_input4)
		
		audio_query_output1 = self.audio_decoder[0](audio_encoder_input1, video_key_value_feature1)
		audio_query_output2 = self.audio_decoder[1](audio_encoder_input2, video_key_value_feature2)
		audio_query_output3 = self.audio_decoder[2](audio_encoder_input3, video_key_value_feature3)
		audio_query_output4 = self.audio_decoder[3](audio_encoder_input4, video_key_value_feature4)
		
		# video query
		audio_key_value_feature1 = self.audio_encoder[0](audio_encoder_input1)
		audio_key_value_feature2 = self.audio_encoder[1](audio_encoder_input2)
		audio_key_value_feature3 = self.audio_encoder[2](audio_encoder_input3)
		audio_key_value_feature4 = self.audio_encoder[3](audio_encoder_input4)
		
		video_query_output1 = self.video_decoder[0](visual_encoder_input1, audio_key_value_feature1)
		video_query_output2 = self.video_decoder[1](visual_encoder_input2, audio_key_value_feature2)
		video_query_output3 = self.video_decoder[2](visual_encoder_input3, audio_key_value_feature3)
		video_query_output4 = self.video_decoder[3](visual_encoder_input4, audio_key_value_feature4)

		audio_gate1 = self.audio_gated[0](audio_key_value_feature1) # [5, B, 1]
		audio_gate2 = self.audio_gated[1](audio_key_value_feature2)
		audio_gate3 = self.audio_gated[2](audio_key_value_feature3)
		audio_gate4 = self.audio_gated[3](audio_key_value_feature4)
		
		video_gate1 = self.video_gated[0](video_key_value_feature1) # [5, B, 1]
		video_gate2 = self.video_gated[1](video_key_value_feature2)
		video_gate3 = self.video_gated[2](video_key_value_feature3)
		video_gate4 = self.video_gated[3](video_key_value_feature4)

		audio_gate1 = audio_gate1.transpose(1, 0)
		audio_gate1 = audio_gate1.reshape(bs*5, 1, 1, 1)
		audio_gate2 = audio_gate2.transpose(1, 0)
		audio_gate2 = audio_gate2.reshape(bs*5, 1, 1, 1)
		audio_gate3 = audio_gate3.transpose(1, 0)
		audio_gate3 = audio_gate3.reshape(bs*5, 1, 1, 1)
		audio_gate4 = audio_gate4.transpose(1, 0)
		audio_gate4 = audio_gate4.reshape(bs*5, 1, 1, 1)

		video_gate1 = video_gate1.transpose(1, 0)
		video_gate1 = video_gate1.reshape(bs*5, 1)
		video_gate2 = video_gate2.transpose(1, 0)
		video_gate2 = video_gate2.reshape(bs*5, 1)
		video_gate3 = video_gate3.transpose(1, 0)
		video_gate3 = video_gate3.reshape(bs*5, 1)
		video_gate4 = video_gate4.transpose(1, 0)
		video_gate4 = video_gate4.reshape(bs*5, 1)
		
		x1 = x1 + audio_gate1 * x1 * self.gamma
		x2 = x2 + audio_gate2 * x2 * self.gamma
		x3 = x3 + audio_gate3 * x3 * self.gamma
		x4 = x4 + audio_gate4 * x4 * self.gamma
		
		video_gate = (video_gate1 + video_gate2 + video_gate3 + video_gate4) / 4
		audio_feature = audio_feature + video_gate * audio_feature * self.gamma
		
		return [x1, x2, x3, x4], audio_feature
	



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

		self.temporal_attn = TemporalAttention() 

		# self.x1_linear = nn.Linear(192,64)
		# self.x2_linear = nn.Linear(384,128)
		# self.x3_linear = nn.Linear(768,320)
		# self.x4_linear = nn.Linear(1536,512)

		self.x1_linear = nn.Linear(192,256)
		self.x2_linear = nn.Linear(384,256)
		self.x3_linear = nn.Linear(768,256)
		self.x4_linear = nn.Linear(1536,256)

		self.audio_linear = nn.Linear(self.opt.swin_aligned_av_embed_dim,128)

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


		# self.encoder_backbone = pvt_v2_b5() #!

		self.swin = timm.create_model('swinv2_large_window12_192_22k', pretrained=True)
		# self.swin = timm.create_model('swinv2_large_window12to16_192to256_22kft1k', pretrained=True)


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
		self.hidden_list = hidden_list # visual 4 个 stage 的维度[192, 384, 768, 1536]

		a_hidden_list = []
		for idx_layer, my_blk in enumerate(self.htsat.layers):
			audio_patch_num = self.audio_patch_num_init // (4 ** idx_layer)
			self.audio_patch_num_list.append(audio_patch_num)
			hidden_d_size = my_blk.blocks[0].norm1.normalized_shape[0]
			a_hidden_list.append(hidden_d_size)
		self.a_hidden_list = a_hidden_list #  audio 4 个 stage 的维度[96, 192, 384, 768]

		for i in range(len(hidden_list)-1): # 前3 stage
			proj_v_tmp = nn.Linear(hidden_list[-1], hidden_list[i], bias=False)
			# proj_v_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
			self.proj_align_v_list.append(proj_v_tmp)
		self.proj_align_a2v_list = nn.ModuleList([])
		a_learn_token_num = self.opt.audio_token_num
		for i in range(len(a_hidden_list)): # 前4 stage
			proj_a_tmp = nn.Linear(a_hidden_list[i], self.align_av_embed_dim, bias=False)
			# proj_v_tmp = nn.Linear(hidden_d_size, self.align_av_embed_dim, bias=False)
			self.proj_align_a_list.append(proj_a_tmp)
			self.proj_align_a2v_list.append(nn.Linear(self.align_av_embed_dim, hidden_list[i], bias=False))
			
			self.a_learn_token_num_list.append(a_learn_token_num)

			audio_token_tmp = nn.Parameter(torch.randn(a_learn_token_num, a_hidden_list[i]).cuda())
			nn.init.xavier_uniform_(audio_token_tmp)
			self.audio_tokens_list.append(audio_token_tmp)
			# self.proj_align_v_list.append(proj_v_tmp)
		v_learn_token_num = self.opt.visual_token_num #! v3
		self.v_learn_token_num_list.append(v_learn_token_num)
		visual_token_tmp = nn.Parameter(torch.randn(v_learn_token_num, hidden_list[-1]).cuda())
		nn.init.xavier_uniform_(visual_token_tmp)
		self.visual_tokens_list.append(visual_token_tmp)

		self.audio_distill_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(dim=a_hidden_list[i], patch_token_num=self.audio_patch_num_list[i], learnable_modal_token_num=self.a_learn_token_num_list[i], blk_num=self.opt.a_distill_layer_num, num_heads=self.opt.side_attn_head_num)
		for i in range(len(self.audio_tokens_list))])
		self.vis_distill_adapter_blocks_p1 = nn.ModuleList([
			DistillNet(dim=hidden_list[-1], patch_token_num=self.visual_patch_num_list[-1], learnable_modal_token_num=self.v_learn_token_num_list[i], blk_num=self.opt.v_distill_layer_num, num_heads=self.opt.side_attn_head_num)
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

		# if self.training: #!
		# 	self.initialize_pvt_weights()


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

	def forward(self, x, audio_feature=None,  mixup_lambda=None, is_training=False):
		# ---------> yb:add
		# set_trace()
		B, frame, C, H, W = x.shape
		x = x.view(B*frame, C, H, W)
		audio = audio_feature
		audio = audio.view(audio.size(0)*audio.size(1), -1)
		# waveform = audio

		x = F.interpolate(x, mode='bicubic',size=[192,192])
		f_v = self.swin.patch_embed(x) # [bt, 2304, 192]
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
		# f_v_main_list: [bt, 2304, 192] x (2); [bt, 576, 384] x (2); \
		# [bt, 144, 768] x (18), [bt, 36, 1536] x (2)
		#! prepare task-specific tokens, audio tokens
		audio_token_list, visual_token_list = [], []
		for i in range(len(self.audio_tokens_list)): #  4
			audio_token_list.append(repeat(self.audio_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		for i in range(len(self.visual_tokens_list)): #  1
			visual_token_list.append(repeat(self.visual_tokens_list[i], 'len dim -> bt len dim', bt=f_a.shape[0])) # (b*t, ada_audio_token_num, dim?)
		#! side branch
		idx_layer = 0
		f_a_side_list = []
		for idx_layer in range(len(self.audio_tokens_list)): # 4
			side_a_token = audio_token_list[idx_layer] # (b*t, ada_audio_token_num, D_i)
			f_a_side = self.audio_distill_adapter_blocks_p1[idx_layer](side_a_token, f_a_main_list[idx_layer], f_a_main_list[idx_layer]) # [bt, learnable_num_token, D^a_3]
			align_f_a_side = self.proj_align_a_list[idx_layer](f_a_side) # [bt,learnable_num_token, D]
			f_a_side_list.append(align_f_a_side.unsqueeze(1)) # [bt, 1, learnable_num_token, D]
		
		avg_f_a_side = torch.cat(f_a_side_list, dim=1).mean(2).mean(1) # [bt, D], averaged audio feature
		f_a_side_tmp = torch.cat(f_a_side_list, dim=1).mean(1) # [bt, learnable_num_token, D]
		
		f_a_side_list = []
		for i in range(len(self.audio_tokens_list)):
			f_a_side_list.append( self.proj_align_a2v_list[i](f_a_side_tmp) )# [bt,learnable_num_token, D_0/1/2/3]
		for idx_layer in range(len(self.visual_tokens_list)): #  1
			side_v_token = visual_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
			f_v_side = self.vis_distill_adapter_blocks_p1[-1](side_v_token, f_v_main_list[-1], f_v_main_list[-1]) # [bt, learnable_num_token, D^v_3]
		
		f_v_side_list = []
		for idx_layer in range(len(self.hidden_list)):
			if idx_layer < 3:
				align_f_v_side = self.proj_align_v_list[idx_layer](f_v_side) # [bt, learn_v_num, D_0/1/2]
			else:
				align_f_v_side = f_v_side
			f_v_side_list.append(align_f_v_side)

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

		conv1_feat = x1    # BF x 256 x 56 x 56
		conv2_feat = x2    # BF x 256 x 28 x 28
		conv3_feat = x3    # BF x 256 x 14 x 14
		conv4_feat = x4    # BF x 256 x  7 x  7
		feature_map_list, audio_feature = self.temporal_attn([x1, x2, x3, x4], audio_feature)
		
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


	def initialize_pvt_weights(self,):
		pvt_model_dict = self.encoder_backbone.state_dict()
		pretrained_state_dicts = torch.load(self.cfg.TRAIN.PRETRAINED_PVTV2_PATH)
		# for k, v in pretrained_state_dicts['model'].items():
		#     if k in pvt_model_dict.keys():
		#         print(k, v.requires_grad)
		state_dict = {k : v for k, v in pretrained_state_dicts.items() if k in pvt_model_dict.keys()}
		pvt_model_dict.update(state_dict)
		self.encoder_backbone.load_state_dict(pvt_model_dict)
		print(f'==> Load pvt-v2-b5 parameters pretrained on ImageNet from {self.cfg.TRAIN.PRETRAINED_PVTV2_PATH}')
		# pdb.set_trace()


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