# v3改， v3:不用对比 loss？要把main branch的 linear 改成 adaptive pooling，
# v4: 添加 nega 的对比 loss，保留了空间信息，可以做对比了 #! 还可以把 psp 拿到做 grounding 之后
import torch
# import torchvision
import torchvision.models as models
import torch.nn as nn
import torch.nn.functional as F

import math
import numpy as np
from visual_net import resnet18

from htsat import HTSAT_Swin_Transformer
import esc_config as esc_config
from utils import do_mixup, get_mix_lambda, do_mixup_label


from ipdb import set_trace
import timm
from einops import rearrange, repeat

class VisualAdapter(nn.Module):
	"""Conventional Adapter layer, in which the weights of up and down sampler modules
	are parameters and are optimized."""

	def __init__(self, input_dim, output_dim, adapter_kind, dim_list=None, layer_idx=0, reduction_factor=16, opt=None ,use_bn=True, use_gate=True):
		super().__init__()
		self.adapter_kind = adapter_kind
		self.use_bn = use_bn
		self.is_multimodal = opt.is_multimodal
		self.opt = opt

		if use_gate:
			self.gate = nn.Parameter(torch.zeros(1))
		else:
			self.gate = None

		if adapter_kind == "bottleneck" and self.is_multimodal:
			self.down_sample_size = input_dim // reduction_factor


			self.my_tokens = nn.Parameter(torch.zeros((self.opt.num_tokens, input_dim)))
			self.gate_av = nn.Parameter(torch.zeros(1))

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

		elif adapter_kind == "bottleneck":
			self.down_sample_size = input_dim // reduction_factor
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

		elif adapter_kind == "basic":
			self.activation = nn.ReLU(inplace=True)
			self.conv = nn.Linear(input_dim, output_dim, bias=False)

			if use_bn:
				self.bn = nn.BatchNorm1d(output_dim)

		else:
			raise NotImplementedError

	def forward(self, x, vis_token=None):
		if self.adapter_kind == "bottleneck" and self.is_multimodal:
			
			

			### -------> high dim att
			rep_token = repeat(self.my_tokens, 't d -> b t d', b=x.size(0))


			att_v2tk = torch.bmm(rep_token, vis_token.squeeze(-1))

			att_v2tk = F.softmax(att_v2tk, dim=-1)
			rep_token_res = torch.bmm(att_v2tk, vis_token.squeeze(-1).permute(0,2,1))

			rep_token = rep_token + rep_token_res
			

			att_tk2x = torch.bmm(x.squeeze(-1).permute(0,2,1), rep_token.permute(0,2,1))

			att_tk2x = F.softmax(att_tk2x, dim=-1)
			x_res = torch.bmm(att_tk2x, rep_token).permute(0,2,1).unsqueeze(-1)



			x = x + self.gate_av*x_res.contiguous()

			### <----------
			if self.opt.is_before_layernorm:
				x = self.ln_before(x.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)

			z = self.down_sampler(x)
		
			## <----

			if self.use_bn:
				z = self.bn1(z)

			z = self.activation(z)
			output = self.up_sampler(z)
			if self.use_bn:
				output = self.bn2(output)
	
		elif self.adapter_kind == "bottleneck":
			
			if self.opt.is_before_layernorm:
				x = self.ln_before(x.squeeze(-1).permute(0,2,1)).permute(0,2,1).unsqueeze(-1)
	
			z = self.down_sampler(x)

			if self.use_bn:
				z = self.bn1(z)

			z = self.activation(z)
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

		if self.gate is not None:
			output = self.gate * output



	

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
		self.patch_token_num = patch_token_num
		learn_h = learn_w = int(math.sqrt(learnable_modal_token_num))
		self.proj = nn.AdaptiveAvgPool2d((learn_h, learn_w))
		
	def forward(self, q, k, v):
		# q: [learnable_num_tokens, B, D], learnable audio/visual token
		# k,v: [L, B, D] - L是序列长度, patch token
		q = self.norm1(q)
		k = self.norm1(k)
		v = self.norm1(v)
		patch_H = patch_W = int(math.sqrt(self.patch_token_num))

		attn_out, _ = self.attn(q, k, v) # [learnable_num_tokens, B, D]
		out = attn_out
		
		out = self.norm2(out) # [learnable_num_tokens, B, D] 
		return out
	


def batch_organize(out_match_posi, out_match_nega):
	# audio B 512
	# posi B 512
	# nega B 512

	out_match = torch.zeros(out_match_posi.shape[0] * 2, out_match_posi.shape[1])
	batch_labels = torch.zeros(out_match_posi.shape[0] * 2)
	for i in range(out_match_posi.shape[0]):
		out_match[i * 2, :] = out_match_posi[i, :]
		out_match[i * 2 + 1, :] = out_match_nega[i, :]
		batch_labels[i * 2] = 1
		batch_labels[i * 2 + 1] = 0
	
	return out_match, batch_labels

# Question
class QstEncoder(nn.Module):

	def __init__(self, qst_vocab_size, word_embed_size, embed_size, num_layers, hidden_size):

		super(QstEncoder, self).__init__()
		self.word2vec = nn.Embedding(qst_vocab_size, word_embed_size)
		self.tanh = nn.Tanh()
		self.lstm = nn.LSTM(word_embed_size, hidden_size, num_layers)
		self.fc = nn.Linear(2*num_layers*hidden_size, embed_size)     # 2 for hidden and cell states

	def forward(self, question):

		qst_vec = self.word2vec(question)                             # [batch_size, max_qst_length=30, word_embed_size=300]
		qst_vec = self.tanh(qst_vec)
		qst_vec = qst_vec.transpose(0, 1)                             # [max_qst_length=30, batch_size, word_embed_size=300]
		self.lstm.flatten_parameters()
		_, (hidden, cell) = self.lstm(qst_vec)                        # [num_layers=2, batch_size, hidden_size=512]
		qst_feature = torch.cat((hidden, cell), 2)                    # [num_layers=2, batch_size, 2*hidden_size=1024]
		qst_feature = qst_feature.transpose(0, 1)                     # [batch_size, num_layers=2, 2*hidden_size=1024]
		qst_feature = qst_feature.reshape(qst_feature.size()[0], -1)  # [batch_size, 2*num_layers*hidden_size=2048]
		qst_feature = self.tanh(qst_feature)
		qst_feature = self.fc(qst_feature)                            # [batch_size, embed_size]

		return qst_feature


class AVQA_Fusion_Net(nn.Module):

	def __init__(self, opt):
		super(AVQA_Fusion_Net, self).__init__()

		self.opt = opt

		# for features
		self.fc_a1 = nn.Linear(128, 512)
		self.fc_a2 = nn.Linear(512,512)

		self.fc_a1_pure = nn.Linear(128, 512)
		self.fc_a2_pure = nn.Linear(512,512)
		# self.visual_net = resnet18(pretrained=True)

		self.fc_v = nn.Linear(2048, 512)
		# self.fc_v = nn.Linear(1536, 512)
		self.fc_st = nn.Linear(512, 512)
		self.fc_fusion = nn.Linear(1024, 512)
		self.fc = nn.Linear(1024, 512)
		self.fc_aq = nn.Linear(512, 512)
		self.fc_vq = nn.Linear(512, 512)

		self.linear11 = nn.Linear(512, 512)
		self.dropout1 = nn.Dropout(0.1)
		self.linear12 = nn.Linear(512, 512)

		self.linear21 = nn.Linear(512, 512)
		self.dropout2 = nn.Dropout(0.1)
		self.linear22 = nn.Linear(512, 512)
		self.norm1 = nn.LayerNorm(512)
		self.norm2 = nn.LayerNorm(512)
		self.dropout3 = nn.Dropout(0.1)
		self.dropout4 = nn.Dropout(0.1)
		self.norm3 = nn.LayerNorm(512)

		self.attn_a = nn.MultiheadAttention(512, 4, dropout=0.1)
		self.attn_v = nn.MultiheadAttention(512, 4, dropout=0.1)

		# question
		self.question_encoder = QstEncoder(93, 512, 512, 1, 512)

		self.tanh = nn.Tanh()
		self.dropout = nn.Dropout(0.5)
		self.fc_ans = nn.Linear(512, 42)

		self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
		self.fc_gl=nn.Linear(1024,512)

		# combine
		self.fc1 = nn.Linear(1024, 512)
		self.relu1 = nn.ReLU()
		self.fc2 = nn.Linear(512, 256)
		self.relu2 = nn.ReLU()
		self.fc3 = nn.Linear(256, 128)
		self.relu3 = nn.ReLU()
		self.fc4 = nn.Linear(128, 2)
		self.relu4 = nn.ReLU()

		self.yb_fc_v = nn.Linear(1536, 512)
		# self.yb_fc_a = nn.Linear(1536, 512)
		self.yb_fc_a = nn.Linear(768, 512)

		# self.new_fc_a = nn.Linear(self.opt.swin_aligned_av_embed_dim, 1536)

		# self.resnet = timm.create_model('resnet18', pretrained=True)
		self.swin = timm.create_model('swinv2_large_window12_192_22k', pretrained=True)
	
		esc_config.dataset_path = "your processed audioset folder"
		esc_config.dataset_type = "audioset"
		esc_config.balanced_data = True
		esc_config.loss_type = "clip_bce"
		esc_config.sample_rate = 32000
		esc_config.hop_size = 320 
		esc_config.classes_num = 527
		# esc_config.checkpoint_path = os.path.join(opt.root_path, "DG-SCT/checkpoints/AudioSet/")
		esc_config.checkpoint_path = "/home/pretrained_models/HTSAT/checkpoints/AudioSet/HTSAT_AudioSet_Saved_1.ckpt"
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

		### ------------> for swin 
		hidden_list = []
		down_in_dim = []
		down_out_dim = []
		# 可学习的tokens
		self.audio_tokens_list = nn.ParameterList([])
		self.visual_tokens_list = nn.ParameterList([])
		self.proj_align_a_list = nn.ModuleList([])
		self.proj_align_v_list = nn.ModuleList([])
		self.weight_a_list = nn.ModuleList([])
		self.weight_v_list = nn.ModuleList([])
		self.align_av_embed_dim = self.opt.swin_aligned_av_embed_dim #! may be a hyperparameter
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
			v_learn_token_num = self.opt.visual_token_num #! v3
			self.v_learn_token_num_list.append(v_learn_token_num)
			visual_token_tmp = nn.Parameter(torch.randn(v_learn_token_num, hidden_d_size).cuda())
			nn.init.xavier_uniform_(visual_token_tmp)
			self.visual_tokens_list.append(visual_token_tmp)

		self.hidden_list = hidden_list # visual 4 个 stage 的维度[192, 384, 768, 1536]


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
		self.a_hidden_list = a_hidden_list #  audio 4 个 stage 的维度[96, 192, 384, 768]

		#! may be shared?
		for i in range(len(hidden_list)): 
			proj_v_tmp = nn.Linear(hidden_list[i], self.align_av_embed_dim, bias=False)
			self.proj_align_v_list.append(proj_v_tmp)
		for i in range(len(a_hidden_list)):
			proj_a_tmp = nn.Linear(a_hidden_list[i], self.align_av_embed_dim, bias=False)
			self.proj_align_a_list.append(proj_a_tmp)


		# 每个 stage swin 的输出distill 到 learnable tokens
		self.audio_adapter_blocks_p1 = nn.ModuleList([
			TransformerBlock(dim=a_hidden_list[i], patch_token_num=self.audio_patch_num_list[i], learnable_modal_token_num=self.opt.audio_token_num, num_heads=self.opt.side_attn_head_num)
		for i in range(len(a_hidden_list))])
		self.vis_adapter_blocks_p1 = nn.ModuleList([
			TransformerBlock(dim=hidden_list[i], patch_token_num=self.visual_patch_num_list[i], learnable_modal_token_num=self.opt.visual_token_num, num_heads=self.opt.side_attn_head_num)
		for i in range(len(hidden_list))])

		self.learn_h = self.learn_w = int(math.sqrt(self.opt.visual_token_num))
		self.ada_pool = nn.AdaptiveAvgPool2d((self.learn_h, self.learn_w))
		

	def forward(self, audio, visual_posi, visual_nega, question, mixup_lambda):
		'''
			input question shape:    [B, T]
			input audio shape:       [B, T, C]
			input visual_posi shape: [B, T, C, H, W]
			input visual_nega shape: [B, T, C, H, W]
		'''
		bs,t,c,h,w = visual_posi.shape


		audio = audio.view(audio.size(0) * audio.size(1), -1)
		waveform = audio
		bs = visual_posi.size(0)

		visual_posi = rearrange(visual_posi, 'b t c w h -> (b t) c w h')
		f_v = self.swin.patch_embed(visual_posi)
		# f_v_neg = self.swin.patch_embed(visual_nega)

		audio = self.htsat.spectrogram_extractor(audio)
		audio = self.htsat.logmel_extractor(audio)
		audio = audio.transpose(1, 3)
		audio = self.htsat.bn0(audio)
		audio = audio.transpose(1, 3)
		if self.htsat.training:
			audio = self.htsat.spec_augmenter(audio)
		# if self.htsat.training and mixup_lambda is not None:
		# 	audio = do_mixup(audio, mixup_lambda)

		if audio.shape[2] > self.htsat.freq_ratio * self.htsat.spec_size:
			audio = self.htsat.crop_wav(audio, crop_size=self.htsat.freq_ratio * self.htsat.spec_size)
			audio = self.htsat.reshape_wav2img(audio)
		else:  # this part is typically used, and most easy one
			audio = self.htsat.reshape_wav2img(audio)
		frames_num = audio.shape[2]
		f_a = self.htsat.patch_embed(audio)
		if self.htsat.ape:
			f_a = f_a + self.htsat.absolute_pos_embed
		f_a = self.htsat.pos_drop(f_a)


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

		# set_trace()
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
					
					# set_trace()
				if my_blk_a.downsample is not None:
					f_a = my_blk_a.downsample(f_a)

				idx_block += 1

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
			if idx_layer >= self.opt.a_start_tune_layers: 
				side_a_token = audio_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_a_side = self.audio_adapter_blocks_p1[idx_layer](side_a_token.permute(1,0,2), f_a_main_list[idx_layer].permute(1,0,2), f_a_main_list[idx_layer].permute(1,0,2)) # [learnable_num_token, bt, D]
				f_a_side = self.proj_align_a_list[idx_layer](f_a_side.permute(1,0,2).contiguous()) # [bt,learnable_num_token, D]
				f_a_side_list.append(f_a_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]
			# blk_id_in_net += len(my_blk.blocks)
		for idx_layer in range(len(self.visual_tokens_list)):
			if idx_layer >= self.opt.v_start_tune_layers: 
				side_v_token = visual_token_list[idx_layer] # (b*t, ada_audio_token_num, dim?)
				f_v_side = self.vis_adapter_blocks_p1[idx_layer](side_v_token.permute(1,0,2), f_v_main_list[idx_layer].permute(1,0,2), f_v_main_list[idx_layer].permute(1,0,2))
				f_v_side = self.proj_align_v_list[idx_layer](f_v_side.permute(1,0,2).contiguous()) # [bt,learnable_num_token, D]
				f_v_side_list.append(f_v_side.unsqueeze(1)) # [bt, 1, learnable_num_token, dim]
			# blk_id_in_net += len(my_blk.blocks)


		gate_f_a_side = torch.cat(f_a_side_list, dim=1).mean(1).mean(1).unsqueeze(1) # [bt, 1, dim]
		gate_f_v_side = torch.cat(f_v_side_list, dim=1).mean(1).mean(1).unsqueeze(1) # [bt, 1, dim]

		gate_f_a_side = gate_f_a_side + self.yb_fc_a(f_a_main_list[-1])
		gate_f_v_side = gate_f_v_side + self.yb_fc_v(f_v_main_list[-1]) # [bt, N, 512]

			
		
		with torch.no_grad():
			visual_nega = rearrange(visual_nega, 'b t c h w -> (b t) c h w')
			visual_nega = self.swin.forward_features(visual_nega)
		# ############## <----------
		visual_nega = self.yb_fc_v(visual_nega) # [bt, 36, 1536->512]
		visual_nega = rearrange(visual_nega, '(b t) (h w) c -> b t c h w', b=bs ,t=t, h=6 ,w=6)
		visual_posi = rearrange(gate_f_v_side, '(b t) (h w) c -> b t c h w', b=bs, t=t, h=6, w=6)
		# set_trace()

		### -------> yb: cvpr use
		# f_a = f_a.mean(dim=1) # [bt, 36, 512] -> [bt, 512]
		# audio = rearrange(f_a, '(b t) c -> b t c', b=bs ,t=t)
		### <-----
		f_a = gate_f_a_side.mean(dim=1) # [bt, dim]
		audio = rearrange(f_a, '(b t) c -> b t c', b=bs ,t=t)


		## question features
		qst_feature = self.question_encoder(question)
		xq = qst_feature.unsqueeze(0)

		## audio features  [2*B*T, 128]
		# audio_feat = F.relu(self.fc_a1(audio))
		audio_feat = F.relu(audio) # yb: for swin only
		audio_feat = self.fc_a2(audio_feat)  
		audio_feat_pure = audio_feat
		B, T, C = audio_feat.size()             # [B, T, C]
		audio_feat = audio_feat.view(B*T, C)    # [B*T, C]

		## visual posi [2*B*T, C, H, W]
		B, T, C, H, W = visual_posi.size()
		temp_visual = visual_posi.view(B*T, C, H, W)            # [B*T, C, H, W]
		v_feat = self.avgpool(temp_visual)                      # [B*T, C, 1, 1]
		visual_feat_before_grounding_posi = v_feat.squeeze()    # [B*T, C]

		(B, C, H, W) = temp_visual.size()
		v_feat = temp_visual.view(B, C, H * W)                      # [B*T, C, HxW]
		v_feat = v_feat.permute(0, 2, 1)                            # [BT, HxW, C]
		visual_feat_posi = nn.functional.normalize(v_feat, dim=2)   # [BT, HxW, C]

		# ## audio-visual grounding posi
		audio_feat_aa = audio_feat.unsqueeze(-1)                        # [B*T, C, 1]
		audio_feat_aa = nn.functional.normalize(audio_feat_aa, dim=1)   # [B*T, C, 1]
	   
		x2_va = torch.matmul(visual_feat_posi, audio_feat_aa).squeeze() # [B*T, HxW]

		x2_p = F.softmax(x2_va, dim=-1).unsqueeze(-2)                       # [B*T, 1, HxW]
		visual_feat_grd = torch.matmul(x2_p, visual_feat_posi)
		visual_feat_grd_after_grounding_posi = visual_feat_grd.squeeze()    # [B*T, C]   

		visual_gl = torch.cat((visual_feat_before_grounding_posi, visual_feat_grd_after_grounding_posi),dim=-1)
		visual_feat_grd = self.tanh(visual_gl)
		visual_feat_grd_posi = self.fc_gl(visual_feat_grd)              # [B*T, C]

		# visual_feat_grd_posi = rearrange(f_v, 'b t c -> (b t) c') # [B*T, C], after psp? no spatial attention 
		feat = torch.cat((audio_feat, visual_feat_grd_posi), dim=-1)    # [B*T, C*2], [B*T, 1024]

		feat = F.relu(self.fc1(feat))       # (1024, 512)
		feat = F.relu(self.fc2(feat))       # (512, 256)
		feat = F.relu(self.fc3(feat))       # (256, 128)
		out_match_posi = self.fc4(feat)     # (128, 2)

		###############################################################################################
		# visual nega
		B, T, C, H, W = visual_nega.size()
		temp_visual = visual_nega.view(B*T, C, H, W)
		v_feat = self.avgpool(temp_visual)
		visual_feat_before_grounding_nega = v_feat.squeeze() # [B*T, C]

		(B, C, H, W) = temp_visual.size()
		v_feat = temp_visual.view(B, C, H * W)  # [B*T, C, HxW]
		v_feat = v_feat.permute(0, 2, 1)        # [BT, HxW, C]
		visual_feat_nega = nn.functional.normalize(v_feat, dim=2)  # [BT, HxW, C]
		# set_trace()

		##### av grounding nega
		x2_va = torch.matmul(visual_feat_nega, audio_feat_aa).squeeze() #[BT, HW], audio_feat_aa: [BT, C, 1]
		x2_p = F.softmax(x2_va, dim=-1).unsqueeze(-2)                       # [B*T, 1, HxW]
		visual_feat_grd = torch.matmul(x2_p, visual_feat_nega)
		visual_feat_grd_after_grounding_nega = visual_feat_grd.squeeze()    # [B*T, C]   

		visual_gl=torch.cat((visual_feat_before_grounding_nega,visual_feat_grd_after_grounding_nega),dim=-1)
		visual_feat_grd=self.tanh(visual_gl)
		visual_feat_grd_nega=self.fc_gl(visual_feat_grd)    # [B*T, C]

		# combine a and v
		feat = torch.cat((audio_feat, visual_feat_grd_nega), dim=-1)   # [B*T, C*2], [B*T, 1024]

		feat = F.relu(self.fc1(feat))       # (1024, 512)
		feat = F.relu(self.fc2(feat))       # (512, 256)
		feat = F.relu(self.fc3(feat))       # (256, 128)
		out_match_nega = self.fc4(feat)     # (128, 2)

		###############################################################################################

		# out_match=None
		# match_label=None

		B = xq.shape[1]
		visual_feat_grd_be = visual_feat_grd_posi.view(B, -1, 512)   # [B, T, 512]
		visual_feat_grd = visual_feat_grd_be.permute(1,0,2) # [T, B, 512]
		
		## attention, question as query on visual_feat_grd
		visual_feat_att = self.attn_v(xq, visual_feat_grd, visual_feat_grd, attn_mask=None, key_padding_mask=None)[0].squeeze(0)
		src = self.linear12(self.dropout1(F.relu(self.linear11(visual_feat_att))))
		visual_feat_att = visual_feat_att + self.dropout2(src)
		visual_feat_att = self.norm1(visual_feat_att)
	
		# attention, question as query on audio
		# audio_feat_be = audio
		audio_feat_be = audio_feat_pure.view(B, -1, 512) # [B, T, C]
		audio_feat = audio_feat_be.permute(1, 0, 2) # [T, B, C]
		audio_feat_att = self.attn_a(xq, audio_feat, audio_feat, attn_mask=None,key_padding_mask=None)[0].squeeze(0)
		src = self.linear22(self.dropout3(F.relu(self.linear21(audio_feat_att))))
		audio_feat_att = audio_feat_att + self.dropout4(src)
		audio_feat_att = self.norm2(audio_feat_att)
		
		feat = torch.cat((audio_feat_att+audio_feat_be.mean(dim=-2).squeeze(), visual_feat_att+visual_feat_grd_be.mean(dim=-2).squeeze()), dim=-1)
		feat = self.tanh(feat)
		feat = self.fc_fusion(feat)

		## fusion with question
		combined_feature = torch.mul(feat, qst_feature)
		combined_feature = self.tanh(combined_feature)
		out_qa = self.fc_ans(combined_feature)              # [batch_size, ans_vocab_size]

		# set_trace()

		return out_qa, out_match_posi, out_match_nega
		# return out_qa, None, None
