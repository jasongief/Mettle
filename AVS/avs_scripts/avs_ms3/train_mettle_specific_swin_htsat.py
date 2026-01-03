import os
import time
import random
import shutil
import torch
import numpy as np
import argparse

from gpuinfo import GPUInfo 
from base_options import BaseOptions
args = BaseOptions()

args.parser.add_argument('--masked_av_flag', action='store_true', default=False, help='additional sa/masked_va loss for five frames')
args.parser.add_argument("--masked_av_stages", default=[], nargs='+', type=int, help='compute sa/masked_va loss in which stages: [0, 1, 2, 3]')
args.parser.add_argument('--threshold_flag', action='store_true', default=False, help='whether thresholding the generated masks')
args.parser.add_argument('--norm_fea_flag', action='store_true', default=False, help='normalize audio-visual features')
args.parser.add_argument('--closer_flag', action='store_true', default=False, help='use closer loss for masked_va loss')
args.parser.add_argument('--euclidean_flag', action='store_true', default=False, help='use euclidean distance for masked_va loss')
args.parser.add_argument('--kl_flag', action='store_true', default=False, help='use kl loss for masked_va loss')

args = args.parse()

import logging

from config import cfg
from dataloader_htast import MS3Dataset
from loss import IouSemanticAwareLoss

from utils import pyutils
from utils.utility import logger, mask_iou, Eval_Fmeasure
from utils.system import setup_logging
from ipdb import set_trace

import certifi
import sys

import wandb

os.environ['REQUESTS_CA_BUNDLE'] = os.path.join(os.path.dirname(sys.argv[0]), certifi.where())



# class audio_extractor(torch.nn.Module):
# 	def __init__(self, cfg, device):
# 		super(audio_extractor, self).__init__()
# 		self.audio_backbone = vggish.VGGish(cfg, device)

# 	def forward(self, audio):
# 		audio_fea = self.audio_backbone(audio)
# 		return audio_fea


if __name__ == "__main__":
	# parser = argparse.ArgumentParser()    
	# args = parser.parse_args()
	if args.wandb:
		wandb.init(config=args, project="ada_av_segmentation", name=args.model_name)

	if (args.visual_backbone).lower() == "resnet":
		from model import ResNet_AVSModel as AVSModel
		print('==> Use ResNet50 as the visual backbone...')
	elif (args.visual_backbone).lower() == "pvt":
		from model import PVT_AVSModel as AVSModel
		print('==> Use pvt-v2 as the visual backbone...')
	elif (args.visual_backbone).lower() == "swin":
		from model import PVT_AVSModel_mettle_swinL_htsat as AVSModel
		print('==> Use swin-Large as the visual&audio backbone...')
	else:
		raise NotImplementedError("only support the resnet50 and pvt-v2")


	# Fix seed
	FixSeed = 123
	random.seed(FixSeed)
	np.random.seed(FixSeed)
	torch.manual_seed(FixSeed)
	torch.cuda.manual_seed(FixSeed)

	# Log directory
	if not os.path.exists(args.log_dir):
		os.makedirs(args.log_dir, exist_ok=True)
	# Logs
	prefix = args.session_name
	log_dir = os.path.join(args.log_dir, '{}'.format(time.strftime(prefix + '_%Y%m%d-%H%M%S')))
	args.log_dir = log_dir

	print('args.version_show\n')

	# Save scripts
	script_path = os.path.join(log_dir, 'scripts')
	if not os.path.exists(script_path):
		os.makedirs(script_path, exist_ok=True)

	scripts_to_save = ['run_mettle_specific_swin_htsat.sh', 'train_mettle_specific_swin_htsat.py', 'test.py', 'config.py', 'dataloader.py', './model', 'loss.py']
	for script in scripts_to_save:
		dst_path = os.path.join(script_path, script)
		try:
			if script == './model':
				if os.path.exists(dst_path):
					shutil.rmtree(dst_path)
				shutil.copytree(script, dst_path)
			else:
				shutil.copy(script, dst_path)
		except IOError:
			os.makedirs(os.path.dirname(dst_path), exist_ok=True)
			if script == './model':
				shutil.copytree(script, dst_path)
			else:
				shutil.copy(script, dst_path)


	# Checkpoints directory
	checkpoint_dir = os.path.join(log_dir, 'checkpoints')
	if not os.path.exists(checkpoint_dir):
		os.makedirs(checkpoint_dir, exist_ok=True)
	args.checkpoint_dir = checkpoint_dir

	# Set logger
	log_path = os.path.join(log_dir, 'log')
	if not os.path.exists(log_path):
		os.makedirs(log_path, exist_ok=True)

	setup_logging(filename=os.path.join(log_path, 'log.txt'))
	logger = logging.getLogger(__name__)
	logger.info('==> Config: {}'.format(cfg))
	logger.info('==> Arguments: {}'.format(args))
	logger.info('==> Experiment: {}'.format(args.session_name))

	# Model
	model = AVSModel.Pred_endecoder(channel=256, \
										opt=args, \
										config=cfg, \
										tpavi_stages=args.tpavi_stages, \
										tpavi_vv_flag=args.tpavi_vv_flag, \
										tpavi_va_flag=args.tpavi_va_flag)
	model = torch.nn.DataParallel(model).cuda()
	model.train()

	total_params = 0
	train_params = 0
	additional_params = 0
	for name, param in model.named_parameters():
		param.requires_grad = True
		### ---> compute params
		tmp = 1
		for num in param.shape:
			tmp *= num
		total_params += tmp
	
		if 'ViT'in name or 'swin' in name:
			param.requires_grad = False
		elif 'adapter' in name:
			additional_params += tmp
			train_params += tmp
		else:
			train_params += tmp
	print('####### Trainable params: %0.4f  #######'%(train_params*100/total_params))
	print('####### Additional params: %0.4f  ######'%(additional_params*100/(total_params-additional_params)))
	print('####### Total params in M: %0.1f M  #######'%(total_params/1000000))

	# Data
	train_dataset = MS3Dataset('train', args)
	train_dataloader = torch.utils.data.DataLoader(train_dataset,
														batch_size=args.train_batch_size,
														shuffle=True,
														num_workers=args.num_workers,
														pin_memory=True)
	max_step = (len(train_dataset) // args.train_batch_size) * args.max_epoches

	val_dataset = MS3Dataset('test', args)
	val_dataloader = torch.utils.data.DataLoader(val_dataset,
														batch_size=args.val_batch_size,
														shuffle=False,
														num_workers=args.num_workers,
														pin_memory=True)

	# Optimizer
	model_params = model.parameters()
	optimizer = torch.optim.Adam(model_params, args.lr)
	#! add
	scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_epoch, gamma=args.decay)


	avg_meter_total_loss = pyutils.AverageMeter('total_loss')
	avg_meter_consist_loss = pyutils.AverageMeter('consist_loss')
	avg_meter_iou_loss = pyutils.AverageMeter('iou_loss')
	avg_meter_sa_loss = pyutils.AverageMeter('sa_loss')
	avg_meter_miou = pyutils.AverageMeter('miou')
	avg_meter_F = pyutils.AverageMeter('F_score')

	# Train
	best_epoch = 0
	global_step = 0
	miou_list = []
	max_miou = 0
	fscore_list = []

	TIME_MAX = 10
	for epoch in range(args.max_epoches):

		runtimes = []
		for n_iter, batch_data in enumerate(train_dataloader):
			if 1 < n_iter < TIME_MAX: 
				torch.cuda.synchronize()
				start_time = time.perf_counter()

			# imgs, audio, mask = batch_data # [bs, 5, 3, 224, 224], [bs, 5, 1, 96, 64], [bs, 1, 1, 224, 224]
			# imgs, audio_spec, audio, mask, _ = batch_data
			imgs, _, mask, wave, _ = batch_data

			# audio_spec = audio_spec.cuda() # [4, 5, 192, 192]
			imgs = imgs.cuda() # [4, 5, 3, 224, 224]
			# audio = audio.cuda() #!
			mask = mask.cuda() # [4, 5, 1, 224, 224]
			B, frame, C, H, W = imgs.shape
			# imgs = imgs.view(B*frame, C, H, W)
			mask_num = 5
			# set_trace()
			mask = mask.view(B*mask_num, 1, H, W)

			# mixup_lambda = torch.from_numpy(get_mix_lambda(0.5, len(wave)*5)).to('cuda')
			mixup_lambda = None
			# audio = audio.view(-1, audio.shape[2], audio.shape[3], audio.shape[4]) # [B*T, 1, 96, 64] #!

			
			# with torch.no_grad():
			#     audio_feature = audio_backbone(audio) # [B*T, 128]
			# # # # ------> yb: add
			# audio_feature = audio_feature.view(B,5, audio_feature.size(-1))
			# B x time x 128
			# <------

			# output, visual_map_list, a_fea_list, consist_loss = model(imgs, audio_spec) # [bs*5, 1, 224, 224]
			output, visual_map_list, a_fea_list, consist_loss = model(imgs, wave, mixup_lambda=mixup_lambda, is_training=True) # [bs*5, 1, 224, 224]
			loss, loss_dict = IouSemanticAwareLoss(output, mask, \
										a_fea_list, visual_map_list, \
                                        sa_loss_flag=args.masked_av_flag, lambda_1=args.lambda_1, count_stages=args.masked_av_stages, \
                                        mask_pooling_type=args.mask_pooling_type, threshold=args.threshold_flag, norm_fea=args.norm_fea_flag, \
                                        closer_flag=args.closer_flag, euclidean_flag=args.euclidean_flag, kl_flag=args.kl_flag)


			avg_meter_total_loss.add({'total_loss': loss.item()})
			avg_meter_consist_loss.add({'consist_loss': consist_loss.item()})
			avg_meter_iou_loss.add({'iou_loss': loss_dict['iou_loss']})
			avg_meter_sa_loss.add({'sa_loss': loss_dict['sa_loss']})

			# if args.use_consist_less:
			# 	loss += args.consist_wei * consist_loss

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

			# if 1 < n_iter < TIME_MAX: 
			# 	torch.cuda.synchronize()
			# 	end_time = time.perf_counter()
			# 	runtimes.append(end_time - start_time)
			# 	print("==> [INFOR] runtime: ", np.mean(runtimes))

			global_step += 1
			if (global_step-1) % 50 == 0:
				# train_log = 'Iter:%5d/%5d, Total_Loss:%.4f, iou_loss:%.4f, consist_loss:%.4f, sa_loss:%.4f, lambda_1:%.4f, lr: %.6f'%(
				train_log = 'Iter:%5d/%5d, Total_Loss:%.4f, iou_loss:%.4f, sa_loss:%.4f, lambda_1:%.4f, lr: %.6f'%(
							global_step-1, 
							max_step, 
							avg_meter_total_loss.pop('total_loss'), 
							avg_meter_iou_loss.pop('iou_loss'), 
							# avg_meter_consist_loss.pop('consist_loss'), 
							avg_meter_sa_loss.pop('sa_loss'), 
							args.lambda_1, 
							optimizer.param_groups[0]['lr'])

	
				logger.info(train_log)

		#! add
		scheduler.step(epoch)

		# Validation:
		count = 0 
		model.eval()
		with torch.no_grad():
			for n_iter, batch_data in enumerate(val_dataloader):
				# imgs, audio, mask, _, _ = batch_data # [bs, 5, 3, 224, 224], [bs, 5, 1, 96, 64], [bs, 5, 1, 224, 224]
				# imgs, audio_spec, audio, mask,_,_ = batch_data
				# imgs, audio_spec, mask, _ = batch_data
				imgs, _, mask, wave, _ = batch_data
  
				# mixup_lambda = torch.from_numpy(get_mix_lambda(0.5, len(wave)*10)).to('cuda')
				mixup_lambda = None


				imgs = imgs.cuda()
				# audio = audio.cuda() #!
				mask = mask.cuda()
				B, frame, C, H, W = imgs.shape
				# imgs = imgs.view(B*frame, C, H, W)
				mask = mask.view(B*frame, H, W)
				# audio = audio.view(-1, audio.shape[2], audio.shape[3], audio.shape[4])
				# with torch.no_grad():
				#     audio_feature = audio_backbone(audio)

				# # ------> yb: add
				# audio_feature = audio_feature.view(B,5, audio_feature.size(-1))
				# # <------

				# output, _, _, _ = model(imgs, audio_spec) # [bs*5, 1, 224, 224]
				output, _, _, _ = model(imgs, wave, mixup_lambda=mixup_lambda, is_training=False) # [bs*5, 1, 224, 224]

				miou = mask_iou(output.squeeze(1), mask)
				avg_meter_miou.add({'miou': miou})
				F_score = Eval_Fmeasure(output.squeeze(1), mask, log_dir)
				avg_meter_F.add({'F_score': F_score})
		
			miou = (avg_meter_miou.pop('miou'))
			F_score = (avg_meter_F.pop('F_score'))
			count = count +1
			if miou > max_miou:
				model_save_path = os.path.join(checkpoint_dir, '%s_best.pth'%(args.session_name))
				torch.save(model.module.state_dict(), model_save_path)
				best_epoch = epoch
				logger.info('save best model to %s'%model_save_path)
				count = 0

				if args.wandb:
					wandb.log({"val-best": miou})
			if count == args.early_stop:
				exit()

			miou_list.append(miou)
			fscore_list.append(F_score)

			max_miou = max(miou_list)
			max_fscore = max(fscore_list)

			val_log = 'Epoch: {}, Miou: {}, fscore: {} maxMiou: {}'.format(epoch, miou, F_score, max_miou)
			# print(val_log)
			logger.info(val_log)
			logger.info('best val F_score {} at peoch: {}'.format(max_fscore, best_epoch))
		model.train()

	logger.info('best val Miou {} at peoch: {}'.format(max_miou, best_epoch))











