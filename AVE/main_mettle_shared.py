from __future__ import print_function
import argparse
from base_options import BaseOptions
from gpuinfo import GPUInfo 
import os
import time
args = BaseOptions().parse()

mygpu = GPUInfo.get_info()[0]
gpu_source = {}

if 'N/A' in mygpu.keys():
	for info in mygpu['N/A']:
		if info in gpu_source.keys():
			gpu_source[info] +=1
		else:
			gpu_source[info] =1


import torch
import torch.nn as nn
import torch.optim as optim 
import torch.nn.functional as F
from torch.cuda.amp import autocast
import random
from dataloader import *

from nets.net_mettle_vit import MMIL_Net #! for modality-shared ViT-L-16
# from nets.net_mettle_swin import MMIL_Net #! for modality-shared Swin-V2-L 
from utils.eval_metrics import segment_level, event_level
import pandas as pd
from ipdb import set_trace
import wandb
from PIL import Image
from criterion import YBLoss,YBLoss2, InfoNCELoss, MaskInfoNCELoss
from torch.optim.lr_scheduler import StepLR
from einops import rearrange
import certifi
import sys
from torch.cuda import amp
from deepspeed.profiling.flops_profiler.profiler import FlopsProfiler

os.environ['REQUESTS_CA_BUNDLE'] = os.path.join(os.path.dirname(sys.argv[0]), certifi.where())

torch.cuda.empty_cache() 


torch.manual_seed(123)
np.random.seed(0)
random.seed(0)
torch.cuda.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


import warnings
warnings.filterwarnings("ignore", category=FutureWarning)




def train(args, model, train_loader, optimizer, criterion, epoch):
	model.train()
	nceloss = InfoNCELoss(τ=args.margin1)
	mseloss = torch.nn.MSELoss()
	ybloss = YBLoss()
	ybloss2 = YBLoss2()
	
	scaler = amp.GradScaler()
	rand_train_idx = 11
	
	runtimes = []
	MAX_TIME = 10
	for batch_idx, sample in enumerate(train_loader):
		
		audio_spec, gt = sample['audio_spec'].to('cuda'), sample['GT'].to('cuda') #[bs=2, 10, 192, 192], [2, 10, 29]
		image = sample['image'].to('cuda') # [2, 10, 3, 192, 192]

   		# set_trace()
		if 1 < batch_idx < MAX_TIME: 
			torch.cuda.synchronize()
			start_time = time.perf_counter()
   
		optimizer.zero_grad()
		output = model(audio_spec, image, rand_train_idx=rand_train_idx, stage='train')
		loss = criterion(output.squeeze(1),rearrange(gt, 'b t class -> (b t) class')) 
		loss.backward()
		if ((batch_idx + 1) % args.accum_itr == 0) or (batch_idx + 1 == len(train_loader)):
			optimizer.step()



		if batch_idx % 50 == 0:
			print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss_total: {:.6f}'.format(
				epoch, batch_idx * len(audio_spec), len(train_loader.dataset),
					   100. * batch_idx / len(train_loader), loss.item())) #

def eval(model, val_loader, args):

	model.eval()
	

	total_acc = 0
	total_num = 0

	for batch_idx, sample in enumerate(val_loader):
		
		audio_spec, gt= sample['audio_spec'].to('cuda'), sample['GT'].to('cuda')
		image = sample['image'].to('cuda')

		with torch.no_grad():
			output = model(audio_spec, image)

		total_acc += (output.squeeze(1).argmax(dim=-1) == rearrange(gt, 'b t class -> (b t) class').argmax(dim=-1)).sum()
		total_num += output.size(0)
	acc = total_acc/total_num

	print('val acc: %.2f'%(acc*100))
	return acc

def main():
	if not os.path.exists(args.model_save_dir):
		os.makedirs(args.model_save_dir)

	if args.wandb:
		wandb.init(config=args, project="ada_av",name=args.model_name)

	if args.model == 'MMIL_Net':
		model = MMIL_Net(args).to('cuda')
	else:
		raise ('not recognized')

	if args.mode == 'train':
		train_dataset = AVE_dataset(opt = args)
		val_dataset = AVE_dataset(opt = args, mode='test')
		train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory = True)
		val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory = True)

		param_group = []
		train_params = 0
		total_params = 0
		additional_params = 0
		for name, param in model.named_parameters():
			### ---> compute params
			tmp = 1
			for num in param.shape:
				tmp *= num
			if 'ViT' in name or 'swin' in name:
				param.requires_grad = False
				total_params += tmp
			elif 'adapter' in name:
				param.requires_grad = True
				train_params += tmp
				additional_params += tmp
				total_params += tmp
			elif 'mlp_class' in name:
				param.requires_grad = True
				train_params += tmp
				total_params += tmp
				additional_params += tmp
			else:
				param.requires_grad = True
				train_params += tmp
				total_params += tmp
				additional_params += tmp
		print('####### Trainable params: %0.4f  #######'%(train_params*100/total_params))
		print('####### Additional params: %0.4f  ######'%(additional_params*100/(total_params-additional_params)))
		print('####### Total params in M: %0.1f M  #######'%(total_params/1000000))

		optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
		scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_epoch, gamma=args.decay)
		criterion = nn.BCELoss()
		best_F = 0
		count = 0
		for epoch in range(1, args.epochs + 1):
			train(args, model, train_loader, optimizer, criterion, epoch=epoch)
			scheduler.step()
			F_event  = eval(model, val_loader, args)
			count +=1
			if  F_event >= best_F:
				count = 0
				best_F = F_event
				print('#################### save model #####################')
				torch.save(model.state_dict(), args.model_save_dir + args.checkpoint + ".pt")
				if args.wandb:
					wandb.log({"val-best": F_event})
			if count == args.early_stop:
				exit()
	elif args.mode == 'val':
		test_dataset = AVE_dataset(opt = args, mode='test')
		test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
		eval(model, test_loader, args)
	else:
		test_dataset = AVE_dataset(opt = args, mode='test')
		test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
		pretrained_path = "./models/VERSION.pt"
		model.load_state_dict(torch.load(pretrained_path))
		eval(model, test_loader, args)


if __name__ == '__main__':
	main()

