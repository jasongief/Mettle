from __future__ import print_function
import argparse
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from dataloader_htsat import *
from nets.net_mettle_specific_swin_htsat import AVVPNet 

from utils.eval_metrics import segment_level, event_level
import pandas as pd
from ipdb import set_trace
import time

from nets.utils import do_mixup, get_mix_lambda, do_mixup_label



def seed_everything(seed_value):
	np.random.seed(seed_value)
	torch.manual_seed(seed_value)
	torch.cuda.manual_seed(seed_value)
	torch.cuda.manual_seed_all(seed_value)


class LabelSmoothingLoss(nn.Module):
	def __init__(self, classes, smoothing=0.0, dim=-1):
		super(LabelSmoothingLoss, self).__init__()
		self.confidence = 1.0 - smoothing
		self.smoothing = smoothing
		self.cls = classes
		self.dim = dim

	def forward(self, pred, target):
		pred = pred.log_softmax(dim=self.dim)
		with torch.no_grad():
			# true_dist = pred.data.clone()
			true_dist = torch.zeros_like(pred)
			true_dist.fill_(self.smoothing / (self.cls - 1))
			true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
		return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))


def train(args, model, train_loader, optimizer, criterion, epoch):
	model.train()
	criterion2 = LabelSmoothingLoss(10, smoothing=0.1)
 
	runtimes = []
	MAX_TIME = 10
	for batch_idx, sample in enumerate(train_loader):
		audio, video, video_st, target = sample['audio'].to('cuda'), sample['video_s'].to('cuda'), sample[
			'video_st'].to('cuda'), sample['label'].type(torch.FloatTensor).to('cuda')
		
		if 1 < batch_idx < MAX_TIME: 
			torch.cuda.synchronize()
			start_time = time.perf_counter()

		# audio: [bs, 10, 192, 192]
		# video: [bs, 10, 3, 192, 192]
		# video_st: [bs, 10, 512]
		# target: [bs, 25]
		# set_trace()

		# if args.backbone_type == "audioset":
		# 	mixup_lambda = torch.from_numpy(get_mix_lambda(0.5, 10)).to('cuda') # [10]
		# 	mixup_lambda = mixup_lambda.repeat(len(audio), 1) # [bs, 10]
		# 	set_trace()
		# else:
		# 	mixup_lambda = None
		mixup_lambda = None

		optimizer.zero_grad()
		output, a_prob, v_prob, _ = model(audio, video, video_st, mixup_lambda=mixup_lambda)
		output.clamp_(min=1e-7, max=1 - 1e-7)
		a_prob.clamp_(min=1e-7, max=1 - 1e-7)
		v_prob.clamp_(min=1e-7, max=1 - 1e-7)

		# label smoothing
		a = 1.0
		v = 0.9 # dft
		Pa = a * target + (1 - a) * 0.5
		Pv = v * target + (1 - v) * 0.5

		# individual guided learning
		# loss = criterion(a_prob, Pa) + args.loss_wei_v * criterion(v_prob, Pv) + criterion(output, target)
		loss_a = criterion(a_prob, Pa)
		loss_v = criterion(v_prob, Pv)
		loss_video = criterion(output, target)
		loss = loss_a + args.loss_wei_v * loss_v + loss_video

		# loss_cst = criterion2(sims, mask)
		# loss += loss_cst

		loss.backward()
		optimizer.step()
  

		if batch_idx % args.log_interval == 0:
			print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.4f}\tL_a: {:.4f}\tL_v: {:.4f}\tL_glb: {:.4f}'.format(
				epoch, batch_idx * len(audio), len(train_loader.dataset),
					   100. * batch_idx / len(train_loader), loss.item(), loss_a.item(), loss_v.item(), loss_video.item()))

def eval(model, val_loader, set):
	categories = ['Speech', 'Car', 'Cheering', 'Dog', 'Cat', 'Frying_(food)',
				  'Basketball_bounce', 'Fire_alarm', 'Chainsaw', 'Cello', 'Banjo',
				  'Singing', 'Chicken_rooster', 'Violin_fiddle', 'Vacuum_cleaner',
				  'Baby_laughter', 'Accordion', 'Lawn_mower', 'Motorcycle', 'Helicopter',
				  'Acoustic_guitar', 'Telephone_bell_ringing', 'Baby_cry_infant_cry', 'Blender',
				  'Clapping']
	model.eval()

	# load annotations
	df = pd.read_csv(set, header=0, sep='\t')
	data_dir = '/home/jinxing.zhou/avvp/dataset'
	df_a = pd.read_csv(data_dir + "/AVVP_eval_audio.csv", header=0, sep='\t')
	df_v = pd.read_csv(data_dir + "/AVVP_eval_visual.csv", header=0, sep='\t')

	id_to_idx = {id: index for index, id in enumerate(categories)}
	F_seg_a = []
	F_seg_v = []
	F_seg = []
	F_seg_av = []
	F_event_a = []
	F_event_v = []
	F_event = []
	F_event_av = []

	with torch.no_grad():
		for batch_idx, sample in enumerate(val_loader):
			audio, video, video_st, target = sample['audio'].to('cuda'), sample['video_s'].to('cuda'), sample[
				'video_st'].to('cuda'), sample['label'].to('cuda')
			
			# if args.backbone_type == "audioset":
			# mixup_lambda = torch.from_numpy(get_mix_lambda(0.5, len(audio)*10)).to('cuda')
			# else:
			#     mixup_lambda = None
			mixup_lambda = None

			output, a_prob, v_prob, frame_prob = model(audio, video, video_st, mixup_lambda=mixup_lambda)
			# output, a_prob, v_prob, frame_prob, _, _ = model(audio, video, video_st, mixup_lambda=mixup_lambda)
			o = (output.cpu().detach().numpy() >= 0.5).astype(np.int_)

			Pa = frame_prob[0, :, 0, :].cpu().detach().numpy()
			Pv = frame_prob[0, :, 1, :].cpu().detach().numpy()

			# filter out false positive events with predicted weak labels
			Pa = (Pa >= 0.5).astype(np.int_) * np.repeat(o, repeats=10, axis=0)
			Pv = (Pv >= 0.5).astype(np.int_) * np.repeat(o, repeats=10, axis=0)

			# extract audio GT labels
			GT_a = np.zeros((25, 10))
			GT_v = np.zeros((25, 10))

			df_vid_a = df_a.loc[df_a['filename'] == df.loc[batch_idx, :][0]]
			filenames = df_vid_a["filename"]
			events = df_vid_a["event_labels"]
			onsets = df_vid_a["onset"]
			offsets = df_vid_a["offset"]
			num = len(filenames)
			if num > 0:
				for i in range(num):
					x1 = int(onsets[df_vid_a.index[i]])
					x2 = int(offsets[df_vid_a.index[i]])
					event = events[df_vid_a.index[i]]
					idx = id_to_idx[event]
					GT_a[idx, x1:x2] = 1

			# extract visual GT labels
			df_vid_v = df_v.loc[df_v['filename'] == df.loc[batch_idx, :][0]]
			filenames = df_vid_v["filename"]
			events = df_vid_v["event_labels"]
			onsets = df_vid_v["onset"]
			offsets = df_vid_v["offset"]
			num = len(filenames)
			if num > 0:
				for i in range(num):
					x1 = int(onsets[df_vid_v.index[i]])
					x2 = int(offsets[df_vid_v.index[i]])
					event = events[df_vid_v.index[i]]
					idx = id_to_idx[event]
					GT_v[idx, x1:x2] = 1

			GT_av = GT_a * GT_v

			# obtain prediction matrices
			SO_a = np.transpose(Pa)
			SO_v = np.transpose(Pv)
			SO_av = SO_a * SO_v

			# segment-level F1 scores
			f_a, f_v, f, f_av = segment_level(SO_a, SO_v, SO_av, GT_a, GT_v, GT_av)
			F_seg_a.append(f_a)
			F_seg_v.append(f_v)
			F_seg.append(f)
			F_seg_av.append(f_av)

			# event-level F1 scores
			f_a, f_v, f, f_av = event_level(SO_a, SO_v, SO_av, GT_a, GT_v, GT_av)
			F_event_a.append(f_a)
			F_event_v.append(f_v)
			F_event.append(f)
			F_event_av.append(f_av)

	print('Audio Event Detection Segment-level F1: {:.1f}'.format(100 * np.mean(np.array(F_seg_a))))
	print('Visual Event Detection Segment-level F1: {:.1f}'.format(100 * np.mean(np.array(F_seg_v))))
	print('Audio-Visual Event Detection Segment-level F1: {:.1f}'.format(100 * np.mean(np.array(F_seg_av))))

	avg_type = (100 * np.mean(np.array(F_seg_av)) + 100 * np.mean(np.array(F_seg_a)) + 100 * np.mean(
		np.array(F_seg_v))) / 3.
	avg_event = 100 * np.mean(np.array(F_seg))
	print('Segment-levelType@Avg. F1: {:.1f}'.format(avg_type))
	print('Segment-level Event@Avg. F1: {:.1f}'.format(avg_event))

	print('Audio Event Detection Event-level F1: {:.1f}'.format(100 * np.mean(np.array(F_event_a))))
	print('Visual Event Detection Event-level F1: {:.1f}'.format(100 * np.mean(np.array(F_event_v))))
	print('Audio-Visual Event Detection Event-level F1: {:.1f}'.format(100 * np.mean(np.array(F_event_av))))

	avg_type_event = (100 * np.mean(np.array(F_event_av)) + 100 * np.mean(np.array(F_event_a)) + 100 * np.mean(
		np.array(F_event_v))) / 3.
	avg_event_level = 100 * np.mean(np.array(F_event))
	print('Event-level Type@Avg. F1: {:.1f}'.format(avg_type_event))
	print('Event-level Event@Avg. F1: {:.1f}'.format(avg_event_level))
	return avg_type


def main():
	# Training settings
	data_dir = '/home/jinxing.zhou/avvp'
	parser = argparse.ArgumentParser(description='PyTorch Implementation of MM_Pyramid')

	parser.add_argument(
		'--audio_folder', type=str, default="wave", help="raw audio path")
	parser.add_argument(
		'--video_folder', type=str, default="LLP_dataset/frame", help="video frame path")
	parser.add_argument(
		'--audio_length', type=float, default= 1, help='audio length')
	parser.add_argument(
		'--root_path', type=str, default=data_dir)

	parser.add_argument(
		"--audio_dir", type=str, default=data_dir + '/LLP_dataset/feats/vggish/', help="audio dir")
	parser.add_argument(
		"--video_dir", type=str, default=data_dir + '/LLP_dataset/feats/res152/',
		help="video dir")
	parser.add_argument(
		"--st_dir", type=str, default=data_dir + '/LLP_dataset/feats/r2plus1d_18/',
		help="video dir")
	parser.add_argument(
		"--label_train", type=str, default=data_dir + "/dataset/AVVP_train.csv", help="weak train csv file")
	parser.add_argument(
		"--label_val", type=str, default=data_dir + "/dataset/AVVP_val_pd.csv", help="weak val csv file")
	parser.add_argument(
		"--label_test", type=str, default=data_dir + "/dataset/AVVP_test_pd.csv", help="weak test csv file")
	parser.add_argument('--batch_size', type=int, default=16, metavar='N',
						help='input batch size for training (default: 16)')
	parser.add_argument('--head', type=int, default=8,
						help='head number of multi-head attention')
	parser.add_argument('--mmp_head', type=int, default=8,
						help='head number of multi-head attention')
	
	parser.add_argument('--epochs', type=int, default=40, metavar='N',
						help='number of epochs to train (default: 60)')
	parser.add_argument('--lr', type=float, default=1e-4, metavar='LR',
						help='learning rate (default: 1e-4)')
	parser.add_argument('--stepsize', type=int, default=10,
						help='step size of learning scheduler')
	parser.add_argument('--gamma', type=float, default=0.1,
						help='gamma of learning scheduler')
	parser.add_argument(
		"--model", type=str, default='MMPyr_side', help="with model to use")
	parser.add_argument(
		"--mode", type=str, default='train', help="with mode to use")
	parser.add_argument('--seed', type=int, default=1, metavar='S',
						help='random seed (default: 1)')
	parser.add_argument('--log-interval', type=int, default=50, metavar='N',
						help='how many batches to wait before logging training status')
	parser.add_argument(
		"--model_save_dir", type=str, default='models/', help="model save dir")
	parser.add_argument(
		'--gpu', type=str, default='0', help='gpu device number')

	parser.add_argument('--levels', type=int, default=4, help='levels of TCN')
	parser.add_argument('--hid_dim', type=int, default=256, help='number of hidden units per layer')
	parser.add_argument('--ffn_dim', type=int, default=1024, help='dimension of feed forward layer')
	
	#!
	parser.add_argument('--vis_encoder_type', type=str, default="swin", help="type of visual backbone")
	parser.add_argument("--checkpoint", type=str, default='cvpr_best', help="save model name")


	parser.add_argument('--audio_token_num', type=int, default=2, help="num of adaptive audio prompt tokens")
	parser.add_argument('--visual_token_num', type=int, default=2, help="num of adaptive audio prompt tokens")
	parser.add_argument('--side_attn_head_num', type=int, default=1, help="num of adaptive audio prompt tokens")
	parser.add_argument('--align_a_dim', type=int, default=256, help="num of MBT tokens")
	parser.add_argument('--align_v_dim', type=int, default=256, help="num of MBT tokens")
	parser.add_argument('--psp_thr_val', type=float, default=0.095, help="num of adaptive audio prompt tokens")

	parser.add_argument('--swin_aligned_av_embed_dim', type=int, default=512, help="num of MBT tokens")
	parser.add_argument('--swin_use_depth_pos', type=int, default=0, help="num of MBT tokens")

	parser.add_argument('--a_distill_layer_num', type=int, default=1, help="num of adaptive audio prompt tokens")
	parser.add_argument('--v_distill_layer_num', type=int, default=1, help="num of adaptive audio prompt tokens")
	parser.add_argument('--version_show', type=str, default='', help="num of adaptive audio prompt tokens")
	parser.add_argument('--a_distill_token_dim', type=int, default=256, help="num of adaptive audio prompt tokens")
	parser.add_argument('--v_distill_token_dim', type=int, default=256, help="num of adaptive audio prompt tokens")
	parser.add_argument('--distill_droprate', type=float, default=0.1, help="num of adaptive audio prompt tokens")
		
	parser.add_argument('--loss_wei_v', type=float, default=1, help="num of adaptive audio prompt tokens")

	parser.add_argument('--start_tune_layers', type=int, default=0, help="tune top k")
	parser.add_argument(
		'--backbone_type', type=str, default='audioset', help="the backbone of htsat")

	
	args = parser.parse_args()
	print('------------ Options -------------')
	for k, v in sorted(vars(args).items()):
		print('%s: %s' % (str(k), str(v)))
	print('-------------- End ----------------')

	if not os.path.exists(args.model_save_dir):
		os.makedirs(args.model_save_dir)
	# set_trace()
	# os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

	seed_everything(args.seed)
	n_channels = [args.hid_dim] * args.levels
	model = AVVPNet(args, args.mmp_head, args.hid_dim, args.ffn_dim, n_channels).to('cuda')

	# compute params
	# param_group = []
	train_params = 0
	total_params = 0
	additional_params = 0
	for name, param in model.named_parameters():
		param.requires_grad = True
		tmp = 1
		for num in param.shape:
			tmp *= num

		if 'ViT' in name or 'swin' in name:
				param.requires_grad = False
				total_params += tmp
		elif 'htsat' in name:
			param.requires_grad = False
			total_params += tmp
		elif 'adapter' in name:
			param.requires_grad = True
			train_params += tmp
			additional_params += tmp
			total_params += tmp
			# print('########### adapter layer:', name)
		else:
			param.requires_grad = True
			train_params += tmp
			total_params += tmp
		
		# param_group.append({"params": param, "lr":args.lr})
	print('####### Trainable params: %0.2f %% #######'%(train_params*100/total_params))
	print('####### Additional params: %0.2f %% #######'%(additional_params*100/(total_params-additional_params)))
	print('####### Total params in M: %0.1f M  #######'%(total_params/1000000))

	if args.mode == 'train':
		train_dataset = LLP_dataset(args, label=args.label_train, audio_dir=args.audio_dir, video_dir=args.video_dir,
									st_dir=args.st_dir, transform=transforms.Compose([
				ToTensor()]))
		test_dataset = LLP_dataset(args, label=args.label_test, audio_dir=args.audio_dir, video_dir=args.video_dir,
								  st_dir=args.st_dir, transform=transforms.Compose([
				ToTensor()]))
		train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=12,
								  pin_memory=True)
		test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

		optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
		scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.stepsize, gamma=args.gamma)


		criterion = nn.BCELoss()
		best_F = 0
		for epoch in range(1, args.epochs + 1):
			start_time = time.time()
			train(args, model, train_loader, optimizer, criterion, epoch=epoch)
			scheduler.step(epoch)
			end_time = time.time() 
			print(f"Training one epoch took: {end_time - start_time:.4f} seconds")

			F = eval(model, test_loader, args.label_test)
			end_time2 = time.time() 
			print(f"Test one epoch took: {end_time2 - end_time:.4f} seconds")

			if F >= best_F:
				best_F = F
				torch.save(model.state_dict(), os.path.join(args.model_save_dir, args.checkpoint + ".pt"))
				print('#################### save model #####################')
				print("save best model to ", os.path.join(args.model_save_dir, args.checkpoint + ".pt"))


	elif args.mode == 'val':
		test_dataset = LLP_dataset(args, label=args.label_val, audio_dir=args.audio_dir, video_dir=args.video_dir,
								   st_dir=args.st_dir, transform=transforms.Compose([
				ToTensor()]))
		test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
		pretrained_model_path = os.path.join(args.model_save_dir, args.checkpoint + ".pt")
		model.load_state_dict(torch.load(pretrained_model_path))
		eval(model, test_loader, args.label_val)
	else:
		test_dataset = LLP_dataset(args, label=args.label_test, audio_dir=args.audio_dir, video_dir=args.video_dir,
								   st_dir=args.st_dir, transform=transforms.Compose([
				ToTensor()]))
		test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
		pretrained_model_path = os.path.join(args.model_save_dir, args.checkpoint + ".pt")
		model.load_state_dict(torch.load(pretrained_model_path))
		eval(model, test_loader, args.label_test)


if __name__ == '__main__':
	main()