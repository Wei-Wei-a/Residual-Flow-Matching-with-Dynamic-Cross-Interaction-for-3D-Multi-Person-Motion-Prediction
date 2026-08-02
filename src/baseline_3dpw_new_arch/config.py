# encoding: utf-8

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os.path as osp
import time
from easydict import EasyDict as edict

C = edict()
config = C

C.seed = 888

C.abs_dir = osp.dirname(osp.realpath(__file__))


C.log_dir = osp.abspath(osp.join(C.abs_dir, 'log'))
C.snapshot_dir = osp.abspath(osp.join(C.log_dir, "snapshot"))
C.vis_dir=osp.abspath(osp.join(C.log_dir, "vis"))

exp_time = time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime())
C.log_file = C.log_dir + '/log_' + exp_time + '.log'
C.link_log_file = C.log_dir + '/log_last.log'
C.val_log_file = C.log_dir + '/val_' + exp_time + '.log'
C.link_val_log_file = C.log_dir + '/val_last.log'

"""Dataset Config"""
C.dataset="3dpw"
C.motion = edict()

C.n_p=3
C.t_his=16
C.t_pred=14
C.dct_len=16
if C.dct_len >C.t_his:
    C.dct_len=C.t_his
C.t_pred_eval=14
C.n_joint=13

C.motion.input_length = C.t_his
C.motion.input_length_dct = C.dct_len
C.motion.target_length_train = C.t_pred
C.motion.target_length_eval = C.t_pred_eval
C.motion.dim = 39


C.data_aug = True
C.deriv_input = True
C.deriv_output = True
C.use_relative_loss = True
# Structural losses used by the regression and flow objectives.
C.regression_like_baseline = False
C.use_root_relative_consistency = True
C.root_joint_idx = 0
C.use_bone_length_consistency = True
C.root_relative_loss_weight = 2.0
C.bone_length_loss_weight = 2.0
C.bone_temporal_loss_weight = 1.0

""" Model Config"""
dim_ = 39
C.motion_mlp = edict()
C.motion_mlp.hidden_dim = dim_
C.motion_mlp.seq_len = C.motion.input_length_dct
C.motion_mlp.num_layers = 48
C.motion_mlp.num_global_layers = 4
C.motion_mlp.interaction_interval = 4
C.stage1_layer_ratio = 1.0 / 3.0
C.motion_mlp.n_p = C.n_p
C.motion_mlp.with_normalization = True
C.motion_mlp.spatial_fc_only = False
C.motion_mlp.norm_axis = 'spatial'
C.motion_mlp.alpha = 0.2

C.motion_fc_in = edict()
C.motion_fc_in.temporal_fc = False

C.use_levelwise_mj_interaction = True
C.use_fullseq_temporal_transformer = True
C.fullseq_transformer_layers = 1
C.fullseq_transformer_heads = 3
C.fullseq_transformer_dim = dim_
C.fullseq_transformer_ff_mult = 2.0
C.fullseq_transformer_dropout = 0.0

# Flow-time dynamic CI: gate global→local FiLM (+ α·x_global), NOT distance branch.
# g(t)=w_min+(w_max-w_min)*t^γ : early weak local denoising, late full global guide.
C.use_dynamic_ci = True
C.ci_t_min_weight = 0.6   # g(t→0); early weaken FiLM
C.ci_t_max_weight = 1.0   # g(t→1) = static FiLM
C.ci_t_power = 1.5
C.use_attention_ci = True

"""Train Config"""
C.epoch=200
C.vis_every=500
C.batch_size = 256
C.num_workers = 8
C.device="cuda:2"
C.cos_lr_max=3e-4
C.cos_lr_min=3e-4
C.cos_lr_total_iters=50000
C.expr_dir=""
C.weight_decay = 1e-4
C.model_pth = None
C.debug=False
C.use_flow = True
C.num_samples = 6
C.num_samples_train = 6
C.flow_stage1_aux_loss_weight = 0.5
C.flow_fm_mean_weight = 0.15
C.flow_mode_diversity_weight = 0.05
C.flow_mode_diversity_margin = 0.05
C.flow_multimodal_mode = "heads"
C.use_flow_mode_embed = False
C.flow_mode_embed_std = 0.5
C.flow_bone_loss_weight = 0.5
C.flow_sampling_steps = 10

C.flow_train_t_mode = "continuous"
C.flow_t_schedule = "uniform"
C.flow_t_beta_a = 2.0
C.flow_t_beta_b = 2.0
C.flow_velocity_loss_weight = 0.0
C.flow_regression_loss_weight = 0.5
# ODE: v = (x1_pred - y) / ((1-t) + eps); used in sample().
C.flow_ode_eps = 1e-4
# Flow Gaussian noise scaling:
# - fixed:    y_t uses N(0, flow_noise_temperature^2)
# - match_residual: scale N(0,1) by per-sample residual std (train) / past delta std (sample), then * flow_noise_temperature
# This helps when coordinates are in meters and unit Gaussian is too large.
C.flow_noise_mode = "fixed"          # "fixed" | "match_residual"
C.flow_noise_temperature = 2.0
C.flow_noise_min_std = 1e-4
# Flow eval after K samples: GT is never fed into the sampler.
C.flow_eval_agg = "best_of_k"
C.flow_eval_select_mpjpe_frames = [7, 14]
"""Eval Config"""
C.shift_step = 1

"""Display Config"""
C.print_every = 100
C.save_every = 500
"""Others"""
C.num_train_samples=10000
C.num_eval_samples=1000
C.dct_m=None
C.idct_m=None
"""3dpw dataset"""
C.joints="3dpw"
C.deltas=False
C.add_flips=True
C.segmented=False
C.aug_rotate=True
C.aug_scale=False
C.aug_permute=True
