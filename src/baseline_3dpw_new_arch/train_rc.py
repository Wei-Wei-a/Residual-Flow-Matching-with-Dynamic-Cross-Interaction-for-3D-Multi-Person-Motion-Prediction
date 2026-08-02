import argparse
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json
from src.models_dual_inter_traj_new_arch.utils import (
    Get_RC_Data, visuaulize, seed_set, get_dct_matrix, predict, update_metric,
    getRandomPermuteOrder, getRandomRotatePoseTransform, paixu_person,
    predict_backbone_deterministic, regression_pose_loss,
)
from src.baseline_3dpw_new_arch.lr import update_lr_multistep
from src.baseline_3dpw_new_arch.checkpoint import (
    add_checkpoint_args,
    load_training_checkpoint,
    save_training_checkpoint,
)
from src.baseline_3dpw_new_arch.config import config
from src.models_dual_inter_traj_new_arch.model import siMLPe as Model
from src.models_dual_inter_traj_new_arch.flow_wrapper import FlowWrapper
from src.baseline_3dpw_new_arch.lib.dataset.dataset_3dpw import get_3dpw_dataloader
from src.baseline_3dpw_new_arch.lib.utils.logger import get_logger, print_and_log_info
from src.baseline_3dpw_new_arch.lib.utils.pyt_utils import  ensure_dir
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from src.baseline_3dpw_new_arch.test import random_pred,mpjpe_vim_test
import shutil
from easydict import EasyDict as edict
import warnings
from src.models_dual_inter_traj_new_arch.model import inverse_sort_tensor
# ignore warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--exp-name', type=str, default="test_3dpw_rc", help='=exp name')
parser.add_argument('--temporal-only', action='store_true', help='=temporal only')
parser.add_argument('--layer-norm-axis', type=str, default='spatial', help='=layernorm axis')
parser.add_argument('--with-normalization', type=bool,default=True, help='just set to True')
parser.add_argument('--spatial-fc', action='store_true', help='=use only spatial fc')
parser.add_argument('--normalization',type=bool,default=True, help='whether to use normalization')
parser.add_argument('--norm_way',type=str,default='first', help='different norm way')
parser.add_argument('--alpha',type=float,default=0.2, help='combination parameter')
parser.add_argument('--permute_p', type=bool, default=True, help='data augmentation1')
parser.add_argument('--random_rotate', type=bool, default=True, help='data augmentation2')
parser.add_argument('--num', type=int, default=64, help='overall num of local feature update iterations')
parser.add_argument('--stage1-layer-ratio', type=float, default=1.0 / 3.0,
                    help='fraction of local/global layers assigned to Stage1; Stage2 uses 1-ratio')
parser.add_argument('--paixu', type=bool, default=False, help='whether to use PIPS')
parser.add_argument('--global_num', type=int, default=4, help='overall num of global feature update iterations')
parser.add_argument('--interaction_interval', type=int, default=4, help='num of ETFL stages')
parser.add_argument('--device', type=str, default="cuda:0")
parser.add_argument('--amp', dest='amp', action='store_true', default=False,
                    help='enable CUDA automatic mixed precision')
parser.add_argument('--no-amp', dest='amp', action='store_false',
                    help='disable automatic mixed precision')
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--n_p', type=int, default=2, help='num of person')
parser.add_argument('--model_path', type=str, default=None, help='pretrain model path')
add_checkpoint_args(parser)
parser.add_argument(
    '--data-root',
    type=str,
    required=True,
    help='directory containing the raw 3dpw/ dataset directory',
)
parser.add_argument(
    '--test-tensor',
    type=str,
    required=True,
    help='path to the preprocessed 3DPW JRT evaluation tensor',
)
parser.add_argument('--vis_every', type=int, default=250000000000)#do not vis
parser.add_argument('--save_every', type=int, default=100, help='save metrics every')
parser.add_argument('--print_every', type=int, default=100,help='print loss every')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--seed', type=int, default=888, help='=seed')
parser.add_argument('--use_flow', action='store_true', default=True,
                    help='use flow-style generative training (default: True)')
parser.add_argument('--no_flow', action='store_true', default=False,
                    help='disable flow-style generative training')
parser.add_argument('--num_samples', type=int, default=6, help='number of generated candidates (K) for eval')
parser.add_argument('--num_samples_train', type=int, default=6, help='number of repetitions during training for multi-modal loss')
parser.add_argument(
    '--use-flow-mode-embed',
    action='store_true',
    default=False,
    help='optional per-mode bias on y_t (default off; K noise + K heads suffice)',
)
parser.add_argument(
    '--flow-multimodal-mode',
    type=str,
    default='heads',
    choices=['heads', 'noise_heads'],
    help='heads: K=1 flow noise + K decoder heads (default); noise_heads: legacy K noises + K heads',
)
parser.add_argument('--flow_sampling_steps', type=int, default=10, help='ODE steps at inference (MoFlow fm_* default 10)')
parser.add_argument(
    '--flow-train-t-mode',
    type=str,
    default='continuous',
    choices=['discrete', 'continuous'],
    help="MoFlow default: continuous t (--flow-t-schedule uniform|beta); discrete=k/S optional grid alignment",
)
parser.add_argument(
    '--flow-ode-eps',
    type=float,
    default=1e-4,
    help='ODE denominator (1-t)+eps in sample(); increase slightly near t=1 if unstable',
)
parser.add_argument(
    '--flow-t-schedule',
    type=str,
    default='uniform',
    choices=['uniform', 'beta'],
    help="training-time t: uniform (default) or Beta (mid-heavy if a,b>1; can hurt if untuned)",
)
parser.add_argument('--flow-t-beta-a', type=float, default=2.0, help='Beta concentration1 (alpha) when flow-t-schedule=beta')
parser.add_argument('--flow-t-beta-b', type=float, default=2.0, help='Beta concentration0 (beta) when flow-t-schedule=beta')
parser.add_argument(
    '--flow-noise-mode',
    type=str,
    default='fixed',
    choices=['fixed', 'match_residual'],
    help='Gaussian noise scaling mode for flow training/sampling',
)
parser.add_argument(
    '--flow-noise-temperature',
    type=float,
    default=2.0,
    help='Gaussian noise std multiplier for flow train/sampling',
)
parser.add_argument(
    '--cos-lr-max',
    type=float,
    default=3e-4,
    help='peak LR',
)
parser.add_argument(
    '--cos-lr-min',
    type=float,
    default=3e-4,
    help='min LR (set equal to max for baseline-style constant LR)',
)
parser.add_argument(
    '--simple-regression',
    action='store_true',
    default=False,
    help='ablation only: flow regression aux = pos+vel (disables bone/root; default keeps skeleton)',
)
parser.add_argument(
    '--flow-noise-min-std',
    type=float,
    default=1e-4,
    help='minimum std clamp when flow-noise-mode=match_residual',
)
parser.add_argument(
    '--flow-velocity-loss-weight',
    type=float,
    default=0.0,
    help='flow-only aux on frame deltas (0=off). Try 0.05-0.3 if needed.',
)
parser.add_argument(
    '--flow-regression-loss-weight',
    type=float,
    default=0.5,
    help='when use_flow: weight of deterministic L2+velocity aux. 0=flow_loss only; default 0.5 (eval-aligned).',
)
parser.add_argument(
    '--flow-stage1-aux-loss-weight',
    type=float,
    default=0.3,
    help='Stage-1 coarse MPJPE aux on coarse_pred_joints (diagram coarse supervision)',
)
parser.add_argument(
    '--flow-fm-mean-weight',
    type=float,
    default=0.15,
    help='mean FM loss over all K modes (anti mode-collapse)',
)
parser.add_argument(
    '--flow-bone-loss-weight',
    type=float,
    default=0.5,
    help='Bone-length consistency weight inside flow_loss (default: 0.5).',
)
parser.add_argument(
    '--flow-eval-agg',
    type=str,
    default='best_of_k',
    choices=['mean', 'best_of_k'],
    help="eval: mean | best_of_k (GT oracle, full-seq masked L2, K=6)",
)
parser.add_argument(
    '--flow-eval-select-mpjpe-frames',
    type=str,
    default='7,14',
    help='MPJPE report horizons in test only (not used for best_of_k mode pick).',
)
args = parser.parse_args()
if args.ckpt and args.model_path:
    parser.error('--ckpt/--resume and --model_path cannot be used together')
os.environ['DATA_ROOT'] = os.path.abspath(os.path.expanduser(args.data_root))
if args.no_flow:
    args.use_flow = False

# create expr dir
expr_dir = os.path.join('exprs', args.exp_name)
if os.path.exists(expr_dir) and not args.ckpt:
    shutil.rmtree(expr_dir)
os.makedirs(expr_dir, exist_ok=True)

# set seed to ensure reproducibility
seed_set(args.seed)
torch.use_deterministic_algorithms(True, warn_only=True)

# log
acc_log_dir = os.path.join(expr_dir, 'acc_log.txt')
acc_log = open(acc_log_dir, 'a')
acc_log.write(''.join('Seed : ' + str(args.seed) + '\n'))
acc_log.flush()

acc_best_log_dir = os.path.join(expr_dir, 'acc_best_log.txt')
acc_best_log=open(acc_best_log_dir, 'a')
acc_best_log.write(''.join('Seed : ' + str(args.seed) + '\n'))
acc_best_log.flush()

# config
config.rc=True
config.data_root=os.environ['DATA_ROOT']
config.test_tensor_path=os.path.abspath(os.path.expanduser(args.test_tensor))
config.norm_way=args.norm_way
config.normalization=args.normalization
config.batch_size = args.batch_size
config.dataset = "3dpw"
config.n_p = args.n_p
config.vis_every = args.vis_every
config.save_every = args.save_every
config.print_every = args.print_every
config.debug = args.debug
config.device = args.device
config.expr_dir=expr_dir
config.motion_fc_in.temporal_fc = args.temporal_only
config.motion_mlp.norm_axis = args.layer_norm_axis
config.motion_mlp.spatial_fc_only = args.spatial_fc
config.motion_mlp.with_normalization = args.with_normalization
config.motion_mlp.num_layers = args.num
config.stage1_layer_ratio = args.stage1_layer_ratio
config.motion_mlp.alpha = args.alpha
config.motion_mlp.num_global_layers = args.global_num
config.motion_mlp.n_p=args.n_p
config.motion_mlp.interaction_interval = args.interaction_interval
config.snapshot_dir=os.path.join(expr_dir, 'snapshot')
ensure_dir(config.snapshot_dir)#make dir
config.vis_dir=os.path.join(expr_dir, 'vis')
ensure_dir(config.vis_dir)#make dir
config.log_file=os.path.join(expr_dir, 'log.txt')
config.model_pth=args.model_path
config.paixu=args.paixu
config.use_flow=args.use_flow
config.num_samples=args.num_samples
config.num_samples_train=args.num_samples_train
config.use_flow_mode_embed = args.use_flow_mode_embed
config.flow_multimodal_mode = args.flow_multimodal_mode
config.flow_sampling_steps=args.flow_sampling_steps
config.flow_train_t_mode = args.flow_train_t_mode
config.flow_ode_eps = args.flow_ode_eps
config.flow_t_schedule = args.flow_t_schedule
config.flow_t_beta_a = args.flow_t_beta_a
config.flow_t_beta_b = args.flow_t_beta_b
config.flow_noise_mode = args.flow_noise_mode
config.flow_noise_temperature = args.flow_noise_temperature
config.flow_noise_min_std = args.flow_noise_min_std
config.flow_velocity_loss_weight = args.flow_velocity_loss_weight
config.flow_regression_loss_weight = args.flow_regression_loss_weight
config.flow_stage1_aux_loss_weight = args.flow_stage1_aux_loss_weight
config.flow_fm_mean_weight = args.flow_fm_mean_weight
config.flow_bone_loss_weight = args.flow_bone_loss_weight
config.flow_eval_agg = args.flow_eval_agg
config.flow_eval_select_mpjpe_frames = [
    int(x.strip()) for x in args.flow_eval_select_mpjpe_frames.split(',') if x.strip()
]
config.cos_lr_max = args.cos_lr_max
config.cos_lr_min = args.cos_lr_min
config.regression_like_baseline = args.simple_regression
#
writer = SummaryWriter()
amp_enabled = args.amp and config.device.startswith('cuda') and torch.cuda.is_available()
scaler = GradScaler(enabled=amp_enabled)
print(f">>> AMP enabled: {amp_enabled}")

dct_m,idct_m = get_dct_matrix(config.dct_len)
dct_m = torch.tensor(dct_m).float().to(config.device).unsqueeze(0)
idct_m = torch.tensor(idct_m).float().to(config.device).unsqueeze(0)
config.dct_m=dct_m
config.idct_m=idct_m

def train_step(motion_input, motion_target,padding_mask, model, optimizer, nb_iter, total_iter, max_lr, min_lr) :
    if args.random_rotate:
        motion_input,motion_target=getRandomRotatePoseTransform(motion_input,motion_target)
    if args.paixu:
        motion_input,motion_target,sorted_indices=paixu_person(motion_input,motion_target)
    if args.permute_p:
        motion_input,motion_target=getRandomPermuteOrder(motion_input,motion_target)
    if config.rc:
        motion_input, motion_target = Get_RC_Data(
            motion_input, motion_target
        )
    b,p,n,c = motion_target.shape
    if config.use_flow and isinstance(model, FlowWrapper):
        # Flow loss: K>1 uses baseline-style best-of-K on masked residual error (see flow_wrapper.flow_loss).
        k_train = getattr(config, "num_samples_train", config.num_samples)
        with autocast(enabled=amp_enabled):
            flow = model.flow_loss(
                past=motion_input.to(config.device),
                target=motion_target.to(config.device),
                padding_mask=padding_mask,
                num_samples=k_train,
                nb_iter=nb_iter,
            )
        w_reg = float(getattr(config, "flow_regression_loss_weight", 1.0))
        loss = flow
        if w_reg > 0.0:
            inp = motion_input.to(config.device)
            tgt = motion_target.to(config.device)
            with autocast(enabled=amp_enabled):
                motion_pred = predict_backbone_deterministic(model, inp, config)
            if args.paixu:
                motion_pred = inverse_sort_tensor(motion_pred, sorted_indices)
                tgt = inverse_sort_tensor(tgt, sorted_indices)
            reg, reg_terms = regression_pose_loss(
                motion_pred, tgt, padding_mask, config, b, p, n, return_terms=True
            )
            loss = loss + w_reg * reg
            writer.add_scalar("Loss/regression", reg.detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_pos", reg_terms["pos"].detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_vel", reg_terms["vel"].detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_root_relative", reg_terms["root_relative"].detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_bone_length", reg_terms["bone_length"].detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_bone_to_gt", reg_terms["bone_to_gt"].detach().cpu().numpy(), nb_iter)
            writer.add_scalar("Loss/reg_bone_temporal", reg_terms["bone_temporal"].detach().cpu().numpy(), nb_iter)

        writer.add_scalar("Loss/flow", flow.detach().cpu().numpy(), nb_iter)

        # We mimic `mpjpe_vim_test.cal_mpjpe()` (select_frames are counts of first frames).
        # This is intentionally computed only on a single iter to keep training fast.
        if nb_iter == 9:
            with torch.no_grad():
                pred_frames = [7, 14]  # must match train-time eval: `select_mpjpe_frames=[7,14]`
                b, p, t_pred, c = motion_target.shape
                chosen_abs = predict(
                    model,
                    motion_input.to(config.device),
                    config,
                    motion_target.to(config.device),
                )
                det_abs = predict_backbone_deterministic(
                    model, motion_input.to(config.device), config
                )

                # MPJPE-like distance:
                # pred/target: [B,P,T,C] -> [B,P,T,J,3], distance per joint then mean.
                n_joint = c // 3
                chosen_abs = chosen_abs.reshape(b, p, t_pred, n_joint, 3)
                det_abs = det_abs.reshape(b, p, t_pred, n_joint, 3)
                motion_target_r = motion_target.reshape(b, p, t_pred, n_joint, 3).to(chosen_abs.device)

                mpjpe_vals = []
                det_vals = []
                for fr in pred_frames:
                    diff = chosen_abs[:, :, :fr] - motion_target_r[:, :, :fr]
                    dist = torch.sqrt((diff * diff).sum(dim=-1))  # [B,P,fr,J]
                    mpjpe_vals.append(dist.mean())  # scalar
                    ddiff = det_abs[:, :, :fr] - motion_target_r[:, :, :fr]
                    det_vals.append(torch.sqrt((ddiff * ddiff).sum(dim=-1)).mean())

                mpjpe7, mpjpe14 = mpjpe_vals
                det7, det14 = det_vals
                print(
                    f"[debug nb_iter={nb_iter}] total_loss={loss.item():.6f}, flow_loss={flow.item():.6f}, "
                    f"mpjpe7(sample)={mpjpe7.item():.6f}, mpjpe14(sample)={mpjpe14.item():.6f}, "
                    f"mpjpe7(det)={det7.item():.6f}, mpjpe14(det)={det14.item():.6f}"
                )
                writer.add_scalar("MPJPE/flow_debug_frame7", mpjpe7.detach().cpu().item(), nb_iter)
                writer.add_scalar("MPJPE/flow_debug_frame14", mpjpe14.detach().cpu().item(), nb_iter)
                writer.add_scalar("MPJPE/det_frame7", det7.detach().cpu().item(), nb_iter)
                writer.add_scalar("MPJPE/det_frame14", det14.detach().cpu().item(), nb_iter)
    else:
        with autocast(enabled=amp_enabled):
            motion_pred=predict(model,motion_input,config,motion_target)#b,p,n,c
        if args.paixu:
            motion_pred=inverse_sort_tensor(motion_pred,sorted_indices)#b,p,n,c
            motion_target=inverse_sort_tensor(motion_target,sorted_indices)
        loss = regression_pose_loss(
            motion_pred, motion_target.to(config.device), padding_mask, config, b, p, n
        )

    writer.add_scalar('Loss/angle', loss.detach().cpu().numpy(), nb_iter)

    optimizer.zero_grad(set_to_none=True)

    # Quick sanity check: confirm gradients/updates exist.
    # Only run once to avoid slowing down training.
    grad_sanity_param_before = None
    if nb_iter == 0:
        p0 = next(model.parameters())
        grad_sanity_param_before = p0.detach().clone()

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    if nb_iter == 0:
        total_grad_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_sq += float((p.grad.detach() ** 2).sum().cpu())
        grad_norm = total_grad_sq ** 0.5
        print(f"[sanity nb_iter=0] loss={loss.item():.6f}, grad_norm={grad_norm:.6f}")
    scaler.step(optimizer)
    scaler.update()

    if nb_iter == 0:
        p0_after = next(model.parameters())
        delta = (p0_after.detach() - grad_sanity_param_before).norm().item()
        print(f"[sanity nb_iter=0] param_delta_norm={delta:.8f}")

    optimizer, current_lr = update_lr_multistep(nb_iter, total_iter, max_lr, min_lr, optimizer)
    writer.add_scalar('LR/train', current_lr, nb_iter)

    return loss.item(), optimizer, current_lr

# create model
model_backbone = Model(config).to(device=config.device)
model = FlowWrapper(model_backbone, config).to(device=config.device) if config.use_flow else model_backbone
model.train()
print(">>> total params: {:.2f}M".format(
    sum(p.numel() for p in list(model.parameters())) / 1000000.0))

dataloader_train=get_3dpw_dataloader(split="train",cfg=config,shuffle=True)
dataloader_test=get_3dpw_dataloader(split="jrt",cfg=config,shuffle=False)
dataloader_test_sample=get_3dpw_dataloader(split="jrt",cfg=config,shuffle=True,batch_size=1)
random_iter=iter(dataloader_test_sample)

# initialize optimizer
optimizer = torch.optim.Adam(model.parameters(),
                             lr=config.cos_lr_max,
                             weight_decay=config.weight_decay)
#create logger
def default_serializer(obj):
    if isinstance(obj, torch.Tensor):
        return None  
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

logger = get_logger(config.log_file, 'train')
print_and_log_info(logger, json.dumps(config, indent=4, sort_keys=True,default=default_serializer))

if config.model_pth is not None :#load model if pretrain
    state_dict = torch.load(config.model_pth,map_location=config.device)
    if config.use_flow and isinstance(model, FlowWrapper):
        inc = model.backbone.load_state_dict(state_dict, strict=False)
        if inc.missing_keys:
            print_and_log_info(logger, "Pretrain missing keys (e.g. time_mlp, flow_dct_in): {}".format(inc.missing_keys))
            print("Pretrain missing keys (e.g. time_mlp, flow_dct_in):", inc.missing_keys)
        if inc.unexpected_keys:
            print_and_log_info(logger, "Pretrain unexpected keys: {}".format(inc.unexpected_keys))
            print("Pretrain unexpected keys:", inc.unexpected_keys)
    else:
        model.load_state_dict(state_dict, strict=True)
    print_and_log_info(logger, "Loading model path from {} ".format(config.model_pth))
    print("Loading model path from {} ".format(config.model_pth))
nb_iter = 0
avg_loss = 0.
avg_lr = 0.
min_vim=100000
metric_best=edict()

if args.ckpt:
    resume_state = load_training_checkpoint(
        args.ckpt,
        model,
        optimizer,
        scaler,
        config.device,
        resume_iter=args.resume_iter,
    )
    nb_iter = resume_state['next_iter']
    metric_best = resume_state['extra_state'].get('metric_best', metric_best)
    print_and_log_info(logger, resume_state['message'])

def write(metric_name,metric_val,iter,llog):
    llog.write(''.join(str(iter + 1) + '\n'))
    
    line = f'{metric_name}:'         
    line+=str(metric_val.mean())+' '
    for ii in metric_val:
        line += str(ii) + ' '
    line += '\n'
    llog.write(''.join(line))

    llog.flush()

while (nb_iter + 1) < config.cos_lr_total_iters:
    print(f"{nb_iter + 1} / {config.cos_lr_total_iters}")
    
    for (joints, masks, padding_mask) in dataloader_train:
        
        # B,P,T,JK
        motion_input=joints[:,:,:config.t_his].flatten(-2)#16
        motion_target=joints[:,:,config.t_his:].flatten(-2)#14
        
        motion_input=torch.tensor(motion_input).float()
        motion_target=torch.tensor(motion_target).float()
        
        loss, optimizer, current_lr = train_step(motion_input, motion_target,padding_mask, model, optimizer, nb_iter, config.cos_lr_total_iters, config.cos_lr_max, config.cos_lr_min)
        
        if nb_iter == 9:
            print("loss of iter9:",loss)
            
        avg_loss += loss
        avg_lr += current_lr
        #print loss
        if (nb_iter + 1) % config.print_every ==  0 :
            avg_loss = avg_loss / config.print_every
            avg_lr = avg_lr / config.print_every

            print_and_log_info(logger, "Iter {} Summary: ".format(nb_iter + 1))
            print_and_log_info(logger, f"\t lr: {avg_lr} \t Training loss: {avg_loss}")
            avg_loss = 0
            avg_lr = 0
        #evaluation
        if ((nb_iter + 1) % config.save_every == 0 or nb_iter == 0):
            with torch.no_grad():
                torch.save(model.state_dict(), os.path.join(config.snapshot_dir, 'latest.pth'))
                model.eval()
                
                print("begin test")
                
                mpjpe,vim,jpe,ape,fde=mpjpe_vim_test(
                    config, model, dataloader_test, is_mocap=False,
                    select_vim_frames=[1, 3, 7, 9, 13],
                    select_mpjpe_frames=[7, 14],
                )
                
                print(f"iter:{nb_iter},vim:",vim)
                print(f"iter:{nb_iter},mpjpe:",mpjpe)
                
                update_metric(metric_best,"vim",vim,nb_iter)
                update_metric(metric_best,"mpjpe",mpjpe,nb_iter)
                update_metric(metric_best,"jpe",jpe,nb_iter)
                update_metric(metric_best,"ape",ape,nb_iter)
                update_metric(metric_best,"fde",fde,nb_iter)
                write("vim",vim,nb_iter,acc_log)
                write("mpjpe",mpjpe,nb_iter,acc_log)
                write("jpe",jpe,nb_iter,acc_log)
                write("ape",ape,nb_iter,acc_log)
                write("fde",fde,nb_iter,acc_log)
                write("vim",metric_best.vim.val,metric_best.vim.iter,acc_best_log)
                write("mpjpe",metric_best.mpjpe.val,metric_best.mpjpe.iter,acc_best_log)
                write("jpe",metric_best.jpe.val,metric_best.jpe.iter,acc_best_log)
                write("ape",metric_best.ape.val,metric_best.ape.iter,acc_best_log)
                write("fde",metric_best.fde.val,metric_best.fde.iter,acc_best_log)
                model.train()
                save_training_checkpoint(
                    os.path.join(config.snapshot_dir, 'latest.ckpt'),
                    model,
                    optimizer,
                    scaler,
                    nb_iter + 1,
                    extra_state={'metric_best': metric_best, 'best_selection_metric': 'mean_mpjpe'},
                    run_args=vars(args),
                )
        #vis
        if ((nb_iter + 1) % config.vis_every ==  0 ) :
            model.eval()
            with torch.no_grad():  
                
                motion_input,motion_pred=random_pred(config=config,model=model,iter=random_iter)
                
                if motion_input is not None:
                    b,p,n,c = motion_pred.shape
                    motion_pred = motion_pred.reshape(b,p,n,config.n_joint,3)
                    motion_input=motion_input.reshape(b,p,config.t_his,config.n_joint,3)
                    motion=torch.cat([motion_input,motion_pred],dim=2).cpu().detach().numpy()
                    visuaulize(motion,f"iter:{nb_iter}",config.vis_dir,input_len=15,dataset='3dpw')
                
                model.train()
        if (nb_iter + 1) == config.cos_lr_total_iters :
            break
        nb_iter += 1

writer.close()
