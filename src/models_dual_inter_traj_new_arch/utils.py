import os
import matplotlib.pyplot as plt
import numpy as np
import imageio
import os
from io import BytesIO
import random
import torch
from easydict import EasyDict as edict
from src.models_dual_inter_traj_new_arch.model import (
    cal_proximity,
    compute_distances_hierarchical,
    compute_distances_hierarchical_normalization,
    inverse_sort_tensor,
    sort_tensor_by_distance,
)


def _unwrap_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def _is_flow_wrapper(model, config):
    """Detect FlowWrapper without isinstance."""
    if not getattr(config, "use_flow", False):
        return False
    core = _unwrap_model(model)
    return callable(getattr(core, "sample_deterministic", None)) and callable(
        getattr(core, "flow_loss", None)
    )

def Get_RC_Data(motion_input,motion_target):
    """Root-centric transformation: remove camera motion via velocity integration"""
    b,p,t_in,jk=motion_input.shape
    _,_,t_out,_=motion_target.shape
    t=t_in+t_out
    k=3
    j=jk//k
    motion=torch.cat((motion_input,motion_target),dim=2).reshape(b,p,t,j,k)
    
    vel_data = torch.zeros((b, p, t, j,k)).to(motion.device)#b,p,T,J,3
    vel_data[:,:,1:,:,:] = (torch.roll(motion, shifts=-1, dims=2) - motion)[:,:,:-1,:,:]#
    data = torch.cat((motion, vel_data), dim=-1)#B,P,T,J,6
    data=data.transpose(1,2)#B,T,P,J,6
            
    camera_vel = data[:, 1:t, :, :, 3:].mean(dim=(1, 2, 3)) # B, 3
    data[..., 3:] -= camera_vel[:, None, None, None]
    data[..., :3] = data[:, 0:1, :, :, :3] + data[..., 3:].cumsum(dim=1)
    
    data=data.transpose(1,2)[...,:3].reshape(b,p,t,jk)#B,P,T,jk
    
    return data[:,:,:t_in],data[:,:,t_in:]


def getRandomRotatePoseTransform(joints_input, joints_target):
    """Random Y-axis rotation data augmentation"""
    K=3
    B, P, T_in,JK = joints_input.shape
    _,_,T_out,_=joints_target.shape
    J=JK//K
    
    joints_input=joints_input.reshape(B,P,T_in,J,K)#B,P,T,J,K
    joints_target=joints_target.reshape(B,P,T_out,J,K)#B,P,T,J,K
    
    angles = torch.deg2rad(torch.rand(B)*360)

    rotation_matrix = torch.zeros(B, 3, 3).to(joints_input.device)
    rotation_matrix[:,1,1] = 1
    rotation_matrix[:,0,0] = torch.cos(angles)
    rotation_matrix[:,0,2] = torch.sin(angles)
    rotation_matrix[:,2,0] = -torch.sin(angles)
    rotation_matrix[:,2,2] = torch.cos(angles)

    joints_input = torch.bmm(joints_input.reshape(B, -1, 3).float(), rotation_matrix)
    joints_input = joints_input.reshape(B,P,T_in,JK)
    
    joints_target = torch.bmm(joints_target.reshape(B, -1, 3).float(), rotation_matrix)
    joints_target = joints_target.reshape(B,P,T_out,JK)
    return joints_input,joints_target

def update_metric(metric_dict,metric,value,iter):
    if not hasattr(metric_dict, metric):
        setattr(metric_dict, metric, edict())
    
    metric_dict=getattr(metric_dict, metric)
    
    if not hasattr(metric_dict,'val'):
        setattr(metric_dict, 'val', value)
        setattr(metric_dict, 'iter', iter)
        setattr(metric_dict, 'avg', value.mean())
    else:
        if getattr(metric_dict, 'avg')>value.mean():
            setattr(metric_dict, 'val', value)
            setattr(metric_dict, 'iter', iter)
            setattr(metric_dict, 'avg', value.mean())


class AverageMeter(object):
    """Keeps track of a running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
            
def getRandomPermuteOrder(joints_input, joints_target):
    """Random person permutation for order invariance"""
    K=3
    B,N,F_in,JK=joints_input.shape
    _,_,F_out,_=joints_target.shape
    J=JK//K
    perm = torch.argsort(torch.rand(B, N), dim=-1).reshape(B, N)
    idx = torch.arange(B).unsqueeze(-1)
    
    joints_input = joints_input.view(B, N, F_in, J, K)[idx, perm]
    joints_input = joints_input.reshape(B, N, F_in, JK) 
    
    joints_target = joints_target.view(B, N, F_out, J, K)[idx, perm]
    joints_target = joints_target.reshape(B, N, F_out, JK)
    return joints_input,joints_target

def _denormalize_flow_samples_stack(samples_k, motion_input, config, motion_input_norm=None, mean=None):
    """
    samples_k: [B, K, P, T_pred, C] flow residuals from FlowWrapper.sample.
    Returns absolute joint coords.
    """
    b, k, p, t, c = samples_k.shape
    flat = samples_k.reshape(b * k, p, t, c)
    if config.normalization:
        t_his = motion_input_norm.shape[2]
        # norm_way=='first' yields mean [b,1,1,1,3]; denorm batching needs [b,p,1,1,3] like way=='all'.
        if mean.shape[1] == 1 and p > 1:
            mean = mean.expand(b, p, -1, -1, -1)
        inp_exp = (
            motion_input_norm.unsqueeze(1)
            .expand(-1, k, -1, -1, -1)
            .contiguous()
            .reshape(b * k, p, t_his, c)
        )
        mean_exp = (
            mean.unsqueeze(1)
            .expand(-1, k, -1, -1, -1, -1)
            .contiguous()
            .reshape(b * k, p, 1, 1, 3)
        )
        out = data_denormalization(flat, inp_exp, mean_exp, config)
    else:
        offset = motion_input[:, :, -1:, :].to(config.device)
        offset_exp = offset.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(b * k, p, 1, c)
        out = flat[:, :, : config.t_pred] + offset_exp
    return out.reshape(b, k, p, config.t_pred, c)


def _select_best_of_k_masked_l2(preds_k, target, padding_mask=None):
    """Select best mode via oracle MPJPE"""
    b, k, p, t, c = preds_k.shape
    n_joint = c // 3
    pred_6d = preds_k.reshape(b, k, p, t, n_joint, 3)
    tgt_6d = target.to(pred_6d.device).reshape(b, 1, p, t, n_joint, 3)
    if padding_mask is None:
        pm = torch.ones(b, p, device=pred_6d.device, dtype=pred_6d.dtype)
    else:
        pm = torch.as_tensor(padding_mask, device=pred_6d.device, dtype=pred_6d.dtype)
        if pm.dim() == 1 and pm.shape[0] == p and b == 1:
            pm = pm.unsqueeze(0)
    expanded_mask = pm[:, None, :, None, None]
    err = torch.norm(pred_6d - tgt_6d, dim=-1) * expanded_mask
    denom = expanded_mask.sum(dim=(2, 3, 4)).clamp_min(1.0)
    err_per_mode = err.sum(dim=(2, 3, 4)) / denom
    best_idx = torch.argmin(err_per_mode, dim=1)
    return preds_k[torch.arange(b, device=pred_6d.device), best_idx]


def predict(model, motion_input, config, motion_target=None, padding_mask=None, return_all_modes=False):
    model_core = _unwrap_model(model)
    if _is_flow_wrapper(model, config):
        with torch.no_grad():
            # MoFlow-style: sample() never sees future GT; mean or best_of_k is applied on absolute joints.
            motion_input_norm, mean = None, None
            if config.normalization:
                _, motion_input_norm, mean = data_normalization(
                    motion_input, config=None, way=config.norm_way
                )

            k_eval = getattr(config, "num_samples", 6)
            agg = getattr(config, "flow_eval_agg", "mean")
            samples = model_core.sample(
                past=motion_input.to(config.device),
                num_samples=k_eval,
            )
            preds_k = _denormalize_flow_samples_stack(
                samples,
                motion_input,
                config,
                motion_input_norm,
                mean,
            )
            if return_all_modes:
                return preds_k
            if agg == "mean":
                chosen = preds_k.mean(dim=1)
            elif agg == "best_of_k":
                if motion_target is None:
                    raise ValueError(
                        "flow_eval_agg='best_of_k' needs motion_target (GT only after sampling, for mode pick)."
                    )
                chosen = _select_best_of_k_masked_l2(
                    preds_k, motion_target, padding_mask=padding_mask
                )
            else:
                raise ValueError(
                    f"Unknown flow_eval_agg: {agg!r} (use 'mean' or 'best_of_k')"
                )
        return chosen

    b,p,t,jk=motion_input.shape
    traj=motion_input.clone().reshape(b,p,t,jk//3,3)#b,p,t,j,3
    if config.normalization:
        motion_input_,motion_input,mean=data_normalization(motion_input,config=None,way=config.norm_way)
        motion_input_ = torch.matmul(config.dct_m[:, :, :config.dct_len], motion_input_.to(config.device))
    else:
        motion_input_ = motion_input.clone()
        #b,p,n,c
        motion_input_ = torch.matmul(config.dct_m[:, :, :config.dct_len], motion_input_.to(config.device))
    motion_pred = model(motion_input_.to(config.device),traj.to(config.device))
    motion_pred = torch.matmul(config.idct_m[:, :config.dct_len, :], motion_pred)#b,p,n,c，idct
    if config.normalization:
        motion_pred=data_denormalization(motion_pred,motion_input,mean,config)
    else:
        offset = motion_input[:, :,-1:].to(config.device)#b,p,1,c
        motion_pred = motion_pred[:,:, :config.t_pred] + offset#b,p,n,c
    if return_all_modes:
        num_modes = int(getattr(config, "num_samples", getattr(config, "num_modes", 1)))
        return motion_pred[:, None].expand(-1, num_modes, -1, -1, -1)
    return motion_pred

def data_denormalization(motion_pred,motion_input,mean,config=None):
    b,p,_,c = motion_pred.shape
    offset = motion_input[:, :,-1:].to(config.device)#b,p,1,c
    motion_pred = motion_pred[:,:, :config.t_pred] + offset#b,p,n,c
    #mean:b,p,1,1,3
    mean=mean.to(config.device)
    motion_pred = motion_pred.reshape(b,p,config.t_pred,-1,3)#b,p,n,j,3
    motion_pred = motion_pred + mean
    motion_pred = motion_pred.reshape(b,p,config.t_pred,-1)#b,p,n,c
    return motion_pred


def predict_backbone_deterministic(
    model,
    motion_input,
    config,
    flow_train_cache=None,
    precomputed_residual=None,
):
    """
    Deterministic prediction helper for training-time regression terms.
    - Non-flow: legacy siMLPe deterministic forward.
    - Flow: deterministic ODE path (zero init + Euler), aligned with flow sampling family.
    """
    if _is_flow_wrapper(model, config):
        model_core = _unwrap_model(model)
        b, p, _, c = motion_input.shape
        if config.normalization:
            _, motion_input_norm, mean = data_normalization(
                motion_input, config=None, way=config.norm_way
            )
        else:
            motion_input_norm, mean = None, None
        residual = precomputed_residual
        if residual is None:
            residual = model_core.sample_deterministic(
                past=motion_input.to(config.device),
                train_cache=flow_train_cache,
            )
        residual = residual.unsqueeze(1)  # [B,1,P,T,C] for shared denorm helper
        pred_abs = _denormalize_flow_samples_stack(
            residual,
            motion_input,
            config,
            motion_input_norm,
            mean,
        ).squeeze(1)
        return pred_abs
    net = model
    b, p, t, jk = motion_input.shape
    traj = motion_input.clone().reshape(b, p, t, jk // 3, 3)
    if config.normalization:
        motion_input_, motion_input, mean = data_normalization(
            motion_input, config=None, way=config.norm_way
        )
        motion_input_ = torch.matmul(
            config.dct_m[:, :, : config.dct_len], motion_input_.to(config.device)
        )
    else:
        motion_input_ = motion_input.clone()
        motion_input_ = torch.matmul(
            config.dct_m[:, :, : config.dct_len], motion_input_.to(config.device)
        )
    motion_pred = net(motion_input_.to(config.device), traj.to(config.device))
    motion_pred = torch.matmul(config.idct_m[:, : config.dct_len, :], motion_pred)
    if config.normalization:
        motion_pred = data_denormalization(motion_pred, motion_input, mean, config)
    else:
        offset = motion_input[:, :, -1:].to(config.device)
        motion_pred = motion_pred[:, :, : config.t_pred] + offset
    return motion_pred


def data_normalization(motion_input,config=None,way='all'):
    """Zero-mean normalization for pose sequences"""
    b,p,n,c = motion_input.shape
    motion_input_ = motion_input
    
    motion_input_=motion_input_.reshape(b,p,n,-1,3)
    if way=='all':
        mean=motion_input_[:,:,:1,:,:].mean(dim=3,keepdim=True)
    elif way=='first':
        mean=motion_input_[:,:1,:1,:,:].mean(dim=3,keepdim=True)
    motion_input_=motion_input_-mean
    motion_input_=motion_input_.reshape(b,p,n,-1)
    
    motion_input=motion_input.reshape(b,p,n,-1,3)
    motion_input=motion_input-mean
    motion_input=motion_input.reshape(b,p,n,-1)
    
    return motion_input_,motion_input,mean


def gen_velocity(m):
    dm = m[:, :,1:] - m[:, :,:-1]
    return dm


def regression_pose_loss(motion_pred, motion_target, padding_mask, config, b, p, n, return_terms=False):
    """Regression loss with position, velocity, root-relative and bone constraints"""
    pred = motion_pred.reshape(b, p, n, config.n_joint, 3)
    target = motion_target.reshape(b, p, n, config.n_joint, 3)
    valid_person = padding_mask.to(dtype=torch.bool, device=pred.device)

    def _masked_bp_mean(x_bp):
        # x_bp: [B, P] -> mean over valid persons
        if valid_person.any():
            return x_bp[valid_person].mean()
        return x_bp.mean()

    # Position L2
    pos_l2 = torch.norm(pred - target, dim=-1).mean(dim=(-1, -2))  # [B, P]
    pos_term = _masked_bp_mean(pos_l2)
    loss = pos_term

    # Velocity consistency
    vel_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    if config.use_relative_loss:
        dmotion_pred = gen_velocity(pred)
        dmotion_gt = gen_velocity(target)
        vel_l2 = torch.norm(dmotion_pred - dmotion_gt, dim=-1).mean(dim=(-1, -2))  # [B, P]
        vel_term = _masked_bp_mean(vel_l2)
        loss = loss + vel_term

    # Skeleton innovation: root-relative + bone (default on). Off only with --simple-regression.
    use_structural = not bool(getattr(config, "regression_like_baseline", False))

    # Root-relative consistency (APE-aligned supervision)
    rr_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    if use_structural and getattr(config, "use_root_relative_consistency", True):
        root_idx = int(getattr(config, "root_joint_idx", 0))
        pred_rel = pred - pred[:, :, :, root_idx : root_idx + 1, :]
        target_rel = target - target[:, :, :, root_idx : root_idx + 1, :]
        rr_l2 = torch.norm(pred_rel - target_rel, dim=-1).mean(dim=(-1, -2))  # [B, P]
        rr_weight = float(getattr(config, "root_relative_loss_weight", 1.0))
        rr_term = _masked_bp_mean(rr_l2)
        loss = loss + rr_weight * rr_term

    # Bone constraints: geometry accuracy + temporal smoothness
    bone_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    bone_to_gt_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    bone_temporal_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    if use_structural and getattr(config, "use_bone_length_consistency", True):
        bone_pairs = getattr(
            config,
            "bone_pairs",
            [
                (6, 0), (6, 1),
                (0, 2), (1, 3),
                (2, 4), (3, 5),
                (7, 9), (8, 10),
                (9, 11), (10, 12),
            ],
        )
        pred_bones = []
        target_bones = []
        for j0, j1 in bone_pairs:
            pred_bones.append(torch.norm(pred[:, :, :, j0, :] - pred[:, :, :, j1, :], dim=-1))
            target_bones.append(torch.norm(target[:, :, :, j0, :] - target[:, :, :, j1, :], dim=-1))
        pred_bones = torch.stack(pred_bones, dim=-1)      # [B, P, T, N_bone]
        target_bones = torch.stack(target_bones, dim=-1)  # [B, P, T, N_bone]
        # (1) Bone-to-GT: each frame bone lengths should match GT.
        bone_to_gt = torch.abs(pred_bones - target_bones).mean(dim=(-1, -2))  # [B, P]
        bone_to_gt_term = _masked_bp_mean(bone_to_gt)

        # (2) Temporal consistency: bone lengths should not jitter over time.
        if n > 1:
            pred_bone_vel = pred_bones[:, :, 1:, :] - pred_bones[:, :, :-1, :]
            bone_temporal = torch.abs(pred_bone_vel).mean(dim=(-1, -2))  # [B, P]
            bone_temporal_term = _masked_bp_mean(bone_temporal)

        w_bone_gt = float(getattr(config, "bone_length_loss_weight", 1.0))
        w_bone_temp = float(getattr(config, "bone_temporal_loss_weight", 0.5))
        bone_term = w_bone_gt * bone_to_gt_term + w_bone_temp * bone_temporal_term
        loss = loss + bone_term

    if return_terms:
        terms = {
            "pos": pos_term,
            "vel": vel_term,
            "root_relative": rr_term,
            "bone_length": bone_term,
            "bone_to_gt": bone_to_gt_term,
            "bone_temporal": bone_temporal_term,
        }
        return loss, terms
    return loss


def get_dct_matrix(N):
    """Generate DCT-II matrix and its inverse for temporal encoding"""
    dct_m = np.eye(N)
    for k in np.arange(N):
        for i in np.arange(N):
            w = np.sqrt(2 / N)
            if k == 0:
                w = np.sqrt(1 / N)
            dct_m[k, i] = w * np.cos(np.pi * (i + 1 / 2) * k / N)
    idct_m = np.linalg.inv(dct_m)
    return dct_m, idct_m

def seed_set(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
def visuaulize(data,prefix,output_dir,input_len=15,dataset='mocap'):
    for n in range(data.shape[0]):
        #B,P,T,J,K
        data_list=data[n]
        if dataset=='mocap':
            body_edges = np.array(
                [[0, 1], [1, 2], [2, 3], [0, 4],
                [4, 5], [5, 6], [0, 7], [7, 8], [7, 9], [9, 10], [10, 11], [7, 12], [12, 13], [13, 14]]
            )
        else:
            body_edges = np.array(
                [(0, 1), (1, 8), (8, 7), (7, 0),
                (0, 2), (2, 4),
                (1, 3), (3, 5),
                (7, 9), (9, 11),
                (8, 10), (10, 12),
                (6, 7), (6, 8)]
            )

        fig = plt.figure(figsize=(10, 4.5))
        ax = fig.add_subplot(111, projection='3d')

        frames = []
        frame_names=[]
        length_ = data_list.shape[1]

        for i in range(0, length_):
            ax.cla()  # Clear the previous lines
            ax.grid(False)  # Disable the grid
            for j in range(len(data_list)):
                xs = data_list[j, i, :, 0]
                ys = data_list[j, i, :, 1]
                zs = data_list[j, i, :, 2]
                ax.plot(zs, xs, ys, 'y.')
                
                plot_edge = True
                if plot_edge:
                    for edge in body_edges:
                        x = [data_list[j, i, edge[0], 0], data_list[j, i, edge[1], 0]]
                        y = [data_list[j, i, edge[0], 1], data_list[j, i, edge[1], 1]]
                        z = [data_list[j, i, edge[0], 2], data_list[j, i, edge[1], 2]]
                        if i < input_len:
                            ax.plot(z, x, y, 'green')
                        else:
                            ax.plot(z, x, y, 'blue')
                
                ax.set_xlim3d([-2, 2])
                ax.set_ylim3d([-2, 2])
                ax.set_zlim3d([-0, 2])
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_zlabel("z")
            
            buf = BytesIO()
            plt.savefig(buf, format='png')
            buf.seek(0)
            frames.append(imageio.imread(buf))
            buf.close()
            i += 1

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        imageio.mimsave(f'./{output_dir}/{prefix}_{n}.gif', frames, duration=0.1)

        for frame_filename in frame_names:
            os.remove(frame_filename)
            
def paixu_person(motion_input,motion_target):
    b,p,t_in,jk=motion_input.shape
    b,p,t_out,jk=motion_target.shape
    k=3
    j=jk//k
    motion_input=motion_input.reshape(b,p,t_in,j,k)
    motion_target=motion_target.reshape(b,p,t_out,j,k)
    
    first_distance=compute_distances_hierarchical(motion_input)
    motion_input,sorted_indices_input=sort_tensor_by_distance(first_distance,motion_input)
    motion_target,sorted_indices_target=sort_tensor_by_distance(first_distance,motion_target)
    assert torch.equal(sorted_indices_input,sorted_indices_target)
    sorted_indices=sorted_indices_input
    
    motion_input=motion_input.reshape(b,p,t_in,jk)
    motion_target=motion_target.reshape(b,p,t_out,jk)
    return motion_input,motion_target,sorted_indices
