import copy

from torch import nn
import torch.nn.functional as F
from .mlp import MLPblock, build_mlps, zero_module
from einops.layers.torch import Rearrange
import torch


class JointJointMix(nn.Module):
    """Zero-initialized per-joint feature mixing"""

    def __init__(self, n_joint: int, d_model: int):
        super().__init__()
        self.n_joint = n_joint
        self.d_model = d_model
        self.mix_feat = zero_module(nn.Linear(n_joint, n_joint))
        self.mix_coord = zero_module(nn.Linear(n_joint, n_joint))

    def forward(self, x):
        # x: [B, P, J, D, T]
        y = x.permute(0, 1, 3, 4, 2).contiguous()
        if x.shape[3] == self.d_model:
            out = self.mix_feat(y)
        else:
            out = self.mix_coord(y)
        return x + out.permute(0, 1, 4, 2, 3).contiguous()


class LevelwiseMotionJointInteraction(nn.Module):
    """Motion-joint bidirectional feature interaction with gated fusion"""

    def __init__(self, d_model: int, reduction: int = 2):
        super().__init__()
        hidden_dim = max(d_model // reduction, 8)
        self.joint_to_motion_gate = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.joint_to_motion_hidden = nn.Linear(d_model * 2, d_model)
        self.joint_to_motion_out = nn.Linear(d_model, d_model)

        self.motion_to_joint_gate = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.motion_to_joint_hidden = nn.Linear(d_model * 2, d_model)
        self.motion_to_joint_out = nn.Linear(d_model, d_model)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.joint_to_motion_out.weight, gain=1e-8)
        nn.init.constant_(self.joint_to_motion_out.bias, 0)
        nn.init.xavier_uniform_(self.motion_to_joint_out.weight, gain=1e-8)
        nn.init.constant_(self.motion_to_joint_out.bias, 0)

    def forward(self, motion_feat, joint_feat, joint_latent):
        # motion_feat/joint_feat: [B, P, D, T]; joint_latent: [B, P, J, D, T].
        motion = motion_feat.permute(0, 1, 3, 2).contiguous()
        joint = joint_feat.permute(0, 1, 3, 2).contiguous()
        diff = motion - joint
        j2m_gate = torch.sigmoid(
            self.joint_to_motion_gate(torch.cat([motion, joint, diff, motion * joint], dim=-1))
        )
        j2m_delta = self.joint_to_motion_hidden(torch.cat([joint, diff], dim=-1))
        j2m_delta = self.joint_to_motion_out(F.silu(j2m_delta)) * j2m_gate
        motion_out = motion_feat + j2m_delta.permute(0, 1, 3, 2).contiguous()

        joint_local = joint_latent.permute(0, 1, 2, 4, 3).contiguous()
        motion_local = motion.unsqueeze(2).expand(-1, -1, joint_local.shape[2], -1, -1)
        local_diff = motion_local - joint_local
        m2j_gate = torch.sigmoid(
            self.motion_to_joint_gate(
                torch.cat(
                    [joint_local, motion_local, local_diff, joint_local * motion_local],
                    dim=-1,
                )
            )
        )
        m2j_delta = self.motion_to_joint_hidden(torch.cat([motion_local, local_diff], dim=-1))
        m2j_delta = self.motion_to_joint_out(F.silu(m2j_delta)) * m2j_gate
        joint_out = joint_latent + m2j_delta.permute(0, 1, 2, 4, 3).contiguous()
        return motion_out, joint_out


def cal_proximity(traj):
    """Compute pairwise distance between person root positions"""
    traj = traj[:, :, :, 0, :].transpose(1, 2)
    distances = torch.sqrt(torch.sum((traj.unsqueeze(3) - traj.unsqueeze(2)) ** 2, dim=-1))
    return distances


def compute_distances_hierarchical_normalization(positions, zero_score=True):
    """Compute normalized pairwise distances for social context"""
    positions = positions[:, :, :, 0, :]
    B, P, T, K = positions.size()
    centroid = positions.mean(dim=1, keepdim=True)
    normalized_positions = positions - centroid
    positions_exp1 = normalized_positions.unsqueeze(2)
    positions_exp2 = normalized_positions.unsqueeze(1)
    dist = torch.norm(positions_exp1 - positions_exp2, dim=-1)
    distances = dist.permute(0, 3, 1, 2)
    if zero_score:
        mean_distances = distances.mean(dim=(2, 3), keepdim=True)
        std_distances = distances.std(dim=(2, 3), keepdim=True)
        standardized_distances = (distances - mean_distances) / (std_distances + 1e-8)
    else:
        standardized_distances = distances
    return standardized_distances


def compute_distances_hierarchical(positions):
    """Compute pairwise distances for person ordering (PIPS)"""
    positions = positions[:, :, :, 0, :]
    B, P, T, K = positions.size()
    centroid = positions.mean(dim=1, keepdim=True)
    normalized_positions = positions - centroid
    positions_exp1 = normalized_positions.unsqueeze(2)
    positions_exp2 = normalized_positions.unsqueeze(1)
    dist = torch.norm(positions_exp1 - positions_exp2, dim=-1)
    distances = dist.permute(0, 3, 1, 2)
    first_distance = distances[:, 0, :, :]
    first_distance = torch.sum(first_distance, dim=-1)
    return first_distance


def sort_tensor_by_distance(first_distance, tensor_to_sort):
    _, sorted_indices = torch.sort(first_distance, dim=-1, descending=False)
    sorted_tensor = torch.empty_like(tensor_to_sort)
    B = tensor_to_sort.shape[0]
    for b in range(B):
        for p_new, p_old in enumerate(sorted_indices[b]):
            sorted_tensor[b, p_new] = tensor_to_sort[b, p_old]
    return sorted_tensor, sorted_indices


def inverse_sort_tensor(sorted_tensor, sorted_indices):
    B, P = sorted_tensor.shape[:2]
    original_tensor = torch.empty_like(sorted_tensor)
    inverse_indices = torch.empty_like(sorted_indices)
    for b in range(B):
        inverse_indices[b, sorted_indices[b]] = torch.arange(P).to(sorted_indices.device)
    for b in range(B):
        for p_new, p_original in enumerate(inverse_indices[b]):
            original_tensor[b, p_new] = sorted_tensor[b, p_original]
    return original_tensor


class siMLPe(nn.Module):
    """
    Two-stage architecture + outer rectified-flow matching.
    """

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        super(siMLPe, self).__init__()
        self.two_stage = True
        self.arr0 = Rearrange('b p n d -> b p d n')
        self.arr1 = Rearrange('b p d n -> b p n d')

        d_model = self.config.motion.dim
        hidden_dim = self.config.motion_mlp.hidden_dim
        n_joint = int(config.n_joint)

        # ============ Stage1 Configuration ============
        s1_config = copy.deepcopy(self.config.motion_mlp)
        total_motion_layers = int(self.config.motion_mlp.num_layers)
        total_global_layers = int(
            getattr(self.config.motion_mlp, "num_global_layers", 4)
        )
        stage1_ratio = float(getattr(self.config, "stage1_layer_ratio", 1.0 / 3.0))
        if not 0.0 < stage1_ratio < 1.0:
            raise ValueError("stage1_layer_ratio must be between 0 and 1")
        s1_config.num_layers = max(1, int(total_motion_layers * stage1_ratio))
        s1_config.num_global_layers = max(
            1, int(total_global_layers * stage1_ratio)
        )
        # Stage1 doesn't use dynamic CI (t=None always)
        s1_config.ci_t_min_weight = 1.0
        s1_config.ci_t_max_weight = 1.0
        s1_config.ci_t_power = 1.0

        # Stage1 Motion branch
        self.motion_fc_in = (
            nn.Linear(self.config.motion.input_length_dct, self.config.motion.input_length_dct)
            if config.motion_fc_in.temporal_fc
            else nn.Linear(d_model, d_model)
        )
        self.stage1_motion_mlp = build_mlps(s1_config)

        # Stage1 Joint branch: joint-fea → MLP
        self.joint_in_proj = nn.Linear(3, hidden_dim)
        n_joint_layers_s1 = max(1, s1_config.num_layers)
        self.stage1_joint_mlp = nn.Sequential(
            *[
                MLPblock(
                    dim=hidden_dim,
                    seq=s1_config.seq_len,
                    use_norm=s1_config.with_normalization,
                    use_spatial_fc=s1_config.spatial_fc_only,
                    layernorm_axis=s1_config.norm_axis,
                )
                for _ in range(n_joint_layers_s1)
            ]
        )
        self.stage1_joint_mix = JointJointMix(n_joint, hidden_dim)
        self.stage1_joint_agg_proj = nn.Linear(n_joint * hidden_dim, hidden_dim)
        
        # Stage1 fusion: motion + joint → y_pred_coarse
        self.stage1_fusion_proj = nn.Linear(d_model * 2, d_model)
        self.use_levelwise_mj_interaction = bool(
            getattr(config, "use_levelwise_mj_interaction", getattr(config, "use_dynamic_mj_fusion", True))
        )
        self.stage1_levelwise_interactions = (
            nn.ModuleList(
                [
                    LevelwiseMotionJointInteraction(d_model)
                    for _ in range(int(getattr(s1_config, "interaction_interval", 4)))
                ]
            )
            if self.use_levelwise_mj_interaction
            else None
        )
        self.motion_fc_out_coarse = nn.Linear(d_model, d_model)

        # ============ Stage2 Configuration ============
        s2_config = copy.deepcopy(self.config.motion_mlp)
        s2_config.num_layers = max(
            1, int(total_motion_layers * (1.0 - stage1_ratio))
        )
        s2_config.num_global_layers = max(
            1, int(total_global_layers * (1.0 - stage1_ratio))
        )
        # Stage2 uses dynamic CI (time-conditioned FiLM gating; distance ungated)
        s2_config.ci_t_min_weight = float(getattr(self.config, "ci_t_min_weight", 0.6))
        s2_config.ci_t_max_weight = float(getattr(self.config, "ci_t_max_weight", 1.0))
        s2_config.ci_t_power = float(getattr(self.config, "ci_t_power", 1.5))

        # Stage2 condition encoder: (y_t, t) → flow_cond
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * int(self.config.motion_mlp.seq_len)),
        )
        t_pred = getattr(self.config, "t_pred", self.config.motion.target_length_train)
        self.flow_cond_mlp = nn.Sequential(
            nn.Linear(int(t_pred) * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * int(self.config.motion_mlp.seq_len)),
        )
        self.stage2_condition_encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_norm = nn.LayerNorm(d_model)

        # Stage2 fusion: y_pred_coarse + flow_cond → fused_input
        self.stage2_fusion_proj = nn.Linear(d_model * 2, d_model)

        # Attention-CI: distance-guided cross-person attention
        self.use_attention_ci = bool(getattr(config, "use_attention_ci", True))
        if self.use_attention_ci:
            self.stage2_attn_ci = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=3, batch_first=True  # 3 heads (45 % 3 == 0)
            )
            self.attn_norm = nn.LayerNorm(d_model)

        # Stage2 Motion branch
        self.stage2_motion_refiner = build_mlps(s2_config)

        # Stage2 Joint branch: past + coarse future 3D -> MLP
        n_joint_layers_s2 = max(1, s2_config.num_layers)
        self.stage2_joint_mlp = nn.Sequential(
            *[
                MLPblock(
                    dim=hidden_dim,
                    seq=s2_config.seq_len,
                    use_norm=s2_config.with_normalization,
                    use_spatial_fc=s2_config.spatial_fc_only,
                    layernorm_axis=s2_config.norm_axis,
                )
                for _ in range(n_joint_layers_s2)
            ]
        )
        self.stage2_joint_mix = JointJointMix(n_joint, hidden_dim)
        self.stage2_joint_agg_proj = nn.Linear(n_joint * hidden_dim, hidden_dim)

        # Stage2 merge: motion + joint → residual
        self.stage2_merge_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            zero_module(nn.Linear(d_model, d_model)),
        )
        self.stage2_levelwise_interactions = (
            nn.ModuleList(
                [
                    LevelwiseMotionJointInteraction(d_model)
                    for _ in range(int(getattr(s2_config, "interaction_interval", 4)))
                ]
            )
            if self.use_levelwise_mj_interaction
            else None
        )

        # Scheme A decoder: K × (feature MLP + output Linear), baseline-aligned diversity
        self.use_flow = bool(getattr(config, "use_flow", False))
        self.num_heads = int(getattr(config, "num_samples", 1)) if self.use_flow else 1
        # Decoder diversity: K heads only (flow noise supplies K modes).
        self.mode_noise_std = 0.0

        if self.num_heads > 1:
            self.head_feature_updates = nn.ModuleList([
                MLPblock(
                    dim=d_model,
                    seq=int(self.config.motion_mlp.seq_len),
                    use_norm=self.config.motion_mlp.with_normalization,
                    use_spatial_fc=self.config.motion_mlp.spatial_fc_only,
                    layernorm_axis=self.config.motion_mlp.norm_axis,
                )
                for _ in range(self.num_heads)
            ])
            self.motion_fc_out_heads = nn.ModuleList([
                zero_module(nn.Linear(d_model, d_model))
                for _ in range(self.num_heads)
            ])
        else:
            self.motion_fc_out_final = zero_module(nn.Linear(d_model, d_model))
            self.head_feature_updates = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.motion_fc_out_coarse.weight, gain=1e-8)
        nn.init.constant_(self.motion_fc_out_coarse.bias, 0)
        if self.num_heads > 1:
            for head_fc in self.motion_fc_out_heads:
                nn.init.xavier_uniform_(head_fc.weight, gain=1e-8)
                nn.init.constant_(head_fc.bias, 0)

    def _ci_time(self, t):
        if not getattr(self.config, "use_dynamic_ci", True):
            return None
        return t

    def _build_stage2_joint_traj(self, traj_input, coarse_pred_joints):
        """
        Use the last nt frames for the joint MLP (recent past + coarse future).
        """
        nt = int(self.config.motion_mlp.seq_len)
        past_last = traj_input[:, :, -1:, :, :]
        coarse_abs = past_last + coarse_pred_joints
        full = torch.cat([traj_input, coarse_abs], dim=2)
        t_full = full.shape[2]
        if t_full >= nt:
            return full[:, :, -nt:]
        pad = nt - t_full
        last = full[:, :, -1:].expand(-1, -1, pad, -1, -1)
        return torch.cat([full, last], dim=2)

    def _encode_joint_branch(self, traj, joint_mlp, joint_mix, joint_agg_proj):
        """
        Encode joint trajectory [B,P,T,J,3] -> [B,P,D,T].
        """
        b, p, _t_in, jn, _k = traj.shape
        nt = int(self.config.motion_mlp.seq_len)
        d_h = self.config.motion_mlp.hidden_dim

        x = traj[:, :, -nt:].float() if traj.shape[2] > nt else traj[:, :, :nt].float()
        x = self.joint_in_proj(x)
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x_reshaped = x.view(b * p * jn, 1, d_h, nt)
        x_processed = joint_mlp(x_reshaped)
        x = x_processed.view(b, p, jn, d_h, nt)
        x = joint_mix(x)
        x = x.permute(0, 1, 4, 2, 3).contiguous().reshape(b, p, nt, jn * d_h)
        x = joint_agg_proj(x).permute(0, 1, 3, 2).contiguous()
        return x

    @staticmethod
    def _chunk_bounds(num_items, num_chunks, chunk_idx):
        start = int(num_items) * int(chunk_idx) // int(num_chunks)
        end = int(num_items) * int(chunk_idx + 1) // int(num_chunks)
        return start, end

    def _init_joint_latent(self, traj):
        b, p, _t_in, jn, _k = traj.shape
        nt = int(self.config.motion_mlp.seq_len)
        d_h = self.config.motion_mlp.hidden_dim

        if traj.shape[2] >= nt:
            x = traj[:, :, -nt:].float()
        else:
            pad = nt - traj.shape[2]
            last = traj[:, :, -1:].expand(-1, -1, pad, -1, -1)
            x = torch.cat([traj, last], dim=2).float()
        x = self.joint_in_proj(x)
        return x.permute(0, 1, 3, 4, 2).contiguous().reshape(b, p, jn, d_h, nt)

    @staticmethod
    def _aggregate_joint_latent(joint_latent, joint_mix, joint_agg_proj):
        b, p, jn, d_h, nt = joint_latent.shape
        joint_latent = joint_mix(joint_latent)
        joint_feat = (
            joint_latent.permute(0, 1, 4, 2, 3)
            .contiguous()
            .reshape(b, p, nt, jn * d_h)
        )
        joint_feat = joint_agg_proj(joint_feat).permute(0, 1, 3, 2).contiguous()
        return joint_latent, joint_feat

    @staticmethod
    def _run_motion_level(motion_mlp, x, x_global, distances, level_idx, t=None):
        b, p, d, t_len = x.shape
        ci_gate = motion_mlp._make_ci_gate(t, b, x.device, x.dtype)
        local_start = motion_mlp.a * level_idx
        local_end = local_start + motion_mlp.a
        for local_layer in motion_mlp.local_mlps[local_start:local_end]:
            x = local_layer(x)

        has_global = len(motion_mlp.global_mlps) > 0
        if has_global and x_global.shape[-1] == motion_mlp.global_mlps[0].fc0.fc.in_features:
            global_start = motion_mlp.b * level_idx
            global_end = global_start + motion_mlp.b
            for global_layer in motion_mlp.global_mlps[global_start:global_end]:
                x_global = global_layer(x_global)

            if level_idx < len(motion_mlp.stylization_blocks):
                x_new, x_global_new = motion_mlp.stylization_blocks[level_idx](
                    x, x_global, distances, ci_gate=ci_gate
                )
                x = x + x_new
                x_global = x_global + x_global_new
        return x, x_global

    def _run_joint_level(self, joint_latent, joint_mlp, level_idx, num_levels):
        b, p, jn, d_h, nt = joint_latent.shape
        start, end = self._chunk_bounds(len(joint_mlp), num_levels, level_idx)
        if end <= start:
            return joint_latent
        x = joint_latent.reshape(b * p * jn, 1, d_h, nt)
        for joint_layer in joint_mlp[start:end]:
            x = joint_layer(x)
        return x.reshape(b, p, jn, d_h, nt)

    def _forward_motion_joint_levelwise(
        self,
        motion_feat,
        distances,
        traj,
        motion_mlp,
        joint_mlp,
        joint_mix,
        joint_agg_proj,
        interactions,
        t=None,
    ):
        """Run motion and joint branches with bidirectional interaction after each level."""
        if interactions is None:
            motion_feat = motion_mlp(motion_feat, distances, t=self._ci_time(t))
            joint_feat = self._encode_joint_branch(traj, joint_mlp, joint_mix, joint_agg_proj)
            return motion_feat, joint_feat

        b, p, d, t_len = motion_feat.shape
        joint_latent = self._init_joint_latent(traj)
        motion_global = motion_feat.transpose(1, 2).flatten(-2)
        num_levels = len(interactions)
        ci_t = self._ci_time(t)

        for level_idx, interaction in enumerate(interactions):
            motion_feat, motion_global = self._run_motion_level(
                motion_mlp, motion_feat, motion_global, distances, level_idx, t=ci_t
            )
            joint_latent = self._run_joint_level(
                joint_latent, joint_mlp, level_idx, num_levels
            )
            joint_latent, joint_feat = self._aggregate_joint_latent(
                joint_latent, joint_mix, joint_agg_proj
            )
            motion_feat, joint_latent = interaction(motion_feat, joint_feat, joint_latent)

        if motion_mlp.alpha != 0 and motion_global.shape[-1] == d * p:
            global_mix = motion_mlp.alpha * motion_global.reshape(
                b, d, p, t_len
            ).transpose(1, 2)
            # Match TransMLP: gate α·x_global with the same FiLM schedule.
            ci_gate = motion_mlp._make_ci_gate(
                ci_t, b, motion_feat.device, motion_feat.dtype
            )
            if ci_gate is not None:
                motion_feat = motion_feat + global_mix * ci_gate
            else:
                motion_feat = motion_feat + global_mix

        joint_latent, joint_feat = self._aggregate_joint_latent(
            joint_latent, joint_mix, joint_agg_proj
        )
        return motion_feat, joint_feat

    @staticmethod
    def _fuse_concat(feats_a, feats_b, fusion_proj):
        fused = fusion_proj(
            torch.cat([feats_a, feats_b], dim=2).permute(0, 1, 3, 2)
        )
        return fused.permute(0, 1, 3, 2).contiguous()

    def _decode_head(self, feat_final, head_idx):
        """One mode head: MLPblock → Linear → [B,P,T,D]. feat_final: [B,P,D,T]."""
        head_feats = self.head_feature_updates[head_idx](feat_final)
        return self.motion_fc_out_heads[head_idx](self.arr1(head_feats))

    def decode_all_heads(self, feat_final):
        """Decode every mode head on shared feat_final. Returns [B,K,P,T,D] (DCT coeffs)."""
        if self.num_heads <= 1:
            out = self.motion_fc_out_final(self.arr1(feat_final))
            return out.unsqueeze(1)
        outs = [self._decode_head(feat_final, hi) for hi in range(self.num_heads)]
        return torch.stack(outs, dim=1)

    def _decode_motion_output(self, feat_final, mode_idx):
        """
        K multimodal heads on shared feat_final [B,P,D,T].
        Each head: head_feature_updates → motion_fc_out_heads.
        """
        if self.num_heads <= 1:
            return self.motion_fc_out_final(self.arr1(feat_final))
        if mode_idx is None:
            raise ValueError("mode_idx must be provided when num_heads > 1")
        if isinstance(mode_idx, torch.Tensor):
            if mode_idx.numel() > 1:
                mode_idx = mode_idx.to(
                    device=feat_final.device, dtype=torch.long
                ).reshape(-1)
                if mode_idx.numel() != feat_final.shape[0]:
                    raise ValueError(
                        "mode_idx batch size must match feat_final batch size"
                    )

                decoded_groups = []
                original_indices = []
                for head_idx in range(self.num_heads):
                    indices = torch.nonzero(
                        mode_idx == head_idx, as_tuple=False
                    ).flatten()
                    if indices.numel() == 0:
                        continue
                    decoded_groups.append(
                        self._decode_head(
                            feat_final.index_select(0, indices), head_idx
                        )
                    )
                    original_indices.append(indices)

                if not decoded_groups:
                    raise ValueError("mode_idx contains no valid decoder-head indices")
                grouped_indices = torch.cat(original_indices, dim=0)
                if grouped_indices.numel() != feat_final.shape[0]:
                    raise ValueError(
                        f"mode_idx values must be in [0, {self.num_heads - 1}]"
                    )
                restore_order = torch.argsort(grouped_indices)
                return torch.cat(decoded_groups, dim=0).index_select(
                    0, restore_order
                )
            mode_idx = int(mode_idx.item())
        return self._decode_head(feat_final, mode_idx)

    def _apply_idct(self, dct_feats):
        """Map DCT motion features [B,P,T,C] to time-domain 3D coeffs (same as flow_wrapper)."""
        idct_m = getattr(self.config, "idct_m", None)
        if idct_m is None:
            return dct_feats
        dct_len = int(getattr(self.config, "dct_len", dct_feats.shape[2]))
        if idct_m.dim() == 3:
            return torch.matmul(idct_m[:, :dct_len, :], dct_feats)
        return torch.matmul(idct_m[:dct_len].T, dct_feats)

    def _effective_t_pred(self, nt=None):
        """Future horizon in 3D residual space."""
        if nt is None:
            nt = int(self.config.motion_mlp.seq_len)
        return min(int(getattr(self.config, "t_pred", nt)), nt)

    @staticmethod
    def _pad_distances_to_nt(distances, nt):
        """Pad [B, T_eff, P, P] to [B, nt, P, P] by repeating the last valid frame."""
        t_eff = distances.shape[1]
        if t_eff >= nt:
            return distances[:, :nt]
        pad_t = nt - t_eff
        last = distances[:, -1:].expand(-1, pad_t, -1, -1)
        return torch.cat([distances, last], dim=1)

    def _coarse_3d_from_course(self, y_pred_course, t_pred=None):
        """
        Stage1 coarse trajectory in 3D residual space.
        """
        b, p, _, _ = y_pred_course.shape
        jn = int(self.config.n_joint)
        nt = int(self.config.motion_mlp.seq_len)
        if t_pred is None:
            t_pred = self._effective_t_pred(nt)

        course_dct = self.motion_fc_out_coarse(self.arr1(y_pred_course))
        course_3d = self._apply_idct(course_dct)[:, :, :t_pred]
        return course_3d.reshape(b, p, t_pred, jn, 3)

    def coarse_joints_from_stage1(self, stage1, t_pred=None):
        """3D coarse joints [B,P,t_pred,J,3] from cached Stage1 (for joint branch / aux)."""
        if "coarse_pred_joints" in stage1:
            out = stage1["coarse_pred_joints"]
            if t_pred is not None:
                return out[:, :, :t_pred]
            return out
        return self._coarse_3d_from_course(
            stage1["y_pred_course"], t_pred=t_pred or stage1.get("t_eff")
        )

    def _build_flow_condition(self, y_pred_course, t, y_flow, b, p, d, nt):
        cond_noise_time = torch.zeros_like(y_pred_course)
        if t is not None:
            te = self.time_mlp(t.reshape(-1, 1).float()).to(dtype=y_pred_course.dtype)
            cond_noise_time = cond_noise_time + te.view(b, 1, d, nt)
        if y_flow is not None:
            ye = self.flow_cond_mlp(y_flow.reshape(b * p, -1).float()).to(
                dtype=y_pred_course.dtype
            )
            cond_noise_time = cond_noise_time + ye.view(b, p, d, nt)
        feat_cond = self.stage2_condition_encoder(
            cond_noise_time.permute(0, 1, 3, 2)
        ).permute(0, 1, 3, 2)
        feat_cond = self.cond_norm(feat_cond.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        return feat_cond

    def _apply_attention_ci(self, feat, distances_future, t_eff=None):
        """
        Distance-guided Attention-CI on [B,P,D,T].
        """
        b, p, d, nt = feat.shape
        if t_eff is None:
            t_eff = self._effective_t_pred(nt)
        t_eff = min(int(t_eff), nt)
        attn_in = feat.permute(0, 3, 1, 2).contiguous()
        if t_eff <= 0:
            return feat
        attn_slice = attn_in[:, :t_eff].reshape(b * t_eff, p, d)
        dist_pp = distances_future[:, :t_eff].reshape(b * t_eff, p, p)
        aff = F.softmax(-dist_pp.float(), dim=-1)
        social_ctx = torch.bmm(aff, attn_slice)
        attn_q = attn_slice + social_ctx
        attn_out, _ = self.stage2_attn_ci(attn_q, attn_slice, attn_slice)
        attn_slice = self.attn_norm(attn_slice + attn_out)
        attn_in = attn_in.clone()
        attn_in[:, :t_eff] = attn_slice.view(b, t_eff, p, d)
        return attn_in.permute(0, 2, 3, 1).contiguous()



    def forward_stage1(self, motion_input, traj):
        """Stage1 coarse prediction"""
        b, p, nt, d = motion_input.shape
        jn = int(self.config.n_joint)
        
        distances = compute_distances_hierarchical_normalization(traj, zero_score=False)

        # Motion branch: motion-fea
        m_feats_s1 = self.arr0(self.motion_fc_in(motion_input))
        m_feats_s1, j_feats_s1 = self._forward_motion_joint_levelwise(
            m_feats_s1,
            distances,
            traj,
            self.stage1_motion_mlp,
            self.stage1_joint_mlp,
            self.stage1_joint_mix,
            self.stage1_joint_agg_proj,
            self.stage1_levelwise_interactions,
            t=None,
        )
        
        # Joint branch: joint-fea → MLP
        # Fusion: motion + joint → y_pred_coarse (DCT space)
        y_pred_course = self._fuse_concat(
            m_feats_s1,
            j_feats_s1,
            self.stage1_fusion_proj,
        )

        # Social layout from coarse future (t_pred frames only); pad distance graph to nt.
        t_eff = self._effective_t_pred(nt)
        course_coords = self._coarse_3d_from_course(y_pred_course, t_pred=t_eff)
        distances_future = self._pad_distances_to_nt(
            compute_distances_hierarchical_normalization(course_coords, zero_score=False),
            nt,
        )

        return {
            "y_pred_course": y_pred_course,
            "coarse_pred_joints": course_coords,
            "distances_future": distances_future,
            "traj_input": traj,
            "nt": nt,
            "d": d,
            "t_eff": t_eff,
        }

    @staticmethod
    def expand_stage1(stage1, repeat):
        """Broadcast Stage1 tensors from [B,...] to [B*repeat,...] for K flow modes."""
        if repeat <= 1:
            return stage1
        out = {}
        for key, val in stage1.items():
            if key in ("nt", "d", "t_eff"):
                out[key] = val
                continue
            out[key] = val.unsqueeze(1).expand(-1, repeat, *val.shape[1:]).reshape(
                val.shape[0] * repeat, *val.shape[1:]
            )
        return out

    def forward_stage2_features(self, stage1, t=None, y_flow=None):
        """Stage2 trunk only: shared feat_final [B,P,D,T] (no decoder head)."""
        y_pred_course = stage1["y_pred_course"]
        distances_future = stage1["distances_future"]
        traj_input = stage1["traj_input"]
        coarse_pred_joints = self.coarse_joints_from_stage1(stage1)
        nt = stage1["nt"]
        d = stage1["d"]
        t_eff = stage1.get("t_eff", self._effective_t_pred(nt))
        b, p = y_pred_course.shape[:2]

        feat_cond = self._build_flow_condition(y_pred_course, t, y_flow, b, p, d, nt)
        feat_motion_s2 = self._fuse_concat(y_pred_course, feat_cond, self.stage2_fusion_proj)

        if self.use_attention_ci:
            feat_motion_s2 = self._apply_attention_ci(
                feat_motion_s2, distances_future, t_eff=t_eff
            )

        joint_traj_s2 = self._build_stage2_joint_traj(traj_input, coarse_pred_joints)
        m_refined, j_refined = self._forward_motion_joint_levelwise(
            feat_motion_s2,
            distances_future,
            joint_traj_s2,
            self.stage2_motion_refiner,
            self.stage2_joint_mlp,
            self.stage2_joint_mix,
            self.stage2_joint_agg_proj,
            self.stage2_levelwise_interactions,
            t=self._ci_time(t),
        )

        delta = self._fuse_concat(
            m_refined,
            j_refined,
            self.stage2_merge_proj,
        )
        return y_pred_course + delta

    def forward_stage2(
        self,
        stage1,
        t=None,
        y_flow=None,
        mode_idx=None,
    ):
        """
        Stage2 (Fine): y_pred_course + (y_t, t)
        """
        feat_final = self.forward_stage2_features(stage1, t=t, y_flow=y_flow)
        return self._decode_motion_output(feat_final, mode_idx)

    def coarse_3d_from_stage1(self, stage1):
        """DCT coarse features from cached Stage1."""
        return self.motion_fc_out_coarse(self.arr1(stage1["y_pred_course"]))

    def forward(
        self,
        motion_input,
        traj,
        t=None,
        y_flow=None,
        return_course=False,
        stage1=None,
        mode_idx=None,
    ):
        """Full forward pass: Stage1 -> Stage2. mode_idx selects decoder head k."""
        if stage1 is None:
            stage1 = self.forward_stage1(motion_input, traj)
        out = self.forward_stage2(
            stage1,
            t=t,
            y_flow=y_flow,
            mode_idx=mode_idx,
        )
        if return_course:
            return out, self.coarse_3d_from_stage1(stage1)
        return out
