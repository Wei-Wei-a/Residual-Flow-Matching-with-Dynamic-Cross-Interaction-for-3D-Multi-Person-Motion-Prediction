import torch
from torch import nn


def _seq_delta(m):
    return m[:, :, 1:] - m[:, :, :-1]


class FullSequenceTemporalTransformer(nn.Module):
    """Transformer-based temporal refinement over past and future"""

    def __init__(
        self,
        coord_dim,
        max_seq_len,
        d_model=None,
        num_heads=3,
        num_layers=1,
        ff_mult=2.0,
        dropout=0.0,
    ):
        super().__init__()
        self.coord_dim = int(coord_dim)
        self.max_seq_len = int(max_seq_len)
        d_model = int(d_model or coord_dim)
        num_heads = int(num_heads)
        if d_model % num_heads != 0:
            num_heads = 1

        self.in_proj = (
            nn.Identity() if d_model == self.coord_dim else nn.Linear(self.coord_dim, d_model)
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=max(int(d_model * float(ff_mult)), d_model),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(num_layers))
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.coord_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=1e-8)
        nn.init.constant_(self.out_proj.bias, 0)

    def forward(self, past_abs, future_res):
        """
        past_abs: [B, P, T_his, C] absolute 3D history.
        future_res: [B, P, T_pred, C] future residual from Stage2/flow.
        """
        b, p, t_pred, c = future_res.shape
        past_abs = past_abs.to(device=future_res.device, dtype=future_res.dtype)
        past_last = past_abs[:, :, -1:, :]
        future_abs = past_last + future_res
        full_abs = torch.cat([past_abs, future_abs], dim=2)
        t_total = full_abs.shape[2]
        if t_total > self.max_seq_len:
            raise ValueError(
                f"full sequence length {t_total} exceeds transformer max_seq_len {self.max_seq_len}"
            )

        x = full_abs.reshape(b * p, t_total, c)
        h = self.in_proj(x)
        pos = self.pos_embed[:, :t_total].to(device=h.device, dtype=h.dtype)
        h = self.encoder(h + pos)
        delta = self.out_proj(self.norm(h)).reshape(b, p, t_total, c)
        future_abs = future_abs + delta[:, :, -t_pred:, :]
        return future_abs - past_last


class FlowWrapper(nn.Module):
    """Rectified flow wrapper for multi-modal trajectory prediction"""

    def __init__(self, backbone, config):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.num_samples = int(getattr(config, "num_samples", 6))
        self.sampling_steps = int(getattr(config, "flow_sampling_steps", 10))
        self.use_flow_mode_embed = bool(getattr(config, "use_flow_mode_embed", False))
        self.use_fullseq_temporal_transformer = bool(
            getattr(config, "use_fullseq_temporal_transformer", True)
        )
        if self.use_fullseq_temporal_transformer:
            coord_dim = int(getattr(config, "n_joint", config.motion.dim // 3)) * 3
            self.fullseq_temporal_refiner = FullSequenceTemporalTransformer(
                coord_dim=coord_dim,
                max_seq_len=int(config.t_his) + int(config.t_pred),
                d_model=int(getattr(config, "fullseq_transformer_dim", coord_dim)),
                num_heads=int(getattr(config, "fullseq_transformer_heads", 3)),
                num_layers=int(getattr(config, "fullseq_transformer_layers", 1)),
                ff_mult=float(getattr(config, "fullseq_transformer_ff_mult", 2.0)),
                dropout=float(getattr(config, "fullseq_transformer_dropout", 0.0)),
            )
        else:
            self.fullseq_temporal_refiner = None

        if self.use_flow_mode_embed:
            _k_train = int(getattr(config, "num_samples_train", getattr(config, "num_samples", 1)))
            k_modes = max(_k_train, self.num_samples, 1)
            c = int(config.motion.dim)
            embed_std = float(getattr(config, "flow_mode_embed_std", 0.5))
            self.mode_flow_embed = nn.Parameter(torch.zeros(k_modes, 1, 1, c))
            nn.init.normal_(self.mode_flow_embed, mean=0.0, std=embed_std)
            self.mode_embed_scale = nn.Parameter(torch.ones(1))
        else:
            self.mode_flow_embed = None
            self.mode_embed_scale = None

    def forward(
        self,
        past,
        target,
        padding_mask=None,
        num_samples=None,
        return_details=False,
        nb_iter=None,
        return_deterministic=False,
    ):
        """DDP-safe training entry point for all parameter-dependent work."""
        flow_result = self.flow_loss(
            past=past,
            target=target,
            padding_mask=padding_mask,
            num_samples=num_samples,
            return_details=return_details,
            nb_iter=nb_iter,
        )
        deterministic_residual = None
        if return_deterministic:
            details = flow_result[1] if isinstance(flow_result, tuple) else {}
            deterministic_residual = self.sample_deterministic(
                past, train_cache=details.get("_train_cache")
            )
        return flow_result, deterministic_residual

    def _mode_index(self, flat_n, k, device):
        return (torch.arange(flat_n, device=device) % k).long()

    def _multimodal_via_heads_only(self):
        return str(getattr(self.config, "flow_multimodal_mode", "heads")).lower() == "heads"

    def _num_decode_heads(self, num_samples=None):
        if num_samples is not None:
            return max(int(num_samples), 1)
        return max(
            int(
                getattr(
                    self.config,
                    "num_samples_train",
                    getattr(self.config, "num_samples", 1),
                )
            ),
            1,
        )

    def _apply_idct_motion(self, pred_dct):
        """DCT motion [B,...,T,D] -> 3D residual [B,...,t_pred,C]."""
        t_pred = self.config.t_pred
        if self.config.idct_m.dim() == 3:
            out = torch.matmul(
                self.config.idct_m[:, : self.config.dct_len, :].to(
                    device=pred_dct.device, dtype=pred_dct.dtype
                ),
                pred_dct,
            )
        else:
            out = torch.matmul(
                self.config.idct_m[: self.config.dct_len].T.to(
                    device=pred_dct.device, dtype=pred_dct.dtype
                ),
                pred_dct,
            )
        return out[..., :t_pred, :]

    def _maybe_refine_full_sequence(self, pred_res, traj_raw):
        """
        Apply the optional past+future temporal Transformer after Stage2 predicts x1.
        pred_res: [B,P,T,C] or [B,K,P,T,C] residual future in normalized/original space.
        traj_raw: [B,P,T_his,J,3] past trajectory in the same data space.
        """
        if self.fullseq_temporal_refiner is None:
            return pred_res

        history_len = min(int(self.config.t_his), int(traj_raw.shape[2]))
        traj_history = traj_raw[:, :, :history_len]

        if pred_res.dim() == 5:
            b, k, p, t_pred, c = pred_res.shape
            past_b = traj_history.shape[0]
            past_abs = traj_history.reshape(past_b, p, history_len, c)
            if past_b == b:
                past_abs = past_abs.unsqueeze(1).expand(-1, k, -1, -1, -1)
                past_abs = past_abs.reshape(b * k, p, past_abs.shape[3], c)
            elif past_b != b * k:
                raise ValueError(f"traj_raw batch {past_b} is incompatible with pred batch {b}x{k}")
            pred_flat = pred_res.reshape(b * k, p, t_pred, c)
            refined = self.fullseq_temporal_refiner(past_abs, pred_flat)
            return refined.reshape(b, k, p, t_pred, c)

        b, p, _t_pred, c = pred_res.shape
        past_abs = traj_history.reshape(b, p, history_len, c)
        return self.fullseq_temporal_refiner(past_abs, pred_res)

    def _run_backbone_feat_final(
        self,
        past_dct,
        traj_raw,
        y_flow,
        t,
        stage1=None,
    ):
        """Stage1 + Stage2 trunk -> feat_final."""
        dev = self.config.device
        b = past_dct.shape[0]
        t = self._normalize_t(t, b, y_flow.device, y_flow.dtype)
        y_flow = self._inject_mode_embed(y_flow, None)

        bb = self.backbone
        if stage1 is None:
            stage1 = bb.forward_stage1(past_dct.to(dev), traj_raw.to(dev))

        feat_final = bb.forward_stage2_features(
            stage1,
            t=t.to(dev),
            y_flow=y_flow.to(dev),
        )
        return feat_final, stage1

    def _predict_residual_all_heads(
        self,
        past_dct,
        traj_raw,
        y_flow,
        t,
        stage1=None,
    ):
        """One y_t -> shared feat_final -> K heads. Returns [B,K,P,t_pred,C] residual 3D."""
        feat_final, stage1 = self._run_backbone_feat_final(
            past_dct, traj_raw, y_flow, t, stage1=stage1
        )
        pred_dct = self.backbone.decode_all_heads(feat_final)
        b, k, p, nt, d = pred_dct.shape
        flat = b * k
        pred_flat = self._apply_idct_motion(
            pred_dct.reshape(flat, p, nt, d)
        )
        c = pred_flat.shape[-1]
        t_pred = self.config.t_pred
        pred_k = pred_flat.reshape(b, k, p, t_pred, c)
        pred_k = self._maybe_refine_full_sequence(pred_k, traj_raw)
        return pred_k, stage1

    @staticmethod
    def _best_of_k_residual_loss(pred_k, target_res, padding_mask, b, p, t_pred, n_joint):
        """Best-of-K mode selection loss"""
        gt_k = target_res.reshape(b, 1, p, t_pred, n_joint, 3)
        err = torch.norm(pred_k.reshape(b, pred_k.shape[1], p, t_pred, n_joint, 3) - gt_k, dim=-1)
        if padding_mask is not None:
            pm = padding_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1).to(
                device=err.device, dtype=err.dtype
            )
            den = pm.sum(dim=(2, 3, 4)).clamp_min(1.0) * float(t_pred * n_joint)
            per_mode = (err * pm).sum(dim=(2, 3, 4)) / den
        else:
            per_mode = err.mean(dim=(2, 3, 4))
        best_idx = torch.argmin(per_mode, dim=1)
        loss = per_mode[torch.arange(b, device=best_idx.device), best_idx].mean()
        pred_winner = pred_k[torch.arange(b, device=best_idx.device), best_idx]
        return loss, pred_winner, best_idx, per_mode

    def _inject_mode_embed(self, y_flow, mode_idx):
        """Optional per-mode bias on y_t (off by default; K noise + K heads are enough)."""
        if not self.use_flow_mode_embed or self.mode_flow_embed is None:
            return y_flow
        emb = self.mode_flow_embed[mode_idx].to(device=y_flow.device, dtype=y_flow.dtype)
        return y_flow + emb * self.mode_embed_scale

    @staticmethod
    def _mpjpe_residual_mean(pred, target_res, padding_mask, b, p, t_pred, n_joint):
        pred_r = pred.reshape(b, p, t_pred, n_joint, 3)
        tgt_r = target_res.reshape(b, p, t_pred, n_joint, 3)
        dist = torch.norm(pred_r - tgt_r, dim=-1)
        if padding_mask is not None:
            pm = padding_mask.to(device=dist.device, dtype=dist.dtype)
            den = pm.sum().clamp_min(1.0) * float(t_pred * n_joint)
            return (dist * pm.unsqueeze(-1).unsqueeze(-1)).sum() / den
        return dist.mean()

    @staticmethod
    def _per_frame_mpjpe_from_residual(pred_res, target_res, padding_mask, b, p, t_pred, n_joint):
        """Mean MPJPE per future frame [T], averaged over batch/person/joint."""
        pred = pred_res.reshape(b, p, t_pred, n_joint, 3)
        tgt = target_res.reshape(b, p, t_pred, n_joint, 3)
        dist = torch.norm(pred - tgt, dim=-1)
        if padding_mask is not None:
            pm = padding_mask.to(device=dist.device, dtype=dist.dtype).unsqueeze(-1).unsqueeze(-1)
            dist = dist * pm
            denom = pm.sum(dim=(0, 1, 3)).clamp_min(1.0)
            return dist.sum(dim=(0, 1, 3)) / denom
        return dist.mean(dim=(0, 1, 3))

    def append_per_frame_error_log(
        self,
        nb_iter,
        fine_res,
        coarse_res,
        target_res,
        padding_mask,
        b,
        p,
        t_pred,
        n_joint,
    ):
        """Append per-frame residual MPJPE to config.log_file for error diagnosis."""
        log_path = getattr(self.config, "log_file", None)
        if not log_path:
            return
        fine_pf = self._per_frame_mpjpe_from_residual(
            fine_res.detach(), target_res, padding_mask, b, p, t_pred, n_joint
        )
        lines = [
            f"[iter {nb_iter + 1}] per_frame_mpjpe(residual) fine: "
            + ", ".join(f"frame_{i}={v.item():.6f}" for i, v in enumerate(fine_pf))
        ]
        if coarse_res is not None:
            coarse_pf = self._per_frame_mpjpe_from_residual(
                coarse_res.detach(), target_res, padding_mask, b, p, t_pred, n_joint
            )
            lines.append(
                "coarse: "
                + ", ".join(f"frame_{i}={v.item():.6f}" for i, v in enumerate(coarse_pf))
            )
            diff = fine_pf - coarse_pf
            lines.append(
                "fine_minus_coarse: "
                + ", ".join(f"frame_{i}={v.item():.6f}" for i, v in enumerate(diff))
            )
        with open(log_path, "a", encoding="utf-8") as log_f:
            log_f.write("\n".join(lines) + "\n")

    def _mode_diversity_loss(self, pred_k, margin=0.05):
        """
        Repulsion among K flow modes: penalize when mode predictions collapse together.
        pred_k: [B, K, P, T, C] residual predictions before winner selection.
        """
        b, k = pred_k.shape[:2]
        if k <= 1:
            return pred_k.new_zeros(())
        flat = pred_k.reshape(b, k, -1)
        dist = torch.cdist(flat, flat, p=2)
        eye = torch.eye(k, device=dist.device, dtype=torch.bool).unsqueeze(0)
        off_diag = dist.masked_select(~eye.expand(b, -1, -1))
        if off_diag.numel() == 0:
            return pred_k.new_zeros(())
        mean_dist = off_diag.mean()
        return torch.relu(float(margin) - mean_dist)

    def _bone_residual_loss(self, pred_res, target_res, padding_mask, b, p, t_pred, n_joint):
        bone_pairs = getattr(
            self.config,
            "bone_pairs",
            [
                (6, 0), (6, 1),
                (0, 2), (1, 3),
                (2, 4), (3, 5),
                (7, 9), (8, 10),
                (9, 11), (10, 12),
            ],
        )
        pred = pred_res.reshape(b, p, t_pred, n_joint, 3)
        tgt = target_res.reshape(b, p, t_pred, n_joint, 3)
        pred_bones, tgt_bones = [], []
        for j0, j1 in bone_pairs:
            pred_bones.append(torch.norm(pred[:, :, :, j0, :] - pred[:, :, :, j1, :], dim=-1))
            tgt_bones.append(torch.norm(tgt[:, :, :, j0, :] - tgt[:, :, :, j1, :], dim=-1))
        pred_bones = torch.stack(pred_bones, dim=-1)
        tgt_bones = torch.stack(tgt_bones, dim=-1)
        bone_err = torch.abs(pred_bones - tgt_bones).mean(dim=(-1, -2))
        if padding_mask is not None:
            pm = padding_mask.to(device=bone_err.device, dtype=bone_err.dtype)
            return (bone_err * pm).sum() / pm.sum().clamp_min(1.0)
        return bone_err.mean()

    def _normalize_t(self, t, b, device, dtype):
        if not isinstance(t, torch.Tensor):
            t = torch.full((b,), float(t), device=device, dtype=dtype)
        else:
            t = t.to(device=device, dtype=dtype)
            if t.dim() == 0:
                t = t.expand(b)
            elif t.shape[0] == 1 and b > 1:
                t = t.expand(b)
            elif t.shape[0] != b:
                raise ValueError(f"flow t batch {t.shape[0]} != batch {b}")
        return t

    def _past_dct(self, past_norm):
        if self.config.dct_m.dim() == 3:
            return torch.matmul(
                self.config.dct_m[:, :, : self.config.dct_len],
                past_norm.to(self.config.device),
            )
        return torch.matmul(
            self.config.dct_m[: self.config.dct_len].to(self.config.device),
            past_norm.to(self.config.device),
        )

    def _prepare_past_context(self, past_norm, n_joint):
        """Pad history to the DCT length and build the matching joint context.
        """
        dct_len = int(self.config.dct_len)
        history = int(past_norm.shape[2])
        if history < dct_len:
            last = past_norm[:, :, -1:, :].expand(-1, -1, dct_len - history, -1)
            past_norm = torch.cat([past_norm, last], dim=2)
        elif history > dct_len:
            past_norm = past_norm[:, :, -dct_len:, :]
        b, p, context_len, c = past_norm.shape
        return past_norm, past_norm.reshape(b, p, context_len, n_joint, 3)

    def _run_backbone(
        self,
        past_dct,
        traj_raw,
        y_flow,
        t,
        mode_idx=None,
        stage1=None,
    ):
        """
        Run backbone: Stage1 (optional cache) + Stage2 decode.
        mode_idx selects the decoder head index for heads-mode multimodal decoding.
        """
        dev = self.config.device
        b = past_dct.shape[0]
        t = self._normalize_t(t, b, y_flow.device, y_flow.dtype)
        y_flow = self._inject_mode_embed(y_flow, mode_idx)

        bb = self.backbone
        if stage1 is None:
            stage1 = bb.forward_stage1(past_dct.to(dev), traj_raw.to(dev))

        pred = bb.forward_stage2(
            stage1,
            t=t.to(dev),
            y_flow=y_flow.to(dev),
            mode_idx=mode_idx,
        )
        return pred, stage1

    def _predict_residual(
        self,
        past_dct,
        traj_raw,
        y_flow,
        t,
        return_course=False,
        mode_idx=None,
        stage1=None,
    ):
        pred, stage1 = self._run_backbone(
            past_dct, traj_raw, y_flow, t, mode_idx=mode_idx, stage1=stage1
        )
        course = None
        if return_course:
            course = self.backbone.coarse_3d_from_stage1(stage1)

        if self.config.idct_m.dim() == 3:
            pred = torch.matmul(self.config.idct_m[:, : self.config.dct_len, :], pred)
            if course is not None:
                course = torch.matmul(self.config.idct_m[:, : self.config.dct_len, :], course)
        else:
            pred = torch.matmul(self.config.idct_m[: self.config.dct_len].T, pred)
            if course is not None:
                course = torch.matmul(self.config.idct_m[: self.config.dct_len].T, course)

        pred = pred[:, :, : self.config.t_pred]
        pred = self._maybe_refine_full_sequence(pred, traj_raw)
        if return_course:
            return pred, course[:, :, : self.config.t_pred]
        return pred

    def _stage1_for_modes(self, past_dct, traj_raw, k):
        """Coarse Stage1 once on [B,...], expand to [B*K,...] when k>1."""
        stage1 = self.backbone.forward_stage1(
            past_dct.to(self.config.device), traj_raw.to(self.config.device)
        )
        if k > 1:
            stage1 = self.backbone.expand_stage1(stage1, k)
        return stage1

    def _coarse_residual_from_stage1(self, stage1):
        """
        Stage1 coarse prediction in 3D residual space (shared across all K flow modes).
        Used for stage1 aux loss — no Stage2 / mode_idx required.
        """
        if "coarse_pred_joints" in stage1:
            coarse = stage1["coarse_pred_joints"][:, :, : self.config.t_pred]
            return coarse.reshape(*coarse.shape[:3], -1)

        course_dct = self.backbone.coarse_3d_from_stage1(stage1)
        dct_len = int(self.config.dct_len)
        if self.config.idct_m.dim() == 3:
            course = torch.matmul(
                self.config.idct_m[:, :dct_len, :].to(device=course_dct.device, dtype=course_dct.dtype),
                course_dct,
            )
        else:
            course = torch.matmul(
                self.config.idct_m[:dct_len].T.to(device=course_dct.device, dtype=course_dct.dtype),
                course_dct,
            )
        return course[:, :, : self.config.t_pred]

    def _data_normalization(self, x, norm_way):
        b, p, t, c = x.shape
        x_ = x.reshape(b, p, t, c // 3, 3)
        if norm_way == "all":
            mean = x_[:, :, :1, :, :].mean(dim=3, keepdim=True)
        elif norm_way == "first":
            mean = x_[:, :1, :1, :, :].mean(dim=3, keepdim=True)
        else:
            raise ValueError(f"Unknown norm_way: {norm_way}")
        x_norm = x_ - mean
        return x_norm.reshape(b, p, t, c), mean

    def _denom_one_minus_t(self, t_scalar):
        eps = float(getattr(self.config, "flow_ode_eps", 1e-4))
        return (1.0 - float(t_scalar)) + eps

    def _sample_flow_t(self, b, device, dtype):
        """Sample diffusion time t for flow matching"""
        mode = getattr(self.config, "flow_train_t_mode", "continuous")
        if mode == "discrete":
            s = int(getattr(self.config, "flow_sampling_steps", 10))
            s = max(s, 1)
            idx = torch.randint(0, s, (b,), device=device)
            return idx.to(dtype=dtype) / float(s)
        if mode == "continuous":
            sched = getattr(self.config, "flow_t_schedule", "uniform")
            if sched == "uniform":
                return torch.rand((b,), device=device, dtype=dtype)
            if sched == "beta":
                a = float(getattr(self.config, "flow_t_beta_a", 2.0))
                b_ = float(getattr(self.config, "flow_t_beta_b", 2.0))
                dist = torch.distributions.Beta(
                    torch.tensor(a, device=device, dtype=dtype),
                    torch.tensor(b_, device=device, dtype=dtype),
                )
                return dist.sample((b,)).clamp(0.0, 1.0)
            raise ValueError(f"Unknown flow_t_schedule: {sched!r}")
        raise ValueError(f"Unknown flow_train_t_mode: {mode!r}")

    def _noise_scale_train(self, target_res, t):
        b = target_res.shape[0]
        mode = getattr(self.config, "flow_noise_mode", "fixed")
        sigma = float(getattr(self.config, "flow_noise_temperature", 1.0))
        if mode == "fixed":
            return torch.full((b, 1, 1, 1), sigma, device=target_res.device, dtype=target_res.dtype)
        if mode == "match_residual":
            res_std = (
                target_res.detach()
                .reshape(b, -1)
                .std(dim=1)
                .clamp(min=float(getattr(self.config, "flow_noise_min_std", 1e-4)))
                .view(b, 1, 1, 1)
                .to(dtype=target_res.dtype)
            )
            return res_std * sigma
        raise ValueError(f"Unknown flow_noise_mode: {mode!r}")

    def _noise_scale_sample(self, past):
        b = past.shape[0]
        mode = getattr(self.config, "flow_noise_mode", "fixed")
        sigma = float(getattr(self.config, "flow_noise_temperature", 1.0))
        if mode == "fixed":
            return torch.full((b, 1, 1, 1, 1), sigma, device=past.device, dtype=past.dtype)
        if mode == "match_residual":
            dp = (past[:, :, 1:] - past[:, :, :-1]).detach()
            dp_std = (
                dp.reshape(b, -1)
                .std(dim=1)
                .clamp(min=float(getattr(self.config, "flow_noise_min_std", 1e-4)))
                .view(b, 1, 1, 1, 1)
                .to(dtype=past.dtype)
            )
            return dp_std * sigma
        raise ValueError(f"Unknown flow_noise_mode: {mode!r}")

    def flow_loss(self, past, target, padding_mask=None, num_samples=None, return_details=False, nb_iter=None):
        """
        Flow matching training loss with proper data normalization handling.
        """
        b, p, t_pred, c = target.shape
        device = target.device
        dtype = target.dtype
        k_heads = self._num_decode_heads(num_samples)
        heads_only = self._multimodal_via_heads_only()
        k_flow = 1 if heads_only else k_heads
        n_joint = c // 3

        # Keep trajectory features and residual targets in the same coordinate space.
        if getattr(self.config, "normalization", False):
            # Normalize past and target
            past_norm, mean = self._data_normalization(
                past, getattr(self.config, "norm_way", "first")
            )
            target_ = target.reshape(b, p, t_pred, n_joint, 3)
            target_norm = (target_ - mean).reshape(b, p, t_pred, c)
            
            # Compute residual in normalized space
            past_last = past_norm[:, :, -1:, :]
            target_res = target_norm - past_last
            gt_abs = target_norm
        else:
            # No normalization: use original data
            past_norm = past
            past_last = past[:, :, -1:, :]
            target_res = target - past_last
            gt_abs = target

        past_context, traj_raw = self._prepare_past_context(past_norm, n_joint)
        past_dct = self._past_dct(past_context)
        w_coarse = float(getattr(self.config, "flow_stage1_aux_loss_weight", 0.5))
        need_coarse = w_coarse > 0.0 and getattr(self.backbone, "two_stage", False)
        loss_s1 = torch.zeros((), device=device, dtype=dtype)
        w_fm_mean = float(getattr(self.config, "flow_fm_mean_weight", 0.0))
        w_bone = float(getattr(self.config, "flow_bone_loss_weight", 0.5))
        w_div = float(getattr(self.config, "flow_mode_diversity_weight", 0.0))
        div_margin = float(getattr(self.config, "flow_mode_diversity_margin", 0.05))

        best_idx = None
        loss_bone = torch.zeros((), device=device, dtype=dtype)
        loss_diversity = torch.zeros((), device=device, dtype=dtype)

        # Stage1 once (shared across K modes); aux loss uses coarse only — no winner pick.
        stage1_single = self.backbone.forward_stage1(
            past_dct.to(self.config.device), traj_raw.to(self.config.device)
        )
        if need_coarse:
            pred_coarse = self._coarse_residual_from_stage1(stage1_single)
            loss_s1 = self._mpjpe_residual_mean(
                pred_coarse, target_res, padding_mask, b, p, t_pred, n_joint
            )
        stage1_cached = stage1_single

        if heads_only and k_heads > 1:
            t = self._sample_flow_t(b, device, dtype)
            t_view = t.view(b, 1, 1, 1)
            noise = torch.randn_like(target_res)
            noise_scale = self._noise_scale_train(target_res, t)
            y_t = t_view * target_res + (1.0 - t_view) * (noise * noise_scale)

            pred_k, _ = self._predict_residual_all_heads(
                past_dct, traj_raw, y_t, t, stage1=stage1_cached
            )
            loss, pred_x1, best_idx, per_mode = self._best_of_k_residual_loss(
                pred_k, target_res, padding_mask, b, p, t_pred, n_joint
            )
            if w_fm_mean > 0.0:
                loss = loss + w_fm_mean * per_mode.mean()
            if w_div > 0.0:
                loss_diversity = self._mode_diversity_loss(pred_k, margin=div_margin)
                loss = loss + w_div * loss_diversity
        elif k_heads == 1:
            t = self._sample_flow_t(b, device, dtype)
            t_view = t.view(b, 1, 1, 1)
            noise = torch.randn_like(target_res)
            noise_scale = self._noise_scale_train(target_res, t)
            y_t = t_view * target_res + (1.0 - t_view) * (noise * noise_scale)
            mode_idx = self._mode_index(b, 1, device)
            pred_x1 = self._predict_residual(
                past_dct,
                traj_raw,
                y_t,
                t,
                mode_idx=mode_idx,
                stage1=stage1_cached,
            )

            pred_x1_r = pred_x1.reshape(b, p, t_pred, n_joint, 3)
            target_res_r = target_res.reshape(b, p, t_pred, n_joint, 3)
            dist = torch.norm(pred_x1_r - target_res_r, dim=-1)
            if padding_mask is not None:
                pm = padding_mask.to(device=device, dtype=dist.dtype)
                den = pm.sum().clamp_min(1.0) * float(t_pred * n_joint)
                loss = (dist * pm.unsqueeze(-1).unsqueeze(-1)).sum() / den
            else:
                loss = dist.mean()
            best_idx = None
        else:
            k = k_heads
            stage1_cached = self.backbone.expand_stage1(stage1_single, k)
            flat = b * k
            past_dct_k = past_dct.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(
                flat, p, past_dct.shape[2], c
            )
            traj_k = traj_raw.unsqueeze(1).expand(-1, k, -1, -1, -1, -1).reshape(
                flat, p, traj_raw.shape[2], n_joint, 3
            )
            target_res_k = target_res.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(
                flat, p, t_pred, c
            )
            t_bk = self._sample_flow_t(flat, device, dtype)
            t_view = t_bk.view(flat, 1, 1, 1)
            noise = torch.randn_like(target_res_k)
            noise_scale = self._noise_scale_train(target_res_k, t_bk)
            y_t = t_view * target_res_k + (1.0 - t_view) * (noise * noise_scale)
            mode_idx = self._mode_index(flat, k, device)

            pred_x1_k = self._predict_residual(
                past_dct_k,
                traj_k,
                y_t,
                t_bk,
                mode_idx=mode_idx,
                stage1=stage1_cached,
            )

            pred_k = pred_x1_k.reshape(b, k, p, t_pred, n_joint, 3)
            gt_k = target_res.reshape(b, 1, p, t_pred, n_joint, 3)
            err = torch.norm(pred_k - gt_k, dim=-1)
            if padding_mask is not None:
                pm = padding_mask.to(device=device, dtype=err.dtype).unsqueeze(1).unsqueeze(
                    -1
                ).unsqueeze(-1)
                den = pm.sum(dim=(2, 3, 4)).clamp_min(1.0) * float(t_pred * n_joint)
                per_mode = (err * pm).sum(dim=(2, 3, 4)) / den
            else:
                per_mode = err.mean(dim=(2, 3, 4))

            best_idx = torch.argmin(per_mode, dim=1)
            loss = per_mode[torch.arange(b, device=best_idx.device), best_idx].mean()
            pred_x1 = pred_k[torch.arange(b, device=best_idx.device), best_idx].reshape(
                b, p, t_pred, c
            )

            if w_fm_mean > 0.0:
                loss = loss + w_fm_mean * err.mean()

            if w_div > 0.0:
                loss_diversity = self._mode_diversity_loss(pred_k, margin=div_margin)
                loss = loss + w_div * loss_diversity

        if w_bone > 0.0 and getattr(self.config, "use_bone_length_consistency", True):
            loss_bone = self._bone_residual_loss(
                pred_x1, target_res, padding_mask, b, p, t_pred, n_joint
            )
            loss = loss + w_bone * loss_bone

        loss = loss + w_coarse * loss_s1

        w_vel = float(getattr(self.config, "flow_velocity_loss_weight", 0.0))
        if w_vel > 0.0:
            pred_abs = (pred_x1 + past_last).reshape(b, p, t_pred, n_joint, 3)
            gt_abs_r = gt_abs.reshape(b, p, t_pred, n_joint, 3)
            dm_pred = _seq_delta(pred_abs)
            dm_gt = _seq_delta(gt_abs_r)
            dvec = torch.norm((dm_pred - dm_gt).reshape(-1, 3), dim=1)
            if padding_mask is not None:
                pm = padding_mask.to(device)
                expanded = pm.unsqueeze(-1).repeat(1, 1, (t_pred - 1) * n_joint).reshape(-1)
                if expanded.dtype != torch.bool:
                    expanded = expanded != 0
                loss_d = dvec[expanded].mean()
            else:
                loss_d = dvec.mean()
            loss = loss + w_vel * loss_d

        log_every = int(getattr(self.config, "print_every", 100))
        if (
            nb_iter is not None
            and ((nb_iter + 1) % log_every == 0 or nb_iter == 0)
            and getattr(self.backbone, "two_stage", False)
            and getattr(self.config, "is_main_process", True)
        ):
            coarse_log = self._coarse_residual_from_stage1(stage1_single)
            self.append_per_frame_error_log(
                nb_iter,
                pred_x1,
                coarse_log,
                target_res,
                padding_mask,
                b,
                p,
                t_pred,
                n_joint,
            )

        if return_details:
            return loss, {
                "loss_reg": loss.detach(),
                "loss_stage1_aux": loss_s1.detach(),
                "loss_bone": loss_bone.detach(),
                "loss_diversity": loss_diversity.detach(),
                "winner_idx": best_idx.detach() if best_idx is not None else None,
                "_train_cache": {
                    "past_dct": past_dct,
                    "traj_raw": traj_raw,
                    "stage1": stage1_single,
                },
            }
        return loss

    @torch.no_grad()
    def sample(self, past, num_samples=None):
        """
        Multimodal sampling.
        heads mode: one shared initial noise, K ODE paths (different decoder heads per k).
        """
        b, p, _, c = past.shape
        t_pred = self.config.t_pred
        k = self.num_samples if num_samples is None else int(num_samples)
        device = past.device
        n_joint = c // 3

        # Keep trajectory features and residual targets in the same coordinate space.
        if getattr(self.config, "normalization", False):
            past_norm, _ = self._data_normalization(
                past, getattr(self.config, "norm_way", "first")
            )
        else:
            past_norm = past

        past_context, traj_raw = self._prepare_past_context(past_norm, n_joint)
        past_dct = self._past_dct(past_context)
        flat = b * k
        past_dct_k = past_dct.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(
            flat, p, past_dct.shape[2], c
        )
        traj_k = traj_raw.unsqueeze(1).expand(-1, k, -1, -1, -1, -1).reshape(
            flat, p, traj_raw.shape[2], n_joint, 3
        )
        mode_idx = self._mode_index(flat, k, device)
        stage1_k = self._stage1_for_modes(past_dct, traj_raw, k)

        if self._multimodal_via_heads_only():
            noise_scale = self._noise_scale_sample(past).reshape(b, 1, 1, 1)
            y0 = torch.randn((b, p, t_pred, c), device=device, dtype=past.dtype) * noise_scale
            y = y0.unsqueeze(1).expand(-1, k, -1, -1, -1).clone()
        else:
            noise_scale = self._noise_scale_sample(past)
            y = torch.randn((b, k, p, t_pred, c), device=device, dtype=past.dtype)
            y = y * noise_scale
        dt = 1.0 / float(self.sampling_steps)

        for step in range(self.sampling_steps):
            t_cur = float(step) * dt
            y_flat = y.reshape(flat, p, t_pred, c)
            t_bk = torch.full((flat,), t_cur, device=device, dtype=y_flat.dtype)
            pred_x1 = self._predict_residual(
                past_dct_k,
                traj_k,
                y_flat,
                t_bk,
                mode_idx=mode_idx,
                stage1=stage1_k,
            ).reshape(b, k, p, t_pred, c)
            v = (pred_x1 - y) / self._denom_one_minus_t(t_cur)
            y = y + v * dt

        return y

    def sample_deterministic(self, past, train_cache=None):
        """
        Deterministic sampling (single mode, no noise).
        """
        b, p, _, c = past.shape
        t_pred = self.config.t_pred
        device = past.device
        n_joint = c // 3

        if train_cache is not None:
            past_dct = train_cache["past_dct"]
            traj_raw = train_cache["traj_raw"]
            stage1 = train_cache["stage1"]
        else:
            # Normalize before creating traj_raw so all branches use the same space.
            if getattr(self.config, "normalization", False):
                past_norm, _ = self._data_normalization(
                    past, getattr(self.config, "norm_way", "first")
                )
            else:
                past_norm = past
            past_context, traj_raw = self._prepare_past_context(past_norm, n_joint)
            past_dct = self._past_dct(past_context)
            stage1 = self._stage1_for_modes(past_dct, traj_raw, 1)

        y = torch.zeros((b, p, t_pred, c), device=device, dtype=past.dtype)
        mode_idx = torch.zeros(b, device=device, dtype=torch.long)
        dt = 1.0 / float(self.sampling_steps)

        for step in range(self.sampling_steps):
            t_cur = float(step) * dt
            t_b = torch.full((b,), t_cur, device=device, dtype=y.dtype)
            pred_x1 = self._predict_residual(
                past_dct, traj_raw, y, t_b, mode_idx=mode_idx, stage1=stage1
            )
            v = (pred_x1 - y) / self._denom_one_minus_t(t_cur)
            y = y + v * dt

        return y
