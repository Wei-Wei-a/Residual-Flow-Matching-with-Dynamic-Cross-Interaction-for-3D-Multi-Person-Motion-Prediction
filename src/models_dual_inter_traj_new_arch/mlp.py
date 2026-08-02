import torch
from torch import nn
from einops.layers.torch import Rearrange

class LN(nn.Module):
    """Spatial-axis LayerNorm"""
    def __init__(self, dim, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon

        self.alpha = nn.Parameter(torch.ones([1, dim, 1]), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros([1, dim, 1]), requires_grad=True)

    def forward(self, x):
        mean = x.mean(axis=-2, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-2, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        y = y * self.alpha + self.beta
        return y

class LN_v2(nn.Module):
    """Temporal-axis LayerNorm"""
    def __init__(self, dim, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon

        self.alpha = nn.Parameter(torch.ones([1, 1, dim]), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros([1, 1, dim]), requires_grad=True)

    def forward(self, x):
        mean = x.mean(axis=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        y = y * self.alpha + self.beta
        return y

class Spatial_FC(nn.Module):
    def __init__(self, dim):
        super(Spatial_FC, self).__init__()
        self.fc = nn.Linear(dim, dim)
        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

    def forward(self, x):
        x = self.arr0(x)
        x = self.fc(x)
        x = self.arr1(x)
        return x

class Temporal_FC(nn.Module):
    def __init__(self, dim):
        super(Temporal_FC, self).__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.fc(x)
        return x

class MLPblock(nn.Module):

    def __init__(self, dim, seq, use_norm=True, use_spatial_fc=False, layernorm_axis='spatial'):
        super().__init__()

        if not use_spatial_fc:
            self.fc0 = Temporal_FC(seq)
        else:
            self.fc0 = Spatial_FC(dim)

        if use_norm:
            if layernorm_axis == 'spatial':
                self.norm0 = LN(dim)
            elif layernorm_axis == 'temporal':
                self.norm0 = LN_v2(seq)
            elif layernorm_axis == 'all':
                self.norm0 = nn.LayerNorm([dim, seq])
            else:
                raise NotImplementedError
        else:
            self.norm0 = nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc0.fc.weight, gain=1e-8)
        # nn.init.xavier_uniform_(self.fc0.fc.weight)
        nn.init.constant_(self.fc0.fc.bias, 0)

    def forward(self, x):

        x_ = self.fc0(x)
        x_ = self.norm0(x_)
        x = x + x_

        return x
    
def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

class StylizationBlock(nn.Module):
    """Cross-person interaction with FiLM and distance embedding"""

    def __init__(self, time_dim, num_p,dim):
        super().__init__()
        self.emb_layers = nn.Sequential(
            nn.Linear(time_dim*num_p, 2 * time_dim),
        )
        self.norm = LN(dim)
        self.norm_global=LN(dim)
        self.out_layers = nn.Sequential(
            zero_module(nn.Linear(time_dim, time_dim)),
        )
        self.global_emb_layers = nn.Sequential(
            nn.Linear(time_dim*num_p, time_dim*num_p),
        )
        
        self.temp_linear=nn.Sequential(
            nn.Linear(time_dim, time_dim),
        )
        self.dis_linear=nn.Linear(num_p,dim)

    def forward(self, x, x_global, distances, ci_gate=None):
        """Apply FiLM modulation and distance-based stylization"""
        post_x=False
        if post_x:
            x_global_clone=x_global.clone().unsqueeze(1)#B,1,D,PT
            x_global_clone = self.emb_layers(x_global_clone)#b,1,d,2t
            scale, shift = torch.chunk(x_global_clone, 2, dim=-1)
            if ci_gate is not None:
                scale = scale * ci_gate
                shift = shift * ci_gate
            x = x* (1 + scale) + shift#B,P,D,T
            x = self.out_layers(x)
            x=self.norm(x)#B,P,D,T
            
            x_clone=x.clone().transpose(1,2).flatten(-2)#B,D,PT
            shift2=self.global_emb_layers(x_clone)#B,D,PT
            x_global=x_global+shift2
            x_global=self.norm_global(x_global)
        else:
            x_clone=x.clone().transpose(1,2).flatten(-2)#B,D,PT
            x_global_clone=x_global.clone().unsqueeze(1)#B,1,D,PT
            
            x_global_clone = self.emb_layers(x_global_clone)#b,1,d,2t
            # Global→local FiLM: time-gated (the actual "dynamic CI" lever).
            scale, shift = torch.chunk(x_global_clone, 2, dim=-1)
            if ci_gate is not None:
                scale = scale * ci_gate
                shift = shift * ci_gate
            x = x* (1 + scale) + shift#B,P,D,T
            x = self.out_layers(x)
            
            distances=self.dis_linear(distances)#B,T,P,D
            distances1=distances.permute(0,2,3,1)#B,P,D,T
            distances1=self.temp_linear(distances1)#B,P,D,T
            # Explicit distance stylization
            x = x + distances1
            
            x=self.norm(x)#B,P,D,T
            
            shift2=self.global_emb_layers(x_clone)#B,D,PT
            x_global=x_global+shift2
            
            x_global=self.norm_global(x_global)
            
        return x, x_global
    
class TransMLP(nn.Module):
    """TransMLP with local/global branches and cross-person interaction"""
    def __init__(self, dim, seq, use_norm, use_spatial_fc, num_layers, layernorm_axis,num_global_layers=4,interaction_interval=4,p=3,alpha=0.2):
        super().__init__()
        self.local_mlps = nn.Sequential(*[
            MLPblock(dim, seq, use_norm, use_spatial_fc, layernorm_axis)
            for i in range(num_layers)])
        self.global_mlps=nn.Sequential(*[
            MLPblock(dim, seq*p, use_norm, use_spatial_fc, layernorm_axis)
            for i in range(num_global_layers)])
        self.stylization_blocks = nn.ModuleList([
            StylizationBlock(seq, p,dim) for _ in range(interaction_interval)
        ])
        self.interaction_interval=interaction_interval
        self.num_layers=num_layers
        self.a=self.num_layers//self.interaction_interval
        self.b=num_global_layers//interaction_interval
        self.alpha=alpha
        self.ci_t_min_weight = 0.6
        self.ci_t_max_weight = 1.0
        self.ci_t_power = 1.5

    def _make_ci_gate(self, t, b, device, dtype):
        """Time-dependent gating for dynamic cross-person interaction"""
        if t is None:
            return None
        if not isinstance(t, torch.Tensor):
            t = torch.full((b,), float(t), device=device, dtype=dtype)
        else:
            t = t.to(device=device, dtype=dtype)
            if t.dim() == 0:
                t = t.expand(b)
            elif t.shape[0] == 1 and b > 1:
                t = t.expand(b)
            elif t.shape[0] != b:
                raise ValueError(f"CI gate batch {t.shape[0]} != feature batch {b}")
        t = t.clamp(0.0, 1.0)
        min_w = float(getattr(self, "ci_t_min_weight", 0.6))
        max_w = float(getattr(self, "ci_t_max_weight", 1.0))
        power = float(getattr(self, "ci_t_power", 1.5))
        if max_w < min_w:
            min_w, max_w = max_w, min_w
        gate = min_w + (max_w - min_w) * (t ** power)
        return gate.view(b, 1, 1, 1)
        
    def forward(self, x, distances, t=None):#distances:B,T,P,P
        b, p, d, t_len = x.shape
        ci_gate = self._make_ci_gate(t, b, x.device, x.dtype)
        x_global = x.clone().transpose(1,2).flatten(-2)#B,D,PT
        
        for j in range(self.interaction_interval):
            for i, local_layer in enumerate(self.local_mlps[self.a*j:self.a*j+self.a]):
                x = local_layer(x) 
            if x_global.shape[-1] == self.global_mlps[0].fc0.fc.in_features: # Support partial pass if needed
                for i, global_layer in enumerate(self.global_mlps[self.b*j:self.b*j+self.b]):
                    x_global = global_layer(x_global)  
                            
                x_new, x_global_new = self.stylization_blocks[j](
                    x, x_global, distances, ci_gate=ci_gate
                )
                x=x+x_new
                x_global=x_global+x_global_new
                    
        if self.alpha != 0 and x_global.shape[-1] == d * p:
            global_mix = self.alpha * x_global.reshape(b, d, p, t_len).transpose(1, 2)
            # Same schedule: early less global residual, late full α mix.
            if ci_gate is not None:
                return x + global_mix * ci_gate
            return x + global_mix
        return x

def build_mlps(args):
    if 'seq_len' in args:
        seq_len = args.seq_len
    else:
        seq_len = None
    model = TransMLP(
        dim=args.hidden_dim,
        seq=seq_len,
        use_norm=args.with_normalization,
        use_spatial_fc=args.spatial_fc_only,
        num_layers=args.num_layers,
        layernorm_axis=args.norm_axis,
        num_global_layers=args.num_global_layers,
        interaction_interval=args.interaction_interval,
        p=getattr(args, "n_p", 3),
        alpha=getattr(args, "alpha", 0.2),
    )
    model.ci_t_min_weight = float(getattr(args, "ci_t_min_weight", 0.6))
    model.ci_t_max_weight = float(getattr(args, "ci_t_max_weight", 1.0))
    model.ci_t_power = float(getattr(args, "ci_t_power", 1.5))
    return model


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return nn.ReLU
    if activation == "gelu":
        return nn.GELU
    if activation == "glu":
        return nn.GLU
    if activation == 'silu':
        return nn.SiLU
    if activation == 'softplus':
        return nn.Softplus
    if activation == 'tanh':
        return nn.Tanh
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

def _get_norm_fn(norm):
    if norm == "batchnorm":
        return nn.BatchNorm1d
    if norm == "layernorm":
        return nn.LayerNorm
    if norm == 'instancenorm':
        return nn.InstanceNorm1d
    raise RuntimeError(F"norm should be batchnorm/layernorm, not {norm}.")

