###
PTC (Phase-Transition Cortex，相变皮质)
信号与噪声之间存在由数据统计几何唯一确定的尖锐分界线
状态的演化必须严格贴合流形表面（在切平面内滑行），法向偏离必须被物理截断。
深度的唯一合法形态是逐层剥离已提取的结构，深层只处理浅层的纯正交残差。
法向空间不是死寂的，突破噪声基底且剧烈变化的法向信号，是新切向的胚胎，必须通过基底竞争纳入系统。

GPU A800  

###
import os, glob, math, array, time
from collections import deque
import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader

paddle.set_device('gpu:0')
if paddle.is_compiled_with_cuda():
    print(f"🔥 算力: {paddle.device.cuda.get_device_name(0)}")
paddle.set_default_dtype('float32')

# ==================== 配置 ====================
class Config:
    vocab_size = 32000
    d_model = 1536
    n_layers = 12
    d_sandbox_max = 64
    T_relax = 3
    alpha_h = 0.3
    beta_h = 0.4
    lr_W = 0.0001
    momentum_W = 0.9
    gamma_ff = 0.1
    gamma_fb = 0.1
    phase_switch_step = 2000
    gate_steepness = 5.0
    target_steps = 40000
    batch_size = 72
    seq_len = 1024
    noise_calib_steps = 100
    noise_k = 8
    trace_len = 5
    prune_threshold = 0.8
    dormant_limit = 50
    temporal_ema_beta = 0.9
    pred_steps = 3           # 预测未来 K 步
    checkpoint_path = "ptc_ultimate_checkpoint.pd"
    save_interval = 500
    corpus_paths = []
    search_dirs = ["/home/aistudio/data", "/home/aistudio/work", "./"]
    seen_abs_paths = set()
    for d in search_dirs:
        if os.path.exists(d):
            for f in glob.glob(os.path.join(d, "corpus_*.txt")):
                af = os.path.abspath(f)
                if af not in seen_abs_paths:
                    seen_abs_paths.add(af)
                    corpus_paths.append(f)

config = Config()

# ==================== 数据组件 ====================
class CharTokenizer:
    def __init__(self, files):
        self.vocab = ['<pad>', '<unk>', '<eos>']
        self.c2i = {c: i for i, c in enumerate(self.vocab)}
        for f in files:
            if not os.path.exists(f): continue
            with open(f, encoding='utf-8', errors='ignore') as fh:
                for l in fh:
                    for c in l.strip():
                        if c not in self.c2i:
                            self.c2i[c] = len(self.vocab)
                            self.vocab.append(c)
                        if len(self.vocab) >= config.vocab_size: break
                    if len(self.vocab) >= config.vocab_size: break
            if len(self.vocab) >= config.vocab_size: break
        self.vocab_size = len(self.vocab)
        config.vocab_size = self.vocab_size
    def encode(self, t):
        return [self.c2i.get(c, self.c2i['<unk>']) for c in t]

class CorpusDataset(Dataset):
    def __init__(self, files, tok, seq_len):
        self.seq_len = seq_len
        arr = array.array('l')
        for f in files:
            if not os.path.exists(f): continue
            with open(f, encoding='utf-8', errors='ignore') as fh:
                for l in fh:
                    l = l.strip()
                    if not l: continue
                    arr.extend(tok.encode(l))
                    arr.append(tok.c2i['<eos>'])
        self.data = np.array(arr, dtype=np.int64)
        self.num_seqs = max(1, (len(self.data) - 1) // seq_len)
    def __len__(self): return self.num_seqs
    def __getitem__(self, idx):
        s = idx * self.seq_len
        chunk = self.data[s:s + self.seq_len + 1]
        return chunk[:-1], chunk[1:]

# ==================== 噪声基准 ====================
class AdaptiveNoise(nn.Layer):
    def __init__(self, d_sandbox, k_signal=8):
        super().__init__()
        self.k_signal = k_signal
        self.register_buffer('theta_noise', paddle.to_tensor(0.5))
        self.register_buffer('sigma_noise_diff', paddle.to_tensor(0.1))
        self.register_buffer('locked', paddle.to_tensor(False))
        self._perp_energies = []

    def _get_percentile(self, tensor_1d, q):
        n = tensor_1d.shape[0]
        if n == 0: return 0.0
        sorted_t = paddle.sort(tensor_1d)
        idx = min(n - 1, int(q / 100.0 * n))
        return sorted_t[idx].item()

    @paddle.no_grad()
    def adapt(self, lambdas, active_dim=None):
        if active_dim is not None:
            lambdas = lambdas[:active_dim]
        perp_lam = paddle.sort(lambdas, descending=True)[self.k_signal:]
        current_q80 = self._get_percentile(perp_lam, 80)
        if not self.locked:
            self._perp_energies.append(perp_lam.numpy().copy())
            if len(self._perp_energies) >= 50:
                all_perp = np.concatenate(self._perp_energies); all_perp = all_perp[all_perp > 0]
                q80 = np.percentile(all_perp, 80); q20 = np.percentile(all_perp, 20)
                self.theta_noise.set_value(paddle.to_tensor(np.float32(max(1.5 * q80, 0.01))))
                self.sigma_noise_diff.set_value(paddle.to_tensor(np.float32(max(0.5 * (q80 - q20), 0.001))))
                self.locked.set_value(paddle.to_tensor(True)); self._perp_energies = []
                print(f"🔒 噪声基准锁定: θ={float(self.theta_noise):.4f}")
        else:
            target_theta = 1.5 * current_q80
            new_theta = 0.999 * float(self.theta_noise) + 0.001 * target_theta
            if new_theta < 0.8 * float(self.theta_noise):
                self.theta_noise.set_value(paddle.to_tensor(np.float32(0.9999 * float(self.theta_noise) + 0.0001 * new_theta)))
            else:
                self.theta_noise.set_value(paddle.to_tensor(np.float32(max(new_theta, float(self.theta_noise)))))
    def get(self): return self.theta_noise, self.sigma_noise_diff

# ==================== 时间高通滤波器 ====================
class TemporalFilter(nn.Layer):
    def __init__(self, beta=0.9):
        super().__init__()
        self.beta = beta
        self.ema = None

    @paddle.no_grad()
    def filter(self, x):
        if self.ema is None:
            self.ema = x.detach()
            return x
        self.ema = self.beta * self.ema + (1.0 - self.beta) * x.detach()
        return x - self.ema

# ==================== 共生演化单元 ====================
class CoEvolver(nn.Layer):
    def __init__(self, d_model, d_sandbox_max, trace_len=5, prune_threshold=0.8, dormant_limit=50):
        super().__init__()
        self.dm = d_model
        self.ds_max = d_sandbox_max
        self.trace_len = trace_len
        self.prune_threshold = prune_threshold
        self.dormant_limit = dormant_limit
        
        self.register_buffer('active_dim', paddle.to_tensor(d_sandbox_max, dtype='int64'))
        self.register_buffer('dormant_counter', paddle.zeros([d_sandbox_max], dtype='int64'))
        
        W0 = paddle.randn([d_model, d_sandbox_max])
        Q, _ = paddle.linalg.qr(W0)
        self.W = self.create_parameter(shape=[d_model, d_sandbox_max],
            attr=paddle.ParamAttr(initializer=nn.initializer.Assign(Q), trainable=False), dtype='float32')
        self.lam = self.create_parameter(shape=[d_sandbox_max],
            attr=paddle.ParamAttr(initializer=nn.initializer.Constant(1.0), trainable=False), dtype='float32')
        self.noise_bl = AdaptiveNoise(d_sandbox_max, k_signal=max(1, d_sandbox_max // 8))
        self._W_mom = None
        self.lam_ring = deque(maxlen=trace_len)
        self.psi = 0.0

    def _get_active_W(self): return self.W[:, :int(self.active_dim)]
    def _get_active_lam(self): return self.lam[:int(self.active_dim)]

    @paddle.no_grad()
    def step(self, h, psi_lower=0.0, step_scale=1.0): # 新增 step_scale 防止休克
        with paddle.amp.auto_cast(enable=False):
            W_active = self._get_active_W()
            lam_active = self._get_active_lam()
            d_act = int(self.active_dim)
            X = h.reshape([-1, self.dm])
            N = max(X.shape[0], 1)
            Y = X @ W_active
            S = (Y.T @ Y) / N
            S = S * (float(d_act) / paddle.trace(S).clip(min=1e-6))
            diag_S = paddle.diagonal(S)
            
            # 核心：Sanger 规则的学习率被惊奇度缩放，但永不归零
            dW = (X.T @ Y) / N - W_active @ paddle.triu(S, diagonal=1).T
            base_lr = 0.0001
            adaptive_lr = base_lr * step_scale # 惊奇低则微调，惊奇高则大改
            W_new = W_active + adaptive_lr * dW

            M = W_new.T @ W_new + 1e-6 * paddle.eye(d_act, dtype='float32')
            eigenvalues, eigenvectors = paddle.linalg.eigh(M)
            eigs_inv_sqrt = 1.0 / paddle.sqrt(eigenvalues.clip(min=1e-8))
            M_inv_sqrt = eigenvectors @ paddle.diag(eigs_inv_sqrt) @ eigenvectors.T
            W_new = W_new @ M_inv_sqrt

            if self._W_mom is None:
                self._W_mom = paddle.zeros([self.dm, self.ds_max], dtype='float32')
            self._W_mom[:, :d_act] = 0.9 * self._W_mom[:, :d_act] + 0.1 * W_new
            self.W.set_value(self._W_mom)

            new_lam = 0.99 * lam_active + 0.01 * diag_S
            self.lam[:d_act] = paddle.clip(new_lam, min=1e-8)
            self.noise_bl.adapt(self._get_active_lam(), active_dim=d_act)

            if psi_lower > 0.5:
                self.noise_bl.theta_noise.set_value(
                    self.noise_bl.theta_noise * (1.0 - 0.05 * paddle.tanh(paddle.to_tensor(psi_lower))))

            self.lam_ring.append(self._get_active_lam().detach().clone())
            cv_per_basis = paddle.ones([d_act], dtype='float32')
            if len(self.lam_ring) >= self.trace_len:
                lam_stack = paddle.stack(list(self.lam_ring), axis=0)
                lam_mean = paddle.mean(lam_stack, axis=0)
                lam_std = paddle.std(lam_stack, axis=0)
                cv_per_basis = lam_std / (lam_mean + 1e-8)

            theta_n, _ = self.noise_bl.get()
            self.psi = float((paddle.max(self._get_active_lam()) - theta_n) / (theta_n + 1e-8))

            if self.noise_bl.locked:
                R = X - Y @ W_active.T
                v_ch = paddle.randn([self.dm, 1], dtype='float32')
                for _ in range(3):
                    temp = R @ v_ch
                    v_ch = F.normalize(R.T @ temp / N, axis=0)
                E_ch = (R @ v_ch).pow(2).mean().item()
                if E_ch > float(theta_n) * 1.5:
                    lam_act = self._get_active_lam()
                    idx = paddle.argmin(lam_act).item()
                    if cv_per_basis[idx].item() < 0.1:
                        v_ch = F.normalize(v_ch - W_active @ (W_active.T @ v_ch), axis=0)
                        W_clone = self.W.clone()
                        W_clone[:, idx] = v_ch.squeeze()
                        self.W.set_value(W_clone)
                        self.lam[idx] = E_ch

            self._adapt_basis_mask(theta_n)
            return W_active, self._get_active_lam(), self.psi

    def _adapt_basis_mask(self, theta_n):
        lam_act = self._get_active_lam()
        alive = lam_act > theta_n * self.prune_threshold
        self.dormant_counter[:int(self.active_dim)] = paddle.where(
            alive, paddle.zeros_like(self.dormant_counter[:int(self.active_dim)]),
            self.dormant_counter[:int(self.active_dim)] + 1)
        keep = alive | (self.dormant_counter[:int(self.active_dim)] < self.dormant_limit)
        r = int(paddle.sum(keep.astype('int64')).item())
        if r < int(self.active_dim):
            self._reorder_basis(keep)
            self.active_dim.set_value(paddle.to_tensor(max(1, r), dtype='int64'))
            self.lam_ring.clear()

    def _reorder_basis(self, keep_mask):
        keep_np = keep_mask.numpy().flatten()
        active = int(self.active_dim)
        alive_idx = [i for i in range(active) if keep_np[i]]
        dead_idx = [i for i in range(active) if not keep_np[i]]
        new_order = alive_idx + dead_idx + [i for i in range(active, self.ds_max)]
        new_order_tensor = paddle.to_tensor(new_order, dtype='int64')
        
        W_new = self.W[:, new_order_tensor]
        lam_new = self.lam[new_order_tensor]
        self.W.set_value(W_new)
        self.lam.set_value(lam_new)
        self.dormant_counter.set_value(self.dormant_counter[new_order_tensor])

    @paddle.no_grad()
    def generate_anchor(self, h):
        with paddle.amp.auto_cast(enable=False):
            W_active = self._get_active_W()
            lam_active = self._get_active_lam()
            theta_n, _ = self.noise_bl.get()
            B, S, D = h.shape
            d_act = int(self.active_dim)
            c_current = paddle.matmul(h, W_active)
            c_mean = c_current.mean(axis=1, keepdim=True)
            cm = c_current - c_mean
            cov = paddle.bmm(cm.transpose([0, 2, 1]), cm) / S
            v_dir = paddle.randn([B, d_act, 1], dtype='float32')
            for _ in range(3):
                v_dir = F.normalize(paddle.bmm(cov, v_dir), axis=1)
            v_dir = v_dir.squeeze(-1)
            snr = paddle.max(lam_active) / (theta_n + 1e-8)
            dim_factor = math.sqrt(d_act / self.ds_max)
            sigma_par = 0.1 * dim_factor * paddle.sqrt(paddle.max(lam_active).clip(min=1e-8))
            explore_noise_scale = 0.01 * dim_factor / paddle.sqrt(snr + 1.0)
            noise_explore = paddle.randn([B, S, d_act], dtype='float32') * explore_noise_scale
            c_target = c_current + v_dir.unsqueeze(1).expand([B, S, d_act]) * sigma_par + noise_explore
            h_target = paddle.matmul(c_target, W_active.T)
            return h_target

# ==================== PTC Ultimate 主网络 ====================
class PTC_Ultimate(nn.Layer):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        L = config.n_layers
        D = config.d_model
        ds = config.d_sandbox_max
        self.embed = nn.Embedding(config.vocab_size, D)
        
        # 多步预测头 (惊奇驱动用)
        self.pred_steps = config.pred_steps
        self.W_pred = nn.LayerList([nn.Linear(D, D, bias_attr=False) for _ in range(self.pred_steps)])
        
        # 废除 broca_proj，采用几何桥接
        
        self.co_evolvers = nn.LayerList([
            CoEvolver(D, ds, config.trace_len, config.prune_threshold, config.dormant_limit)
            for _ in range(L)])
        self.temporal_filters = nn.LayerList([TemporalFilter(config.temporal_ema_beta) for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        self.W_ff = nn.LayerList([nn.Linear(D, D, bias_attr=False, weight_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(0.0))) for _ in range(L - 1)])
        self.W_fb = nn.LayerList([nn.Linear(D, D, bias_attr=False, weight_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(0.0))) for _ in range(L - 1)])
        for w in self.W_ff: w.weight.stop_gradient = True
        for w in self.W_fb: w.weight.stop_gradient = True
        
        self.step_counter = 0
        self.perp_ema = [None] * L
        self.top_surprise_buffer = None
        self.surprise_delays = deque(maxlen=self.pred_steps - 1)
        for _ in range(self.pred_steps - 1):
            self.surprise_delays.append(None)

    def forward(self, input_ids, phase='construct', labels=None, return_h=False):
        x_embed = self.embed(input_ids)
        B, S, D = x_embed.shape
        L = self.cfg.n_layers
        T = self.cfg.T_relax

        h_states = [x_embed.clone() for _ in range(L)]
        is_locked_phase = self.step_counter >= self.cfg.phase_switch_step
        awake_steps = max(0, self.step_counter - self.cfg.phase_switch_step)
        transition_gate = min(1.0, awake_steps / 500.0) if is_locked_phase else 0.0

        if self.top_surprise_buffer is not None and is_locked_phase:
            h_states[-1] = h_states[-1] + 0.1 * self.top_surprise_buffer.detach()

        for t in range(T):
            h_old = [h.detach() for h in h_states]
            W_old = [co_ev._get_active_W().detach() for co_ev in self.co_evolvers]

            pred_from_above = [None] * L
            for l in range(L-1, 0, -1):
                if is_locked_phase and transition_gate > 0:
                    pred_from_above[l-1] = self.W_fb[l-1](h_old[l])

            # 各层受惊奇调制的连续 step (废除硬门控休克)
            for l in range(L):
                psi_lower = self.co_evolvers[l-1].psi if l > 0 else 0.0
                relative_surprise = 0.0
                if pred_from_above[l] is not None:
                    pred_error = h_old[l] - pred_from_above[l]
                    surprise_energy = paddle.mean(pred_error ** 2).item()
                    state_energy = paddle.mean(h_old[l] ** 2).item() + 1e-8
                    relative_surprise = surprise_energy / state_energy

                # 核心修复：永远允许 step，惊奇度只缩放幅度，不切断物理过程
                step_scale = min(1.0, max(0.1, relative_surprise * 10.0)) 
                self.co_evolvers[l].step(h_old[l], psi_lower=psi_lower, step_scale=step_scale)

            new_h_states = []
            for l in range(L):
                h_target = self.co_evolvers[l].generate_anchor(h_old[l])
                W_new = self.co_evolvers[l]._get_active_W()
                lateral = self.cfg.alpha_h * (h_target - h_old[l])

                vertical = paddle.zeros_like(h_old[l])
                if l > 0:
                    res_lower_orth = h_old[l-1] - paddle.matmul(paddle.matmul(h_old[l-1], W_old[l-1]), W_old[l-1].T)
                    dynamic_signal = self.temporal_filters[l-1].filter(res_lower_orth)

                    if not is_locked_phase or transition_gate == 0.0:
                        vertical = self.cfg.gamma_ff * dynamic_signal
                    else:
                        pred_lower = h_old[l] @ self.W_fb[l-1].weight.T
                        pred_error = dynamic_signal - pred_lower
                        norm_res = paddle.norm(dynamic_signal, axis=-1, keepdim=True)
                        small_res_mask = (norm_res < 1e-6).astype('float32')
                        pred_error_ratio = paddle.norm(pred_error, axis=-1, keepdim=True) / (norm_res + 1e-8)
                        gate_factor = F.sigmoid(5.0 * (pred_error_ratio - 0.5)) * (1 - small_res_mask)
                        vertical = self.cfg.gamma_ff * self.W_ff[l-1](pred_error * gate_factor) * transition_gate
                        vertical += self.cfg.gamma_ff * dynamic_signal * (1.0 - transition_gate)

                        snr_upper = paddle.max(self.co_evolvers[l]._get_active_lam()).item() / max(float(self.co_evolvers[l].noise_bl.theta_noise), 1e-8)
                        if snr_upper > 1.0:
                            surprise_scale = gate_factor.mean().item() * max(relative_surprise, 1e-8)
                            with paddle.amp.auto_cast(enable=False):
                                N = B * S
                                err_2d = paddle.cast(pred_error.reshape([N, -1]), 'float32')
                                h_up_2d = paddle.cast(h_old[l].reshape([N, -1]), 'float32')
                                dW_fb = err_2d.T @ h_up_2d / N
                                self.W_fb[l-1].weight.set_value(self.W_fb[l-1].weight * 0.999 + 0.001 * surprise_scale * dW_fb)
                                residual_2d = paddle.cast((h_old[l-1] - pred_lower).reshape([N, -1]), 'float32')
                                res_perp_2d = residual_2d - residual_2d @ W_old[l-1] @ W_old[l-1].T
                                y = res_perp_2d @ self.W_ff[l-1].weight.T
                                hebb = y.T @ res_perp_2d / N
                                y2_mean = paddle.mean(y.pow(2), axis=0, keepdim=True)
                                norm_term = self.W_ff[l-1].weight * y2_mean
                                self.W_ff[l-1].weight.set_value(self.W_ff[l-1].weight + 0.001 * surprise_scale * (hebb - norm_term))

                    if is_locked_phase and l < L - 1:
                        vertical += self.cfg.gamma_fb * (h_old[l] @ self.W_fb[l].weight.T - h_old[l]) * transition_gate

                raw_delta = lateral + vertical
                
                with paddle.amp.auto_cast(enable=False):
                    raw_delta_fp32 = paddle.cast(raw_delta, 'float32')
                    W_new_fp32 = paddle.cast(W_new, 'float32')
                    
                    proj = paddle.matmul(raw_delta_fp32, W_new_fp32)
                    delta_par = paddle.matmul(proj, W_new_fp32.T)
                    delta_perp = raw_delta_fp32 - delta_par

                    if self.perp_ema[l] is None:
                        self.perp_ema[l] = delta_perp.detach()
                    else:
                        self.perp_ema[l] = 0.9 * self.perp_ema[l] + 0.1 * delta_perp.detach()

                    temporal_change = paddle.norm(delta_perp - self.perp_ema[l], axis=-1, keepdim=True)
                    temporal_baseline = paddle.norm(self.perp_ema[l], axis=-1, keepdim=True).clip(min=1e-8)
                    temporal_gate = F.sigmoid(self.cfg.gate_steepness * (temporal_change / temporal_baseline - 0.1))

                    E_perp = paddle.mean(delta_perp ** 2, axis=-1, keepdim=True).clip(min=1e-8)
                    theta_n, _ = self.co_evolvers[l].noise_bl.get()
                    energy_gate = F.sigmoid(self.cfg.gate_steepness * (E_perp / paddle.cast(theta_n, 'float32').clip(min=1e-8) - 1.0))
                    gate = temporal_gate * energy_gate

                    effective_perp = gate * delta_perp + (1.0 - gate) * delta_perp.detach()
                    damped_perp = (1.0 - self.cfg.beta_h) * effective_perp

                target_dtype = h_old[l].dtype
                new_h = F.layer_norm(h_old[l] + paddle.cast(delta_par, target_dtype) + paddle.cast(damped_perp, target_dtype), [D])
                new_h_states.append(new_h)
            h_states = new_h_states

        # ---- 输出预测与几何桥接 ----
        final_h = self.ln_f(h_states[-1])
        loss_mse = None
        loss_ce = None
        total_err_perp_to_inject_now = None

        if labels is not None:
            total_loss_mse = 0.0
            calculated_perps = []

            for k in range(self.pred_steps):
                if k == 0:
                    h_pred = final_h
                    true_next_emb = self.embed(labels)
                else:
                    h_pred = final_h[:, :-k, :]
                    true_next_emb = self.embed(labels[:, k:])
                
                pred_emb = self.W_pred[k](h_pred)
                err = pred_emb - true_next_emb
                step_weight = 1.0 + 0.2 * k 
                total_loss_mse += step_weight * paddle.mean(err ** 2)

                with paddle.no_grad():
                    W_top = self.co_evolvers[-1]._get_active_W()
                    err_proj = paddle.matmul(err.detach(), W_top)
                    err_par = paddle.matmul(err_proj, W_top.T)
                    err_perp = err.detach() - err_par
                    
                    if k > 0:
                        err_perp_padded = paddle.concat([err_perp, paddle.zeros([err_perp.shape[0], k, err_perp.shape[2]])], axis=1)
                    else:
                        err_perp_padded = err_perp
                    
                    calculated_perps.append(err_perp_padded * step_weight)

            loss_mse = total_loss_mse / self.pred_steps

            # 惊奇分拣与延迟注入逻辑
            with paddle.no_grad():
                delayed_surprise = self.surprise_delays.popleft() if len(self.surprise_delays) > 0 else None
                for k in range(1, self.pred_steps):
                    if k - 1 < len(self.surprise_delays) + 1:
                         self.surprise_delays.append(calculated_perps[k])

                immediate_surprise = calculated_perps[0]
                if delayed_surprise is not None:
                    total_err_perp_to_inject_now = immediate_surprise + delayed_surprise
                else:
                    total_err_perp_to_inject_now = immediate_surprise

                if self.top_surprise_buffer is None:
                    self.top_surprise_buffer = paddle.zeros_like(final_h)
                surprise_strength = 0.1 * max(0.1, 1.0 - self.step_counter / 20000)
                self.top_surprise_buffer = 0.9 * self.top_surprise_buffer + surprise_strength * total_err_perp_to_inject_now

            # === 几何桥接：计算 Logits (废除 broca_proj) ===
            with paddle.no_grad():
                W_top = self.co_evolvers[-1]._get_active_W()
                lam_top = self.co_evolvers[-1]._get_active_lam()
                
                # 1. 当前思想的几何特征 (显著性门控)
                c_final = paddle.matmul(final_h, W_top) 
                c_gated = c_final * lam_top.unsqueeze(0).unsqueeze(0) 
                c_gated_norm = F.normalize(c_gated, axis=-1)
                
            # 2. 符号库的几何特征 (将词表投影到当前流形，保留对 embed 的梯度)
            C_vocab = paddle.matmul(self.embed.weight, W_top) 
            C_vocab_norm = F.normalize(C_vocab, axis=-1)
            
            # 3. 几何相似度 (马氏距离的等价形式)
            logits = paddle.matmul(c_gated_norm, C_vocab_norm.T) 
            
            # 4. 极小权重的 CE，仅用于微调词表在流形上的位置
            loss_ce = F.cross_entropy(logits.reshape([-1, self.cfg.vocab_size]), labels.reshape([-1]))
            
            # 总损失：MSE绝对主导，CE仅为微调
            loss = loss_mse + 0.05 * loss_ce 

        # 层面 SNR 监控
        snrs = []
        for l in range(self.cfg.n_layers):
            lam_max_l = float(self.co_evolvers[l]._get_active_lam().max())
            theta_l, _ = self.co_evolvers[l].noise_bl.get()
            snr_l = lam_max_l / max(float(theta_l), 1e-8)
            snrs.append(snr_l)

        stats = {
            'lam_max': float(self.co_evolvers[-1]._get_active_lam().max()),
            'snr_l0': snrs[0], 'snr_l1': snrs[1], 'snr_l2': snrs[2], 'snr_l3': snrs[3],
            'snr_l6': snrs[6], 'snr_l11': snrs[11],
            'mse': loss_mse.item() if loss_mse is not None else 0.0,
            'ce': loss_ce.item() if loss_ce is not None else 0.0
        }

        if return_h:
            return logits, loss, stats, final_h
        return logits, loss, stats

    def generate(self, input_ids, max_len=100, temperature=0.8, top_k=40):
        self.eval()
        generated = input_ids.numpy().tolist()[0]
        
        with paddle.no_grad():
            for _ in range(max_len):
                inp_tensor = paddle.to_tensor([generated[-self.cfg.seq_len:]])
                logits, _, _, _ = self.forward(inp_tensor, labels=None, return_h=False)
                
                # 直接使用几何桥接计算的 logits
                logits = logits[:, -1, :] / temperature
                
                # Top-K 过滤
                top_k_val, top_k_idx = paddle.topk(logits, top_k)
                probs = F.softmax(top_k_val, axis=-1)
                next_idx = paddle.multinomial(top_k_idx, num_samples=1, replacement=True).numpy()[0][0]
                
                generated.append(next_idx)
                
        self.train()
        return generated

# ==================== 训练工具 ====================
def save_checkpoint(model, optimizer, step, path):
    paddle.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step}, path)

def load_checkpoint(model, optimizer, path):
    if os.path.exists(path):
        ckpt = paddle.load(path)
        model.set_state_dict(ckpt['model'])
        optimizer.set_state_dict(ckpt['optimizer'])
        return ckpt['step']
    return 0

def train():
    if not config.corpus_paths:
        print("❌ 无数据"); return
    tok = CharTokenizer(config.corpus_paths)
    model = PTC_Ultimate(config)
    
    # 优化器：broca_proj 已移除
    pred_params = [p for w_pred_k in model.W_pred for p in w_pred_k.parameters()]
    opt = paddle.optimizer.AdamW(
        parameters=[model.embed.weight] + pred_params,
        learning_rate=1e-4, weight_decay=0.01
    )
    
    ds = CorpusDataset(config.corpus_paths, tok, config.seq_len)
    dl = DataLoader(ds, batch_size=config.batch_size, shuffle=True, num_workers=4, use_shared_memory=True)
    model.train()
    
    step = load_checkpoint(model, opt, config.checkpoint_path)
    model.step_counter = step
    start_time = time.time()
    print(f"🔥 PTC Ultimate 启动 (从 step {step}), 几何桥接，预测 {config.pred_steps} 步...")
    
    phase_triggered = False
    scaler = paddle.amp.GradScaler(enable=True)
    while step < config.target_steps:
        for inp, lab in dl:
            if step >= config.target_steps: break
            phase = 'construct' if step < config.phase_switch_step else 'differentiate'
            with paddle.amp.auto_cast(enable=True):
                _, loss, stats = model(inp, phase=phase, labels=lab)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.clear_grad()
            model.step_counter = step

            if step % 10 == 0:
                elapsed = time.time() - start_time
                speed = (step + 1) / elapsed if elapsed > 0 else 0
                eta_h = (config.target_steps - step) / speed / 3600 if speed > 0 else 0
                print(f"Step {step:6d} [{phase}] "
                    f"mse:{stats['mse']:.4f} ce:{stats['ce']:.4f} "
                    f"L0:{stats['snr_l0']:.2f} L1:{stats['snr_l1']:.2f} "
                    f"L2:{stats['snr_l2']:.2f} L3:{stats['snr_l3']:.2f} "
                    f"L6:{stats['snr_l6']:.2f} L11:{stats['snr_l11']:.2f} "
                    f"λ_max:{stats['lam_max']:.2f} Speed:{speed:.2f} step/s ETA:{eta_h:.1f}h")
                
                if stats['snr_l11'] > 2.0 and not phase_triggered:
                    print("\n" + "="*60)
                    print("🚨 深层相变发生！SNR_L11 突破 2.0！多步预测编码已锁定高阶结构！")
                    print("="*60 + "\n")
                    phase_triggered = True

            if step % config.save_interval == 0 and step > 0:
                save_checkpoint(model, opt, step, config.checkpoint_path)
            step += 1
    save_checkpoint(model, opt, step, "ptc_ultimate_final.pd")

if __name__ == '__main__':
    train()