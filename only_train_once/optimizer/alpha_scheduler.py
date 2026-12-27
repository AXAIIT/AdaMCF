import os
import json
import time
from pathlib import Path
import numpy as np
import torch
from dataclasses import asdict, dataclass, replace
from typing import Optional, List, Tuple
from torch.utils.data import DataLoader, Subset

Tensor = torch.Tensor

# 使用 dataclass 来定义 Alpha 调度器的配置项
@dataclass
class AlphaScheduleConfig:
    # 优化器参数
    # lr: float = 0.08              # α 的学习率（模拟 SGD 更新）
    lr: float = 0.02                # 通用值
    eps: float = 0.03               # 中心差分法中用于扰动 α 的小量，eps 设为 0.03，0.025 作为次优备选
    momentum: float = 0.0           # α 更新的动量系数（0 表示不使用动量），量项利用历史梯度的移动平均值来更新权重，有助于减少震荡，使优化过程更稳定。
    ema_gamma: float = 0.6          # 对 α 本身的 EMA 平滑系数（0~1，越大越稳定），控制 α 权重本身的指数移动平均，当前新的 α 由 40% 的历史值和 60% 的新计算值混合而成
    g_ema_gamma: float = 0.5        # 对差分梯度 g 的 EMA 平滑（0 表示关闭），控制 差分梯度 g 的指数移动平均（EMA）平滑，当前有效梯度由 50% 的历史梯度平均值 和 50% 的当前估算梯度 混合而成

    # 信赖域限制：0.15~0.22都可用
    max_step_l1: float = 0.18       # 单次 Δα 的 L1 范数上限（防止更新过大，破坏优化的稳定性），设置 α 权重单次更新幅度的信赖域（Trust Region）限制，

    # 探索性评估参数
    eval_drop_ratio: float = 0.0  # Retained fraction during production probes

    # 调整策略相关参数
    start_after_period: int = 0  # 前几个周期不更新 α
    update_stride: int = 1        # 每隔多少周期更新一次 α
    min_gap_std: float = 0.2      # 当边界 Gap 超过标准差的 0.2 倍时，停止更新 α。

    # 多微批平均策略
    eval_batch_limit: int = 64       # 每次更新最多使用多少个微批
    eval_batch_grow_every: int = 2   # 每隔多少周期，微批数量递增

    # α 评估数据相关超参 
    n_alpha_val: int = 5000          # 从 trainset 采样多少样本作为 α 子集
    alpha_seed: int = 42           # 采样子集的随机种子

    diagnostic_dir: Optional[str] = None
    eval_train_mode: bool = False
    warmup_updates: int = 5        # 预热 α 权重

# 全局默认配置实例
ALPHA_CFG = AlphaScheduleConfig()

def override_alpha_cfg_from_env():
    """
    从环境变量读取若干 α 超参并覆盖 ALPHA_CFG。
    例如:
      export OTO_ALPHA_LR=0.05
      export OTO_ALPHA_EPS=0.01
    """
    global ALPHA_CFG
    mapping = {
        "OTO_ALPHA_LR": ("lr", float),
        "OTO_ALPHA_EPS": ("eps", float),
        "OTO_ALPHA_MAX_STEP_L1": ("max_step_l1", float),
        "OTO_ALPHA_G_EMA_GAMMA": ("g_ema_gamma", float),
        "OTO_ALPHA_EMA_GAMMA": ("ema_gamma", float),
        "OTO_ALPHA_MOMENTUM": ("momentum", float),
        "OTO_ALPHA_START_AFTER_PERIOD": ("start_after_period", int),
        "OTO_ALPHA_UPDATE_STRIDE": ("update_stride", int),
        "OTO_ALPHA_MIN_GAP_STD": ("min_gap_std", float),
        "OTO_ALPHA_EVAL_BATCH_LIMIT": ("eval_batch_limit", int),
        "OTO_ALPHA_WARMUP_UPDATES": ("warmup_updates", int),
    }
    for env_key, (field, cast) in mapping.items():
        if env_key in os.environ:
            try:
                val = cast(os.environ[env_key])
                setattr(ALPHA_CFG, field, val)
            except Exception as e:
                print(f"[AlphaCFG] Failed to parse {env_key}='{os.environ[env_key]}': {e}")

# 模块导入时立即应用一次环境变量覆盖
override_alpha_cfg_from_env()

# 损失引导的 Alpha 调度器类
class LossGuidedAlphaScheduler:
    """
    该类用于学习一组权重 α（重要性代理），通过中心差分法估计梯度并进行优化。
    α 会被投影到单纯形（所有分量非负且和为 1）上。
    """

    def __init__(self, keys, init_weights=None, device="cuda", cfg: AlphaScheduleConfig = None):
        # 初始化设备
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.keys = list(keys)

        # 初始化 α 权重
        if init_weights is None:
            init_weights = torch.ones(len(self.keys), dtype=torch.float32)

        self.alpha = torch.as_tensor(init_weights, dtype=torch.float32, device=self.device)
        self.alpha = torch.clamp(self.alpha, min=1e-8)  # 避免为 0
        self.alpha = self.alpha / self.alpha.sum()      # 归一化至单纯形

        # 初始化动量和梯度 EMA 缓冲
        self.m = torch.zeros_like(self.alpha)      # α 的动量
        self.g_ema = torch.zeros_like(self.alpha)  # 差分梯度的 EMA

        self.backend = None  # 后端接口（由 HESSO 提供）

        if cfg is None:
            self.cfg = replace(ALPHA_CFG)
        elif isinstance(cfg, AlphaScheduleConfig):
            self.cfg = replace(cfg)
        else:
            self.cfg = AlphaScheduleConfig(**cfg)

    # --- 外部接口 ---
    def attach_backend(self, backend):
        # 绑定后端（提供实际模型和优化相关接口）
        self.backend = backend

    def get_alpha(self):
        # 获取当前的 α 权重
        return self.alpha

    def state_dict(self):
        # 保存调度器状态（用于 checkpoint）
        return {
            "alpha": self.alpha.detach().cpu(),
            "m": self.m.detach().cpu(),
            "g_ema": self.g_ema.detach().cpu(),
            "keys": self.keys,
        }

    def load_state_dict(self, sd):
        self.keys = list(sd["keys"])
        self.alpha = torch.as_tensor(sd["alpha"], dtype=torch.float32, device=self.device)
        self.alpha = torch.clamp(self.alpha, min=1e-8)
        self.alpha = self.alpha / self.alpha.sum()
        self.m = torch.as_tensor(sd["m"], dtype=torch.float32, device=self.device)
        self.g_ema = torch.as_tensor(sd.get("g_ema", torch.zeros_like(self.alpha)), dtype=torch.float32, device=self.device)

    def _record(self, event, **fields):
        if not self.cfg.diagnostic_dir:
            return
        folder = Path(self.cfg.diagnostic_dir)
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(event=event, period=int(self.backend.curr_pruning_period),
                   step=int(self.backend.num_steps) + int(event not in ('commit', 'rejected')), **fields)
        with (folder / 'zo.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')

    def check_commit(self, plan):
        expected = getattr(self, '_expected', None)
        match = None if expected is None else expected == (
            self.backend.curr_pruning_period, plan.selected)
        if match is False:
            self._record('rejected', selected=plan.selected, expected=expected[1], match=False)
            raise RuntimeError("Virtual and production pruning plans differ")
        self._record('commit', selected=plan.selected, raw=plan.raw,
                     shortfall=plan.shortfall, quota=plan.quota, match=match)
        self._expected = None

    @torch.no_grad()
    def _evaluate(self, model, criterion, batches, plan, ratio):
        modes = [(m, m.training) for m in model.modules()]
        buffers = [(b, b.clone()) for b in model.buffers()]
        backups, losses = [], []
        devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
        with torch.random.fork_rng(devices=devices):
            try:
                model.train(self.cfg.eval_train_mode)
                for group in self.backend.param_groups:
                    local = plan.local.get(id(group))
                    if local:
                        self.backend._apply_ratio_and_backup(group, local, ratio, backups)
                for x, y in batches:
                    if isinstance(x, dict):
                        output = model(**x)
                    elif isinstance(x, (tuple, list)):
                        output = model(*x)
                    else:
                        output = model(x)
                    loss = criterion(output, y)
                    if isinstance(loss, (tuple, list)):
                        loss = loss[0]
                    losses.append(loss.detach().reshape(()).clone())
                values = torch.stack(losses)
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Non-finite candidate loss")
                return values
            finally:
                self.backend._restore_from_backups(backups)
                for buffer, saved in buffers:
                    buffer.copy_(saved)
                for module, training in modes:
                    module.training = training

    def direction(self, gradient):
        return gradient

    @torch.no_grad()
    def propose(self, g):
        """Compute a trial step without committing optimizer state."""
        cfg, before, ema = self.cfg, self.alpha, self.g_ema
        # 梯度 EMA 平滑
        if cfg.g_ema_gamma > 0:
            ema = cfg.g_ema_gamma * self.g_ema + (1 - cfg.g_ema_gamma) * g
            g_eff = ema
        else:
            g_eff = g

        # 动量 + SGD 更新
        momentum = cfg.momentum * self.m + (1 - cfg.momentum) * g_eff if cfg.momentum > 0 else g_eff
        raw_new = self.alpha - cfg.lr * momentum
        raw_new = torch.clamp(raw_new, min=1e-8)
        raw_new = raw_new / raw_new.sum()

        unconstrained = (raw_new - before).abs().sum()
        # 信赖域裁剪（L1）
        if cfg.max_step_l1 is not None and cfg.max_step_l1 > 0:
            delta = raw_new - self.alpha
            l1 = delta.abs().sum()
            if l1 > cfg.max_step_l1:
                delta = delta * (cfg.max_step_l1 / (l1 + 1e-12))
            raw_new = self.alpha + delta
            raw_new = torch.clamp(raw_new, min=1e-8)
            raw_new = raw_new / raw_new.sum()

        # α EMA 平滑
        if cfg.ema_gamma > 0:
            result = (1 - cfg.ema_gamma) * self.alpha + cfg.ema_gamma * raw_new
            result = torch.clamp(result, min=1e-8)
            result = result / result.sum()
        else:
            result = raw_new

        return result, ema, momentum, unconstrained, g_eff

    @torch.no_grad()
    def update(self, model, criterion, inputs, targets, t_in_period=0):
        cfg, backend = self.cfg, self.backend
        started = time.perf_counter()
        is_warmup = backend.num_steps < backend.start_pruning_step
        cur_p = backend.curr_pruning_period
        if cur_p >= backend.pruning_periods:
            return
        ratio = 0.7 if is_warmup else cfg.eval_drop_ratio
        if cfg.eval_batch_limit < 1:
            raise ValueError("At least one evaluation microbatch is required")
        if ratio is None or not 0 <= ratio <= 1 or cfg.eps <= 0:
            raise ValueError("Invalid evaluation ratio or epsilon")
        backend.compute_grad_variant()
        backend._grad_variant_ready = True
        backend.compute_importance_scores()
        plan = backend.selection_plan()
        before = self.alpha.clone()
        if not is_warmup:
            self._expected = (cur_p, plan.selected)
        reason = None
        if not plan.quota or not plan.remaining:
            reason = 'empty_budget'
        elif cur_p < cfg.start_after_period or cur_p % max(1, cfg.update_stride):
            reason = 'interval'
        elif plan.gap is not None and plan.gap > cfg.min_gap_std:
            reason = 'gap'
        if cfg.diagnostic_dir:
            dest = Path(cfg.diagnostic_dir) / 'scores'
            dest.mkdir(parents=True, exist_ok=True)
            if not getattr(self, '_logged_config', False):
                self._record('config', config={**asdict(cfg), 'diagnostic_dir': str(dest.parent)},
                             divisible=int(backend.group_divisible),
                             quotas=list(map(int, backend.active_num_redundant_groups)),
                             layers=[dict(start=int(g['global_start_idx']), size=int(g['num_groups']),
                                          names=list(g['p_names'])) for g in backend.param_groups
                                     if g['is_prunable'] and not g['is_auxiliary']])
                self._logged_config = True
            np.savez_compressed(dest / f'step_{backend.num_steps+1:08d}.npz',
                used=np.asarray(backend.pruned_group_idxes, dtype=np.int64),
                **{key: torch.cat([group['_raw_scores'][key] for group in backend.param_groups
                    if group['is_prunable'] and not group['is_auxiliary']]).detach().cpu().float().numpy()
                    for key in self.keys})
            self._record('start', warmup=is_warmup, keys=self.keys, ratio=ratio,
                         alpha=before.tolist(), ema=self.g_ema.tolist(), eps=cfg.eps,
                         quota=plan.quota, remaining=plan.remaining, gap=plan.gap,
                         selected=plan.selected, raw=plan.raw, skip=reason)
        if reason:
            return
        pool = inputs if isinstance(inputs, (list, tuple)) else [(inputs, targets)]
        if not len(pool):
            raise ValueError("Empty alpha evaluation pool")
        count = min(len(pool), cfg.eval_batch_limit,
                    1 + (cur_p - cfg.start_after_period) // max(1, cfg.eval_batch_grow_every))
        cursor = getattr(self, '_eval_cursor', 0)
        indices = [(cursor + j) % len(pool) for j in range(count)]
        batches = [pool[j] for j in indices]
        if hasattr(self, 'search'):
            self.search(model, criterion, batches, indices, plan)
            self._eval_cursor = cursor + count
            return
        g = torch.zeros_like(before)
        for k, key in enumerate(self.keys):
            pair = []
            for sign in (1, -1):
                a = before.clone()
                a[k] += sign * cfg.eps
                a = a.clamp_min(1e-8)
                a = a / a.sum()
                proposal = backend.selection_plan(a)
                try:
                    values = self._evaluate(model, criterion, batches, proposal, ratio)
                except Exception as exc:
                    self._record('error', key=key, sign=sign, error=type(exc).__name__)
                    raise
                pair.append((proposal, values.mean()))
                if cfg.diagnostic_dir:
                    self._record('candidate', key=key, sign=sign, alpha=a.tolist(),
                                 weights=proposal.weights, raw=proposal.raw, selected=proposal.selected, ratio=ratio,
                                 shortfall=proposal.shortfall, batch_indices=indices,
                                 losses=values.tolist(), mean=values.mean().item())
            (pos, lp), (neg, lm) = pair
            g[k] = (lp - lm) / (2 * cfg.eps)
            if cfg.diagnostic_dir:
                self._record('coordinate', key=key, delta_loss=(lp-lm).item(),
                             switched=set(pos.selected) != set(neg.selected),
                             symmetric_difference=len(set(pos.selected) ^ set(neg.selected)),
                             gradient=g[k].item())
        self._eval_cursor = cursor + count

        direction = self.direction(g)
        self.alpha, self.g_ema, self.m, unconstrained, g_eff = self.propose(direction)

        # 更新后端的权重和聚合
        for i, k in enumerate(self.keys):
            self.backend.importance_score_criteria[k] = float(self.alpha[i].item())
        self.backend._reaggregate_overall_from_alpha(self.alpha)
        post = backend.selection_plan(self.alpha)
        if not is_warmup:
            self._expected = (cur_p, post.selected)
        if cfg.diagnostic_dir:
            self._record('update', alpha=self.alpha.tolist(), raw_gradient=g.tolist(), direction=direction.tolist(),
                         filtered_gradient=g_eff.tolist(), momentum=self.m.tolist(),
                         step_l1=(self.alpha-before).abs().sum().item(),
                         before_clip_l1=unconstrained.item(),
                         clipped=bool(cfg.max_step_l1 and cfg.max_step_l1 > 0 and
                                      unconstrained > cfg.max_step_l1),
                         selected=post.selected, changed=set(post.selected) != set(plan.selected),
                         forwards=2 * len(self.keys) * count,
                         seconds=time.perf_counter()-started)


# === 下面是给外部脚本使用的工具函数 ===

def build_alpha_loader(
    trainset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    n_alpha_val: Optional[int] = None,
    seed: Optional[int] = None,
):
    """
    从 trainset 固定随机采样若干样本，构造用于 α 更新的 DataLoader。
    注意：这里只用 Subset 视图，原始 trainset 仍可正常参与训练。
    """
    cfg = ALPHA_CFG
    if n_alpha_val is None:
        n_alpha_val = cfg.n_alpha_val
    if seed is None:
        seed = cfg.alpha_seed

    g = torch.Generator().manual_seed(seed)
    take = min(n_alpha_val, len(trainset))
    alpha_indices = torch.randperm(len(trainset), generator=g)[:take].tolist()

    alpha_subset = Subset(trainset, alpha_indices)
    alpha_loader = DataLoader(
        alpha_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return alpha_loader, alpha_subset


@torch.no_grad()
def cache_val_batches(
    loader,
    n: Optional[int],
    device: torch.device,
):
    """
    从给定的 loader 中缓存 n 个微批到指定设备，用于 α 更新。
    会循环遍历 loader，不会消耗原 loader 的数据。
    """
    if n is None:
        n = ALPHA_CFG.eval_batch_limit

    val_batches = []
    it = iter(loader)
    for _ in range(n):
        try:
            vx, vy = next(it)
        except StopIteration:
            it = iter(loader)
            vx, vy = next(it)
        vx = vx.to(device, non_blocking=True)
        vy = vy.to(device, non_blocking=True)
        val_batches.append((vx, vy))
    return val_batches


def prepare_alpha_eval_batches(
    trainset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
):
    """
    使用 ALPHA_CFG 中的超参，一站式准备 α 更新所需的:
      - α-Subset DataLoader
      - 缓存好的 eval 微批 (list[(vx, vy), ...])

    返回:
      val_batches, info_dict
    """
    cfg = ALPHA_CFG

    alpha_loader, alpha_subset = build_alpha_loader(
        trainset=trainset,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        n_alpha_val=cfg.n_alpha_val,
        seed=cfg.alpha_seed,
    )

    val_batches = cache_val_batches(
        loader=alpha_loader,
        n=cfg.eval_batch_limit,
        device=device,
    )

    info = {
        "n_alpha_val": len(alpha_subset),
        "alpha_batch_size": batch_size,
        "num_val_microbatches": len(val_batches),
    }
    return val_batches, info
