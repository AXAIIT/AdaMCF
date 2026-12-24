"""Paired probes. No diagnostic labels enter the production gradient."""
import copy
import json
from pathlib import Path

import torch
from only_train_once.optimizer.alpha_scheduler import LossGuidedAlphaScheduler


def log(path, **row):
    with Path(path).open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


class Paired(LossGuidedAlphaScheduler):
    def _record(self, event, **fields):
        if event == 'start':
            self.candidates = []
        if event == 'candidate':
            self.candidates.append(fields)
        super()._record(event, **fields)

    @torch.no_grad()
    def direction(self, g):
        p = self.backend.curr_pruning_period
        rng = torch.Generator().manual_seed(self.seed + 70000 + p)
        signs = (2*torch.randint(2, g.shape, generator=rng)-1).to(g)
        if self.arm == 'random':
            return g * signs
        model, criterion, pool, held = self.probe_data
        ix = [(p*4+i) % len(held) for i in range(4)]
        check = [held[i] for i in ix]
        search = [pool[i] for i in self.candidates[0]['batch_indices']]
        cache = {}
        def measure(plan, split, ratio):
            key = (tuple(sorted(plan.selected)), split, ratio)
            if key not in cache:
                cache[key] = self._evaluate(model, criterion, check if split=='held' else search,
                                            plan, ratio)
            return cache[key]

        rows, values = [], []
        for c in self.candidates:
            plan = self.backend.selection_plan(torch.tensor(c['alpha'], device=self.device))
            assert plan.selected == c['selected']
            pair = [measure(plan,'search',r) for r in (0.,.7)]
            pair.append(measure(plan,'held',0.))
            assert abs(pair[int(self.arm=='soft')].mean().item()-c['mean']) < 1e-6
            values.append(torch.stack([v.mean() for v in pair]))
            rows.append(dict(key=c['key'], sign=c['sign'], selected=c['selected'],
                             hard=pair[0].tolist(), soft=pair[1].tolist(), held=pair[2].tolist()))
        losses = torch.stack(values)
        hard, soft, ref = ((losses[::2]-losses[1::2])/(2*self.cfg.eps)).T
        assert torch.allclose(g, hard if self.arm=='hard' else soft, atol=1e-6)
        proposals = {'before':self.alpha, 'hard':self.propose(hard)[0],
                     'soft':self.propose(soft)[0], 'random':self.propose(hard*signs)[0]}
        steps = {k:(proposals[k]-self.alpha).abs().sum().item() for k in ('hard','soft')}
        radius = min(steps.values())
        if radius > 1e-7:
            for k in steps:
                proposals[k+'_matched'] = self.alpha + (proposals[k]-self.alpha)*(radius/steps[k])
        decisions = {}
        self.branches = {}
        for name,a in proposals.items():
            plan = self.backend.selection_plan(a)
            v = measure(plan,'held',0.)
            decisions[name] = dict(alpha=a.tolist(), selected=plan.selected,
                                   losses=v.tolist(), mean=v.mean().item())
            if name in ('before','hard','soft','random'):
                self.branches[name] = (a.clone(),plan.selected)
        log('paired.jsonl',period=p, held_batches=ix, candidates=rows, hard=hard.tolist(),
            soft=soft.tolist(), held=ref.tolist(), signs=signs.tolist(),
            decisions=decisions, steps=steps, held_threshold=1e-7)
        return g


def fork(model, opt, alpha, selected):
    """Copy the post-backward state, sharing neither SGD buffers nor parameters."""
    clone = copy.deepcopy(model)
    memo = {}
    for a,b in zip(model.parameters(),clone.parameters()):
        memo[id(a)] = b
        if a.grad is not None:
            b.grad = a.grad.detach().clone()
    branch = type(opt).__new__(type(opt))
    branch.__dict__ = opt.__dict__.copy()
    # LRScheduler installs an instance-level step wrapper bound to the source optimizer.
    branch.__dict__.pop('step',None)
    for name in ('param_groups','auxiliary_param_groups','first_moment_grads',
                 'second_moment_grads','pruned_group_idxes','importance_score_criteria'):
        setattr(branch,name,copy.deepcopy(getattr(opt,name),memo))
    branch.importance_score_criteria.update(zip(opt._alpha_keys,alpha.tolist()))
    branch.alpha_scheduler = LossGuidedAlphaScheduler(opt._alpha_keys, device=opt.device)
    branch.alpha_scheduler.attach_backend(branch)
    branch.alpha_scheduler._expected = (opt.curr_pruning_period, selected)
    return clone,branch
