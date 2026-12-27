"""Discrete candidate policies. Only search losses enter choose()."""
import math
import time
import numpy as np
import torch
from only_train_once.optimizer.alpha_scheduler import LossGuidedAlphaScheduler


def choose(rule, pool, base, shared):
    if rule == 'E':
        return min(pool, key=lambda k:pool[k].mean())
    ref = pool[base]
    protected, normal = [], []
    use_structure = rule in ('G','H','guard2','guard0')
    cutoff = {'F':.02, 'G':.015, 'H':.02, 'guard2':.02, 'plain15':.015,
              'vote2':.02, 'guard0':0., 'gain':0.}[rule]
    for key, values in pool.items():
        if key == base or (use_structure and (key-base)&shared):
            continue
        diff = ref-values
        if diff.mean() <= 1e-7:
            continue
        if use_structure and (base-key)&shared:
            protected.append(key)
        elif diff.mean() >= cutoff*ref.mean():
            if rule in ('H','vote2') and (len(diff)<3 or (diff>1e-7).sum()<math.ceil(.75*len(diff))):
                continue
            normal.append(key)
    return min(protected or normal, key=lambda k:pool[k].mean(), default=base)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


class Direct(LossGuidedAlphaScheduler):
    @torch.no_grad()
    def search(self, model, criterion, batches, indices, plan):
        t0 = stamp()
        before=self.alpha
        p=self.backend.curr_pruning_period
        base=frozenset(plan.selected)
        if not hasattr(self,'shared'):
            self.shared={i for g in self.backend.param_groups if g['is_prunable']
                         and not g['is_auxiliary'] and len(g['p_names'])>3
                         for i in range(g['global_start_idx'],g['global_start_idx']+g['num_groups'])}
            assert len(self.shared)==112
        proposals=[]
        plans={base:plan}
        weights={base:before}
        for i,key in enumerate(self.keys):
            for sign in (1,-1):
                a=before.clone()
                a[i]+=sign*self.cfg.eps
                a=a.clamp_min(1e-8)
                a=a/a.sum()
                trial=self.backend.selection_plan(a)
                k=frozenset(trial.selected)
                proposals.append((key,sign,a,trial,k))
                plans.setdefault(k,trial)
                # First representative in coordinate/sign order. Never drift on unchanged sets.
                weights.setdefault(k,a)
        raw=[q[-1] for q in proposals]
        if self.arm!='E' and base not in raw:
            raw.append(base)
        distinct=list(dict.fromkeys(raw))
        todo=[] if distinct==[base] else distinct
        def evaluate(keys):
            t=stamp()
            values=[self._evaluate(model,criterion,batches,plans[k],0.).cpu().numpy().astype(float)
                    for k in keys]
            return values,stamp()-t
        def decide(unique):
            t=stamp()
            keys=todo if unique else raw
            v,elapsed=evaluate(keys)
            pool=dict(zip(keys,v))
            result=choose(self.arm,pool,base,self.shared) if pool else base
            return result,pool,elapsed,stamp()-t
        generation=stamp()-t0
        # Paired same-state wall timing every fifth period; compare before any mutation.
        bench=p%5==0
        if bench and (p//5+self.seed)%2:
            ref,rpool,raw_s,raw_total=decide(False)
        selected,pool,eval_s,total=decide(True)
        if bench:
            if not (p//5+self.seed)%2:
                ref,rpool,raw_s,raw_total=decide(False)
            assert ref==selected
            for k,v in pool.items():
                np.testing.assert_allclose(rpool[k],v,rtol=1e-6,atol=1e-7)
        else:
            raw_s=raw_total=0.
        t=stamp()
        self.alpha=weights[selected]
        self.backend.importance_score_criteria.update(zip(self.keys,self.alpha.tolist()))
        self.backend._reaggregate_overall_from_alpha(self.alpha)
        post=self.backend.selection_plan(self.alpha)
        assert frozenset(post.selected)==selected
        self._expected=(p,post.selected)
        apply_s=stamp()-t

        # Only after the production decision: evaluate missing baselines and held-out controls.
        t=stamp()
        audit_pool=dict(pool)
        if base not in audit_pool and todo:
            audit_pool[base]=evaluate([base])[0][0]
        choices={'before':base,'actual':selected}
        if todo:
            for rule in ('E','F','G','H','guard2','plain15','vote2','guard0','gain'):
                options={q[-1]:pool[q[-1]] for q in proposals} if rule=='E' else audit_pool
                choices[rule]=choose(rule,options,base,self.shared)
        else:
            choices.update(dict.fromkeys(('E','F','G','H','guard2','plain15','vote2','guard0','gain'),base))
        assert choices[self.arm]==selected
        held=self.probe_data[3]
        ix=[(p*4+i)%len(held) for i in range(4)]
        diagnostic={k:self._evaluate(model,criterion,[held[i] for i in ix],plans[k],0.).tolist()
                    for k in dict.fromkeys(choices.values())} if todo else {base:None}
        trace={name:dict(selected=plans[k].selected,losses=diagnostic[k]) for name,k in choices.items()}
        diag_s=stamp()-t
        for key,sign,a,trial,k in proposals:
            self._record('candidate',key=key,sign=sign,alpha=a.tolist(),selected=trial.selected,
                         losses=pool[k].tolist() if k in pool else None,batch_indices=indices)
        self._record('update',clipped=False,alpha=self.alpha.tolist(),step_l1=(self.alpha-before).abs().sum().item(),
                     selected=post.selected,changed=selected!=base,forwards=len(todo)*len(indices))
        self._record('search',arm=self.arm,baseline=plan.selected,
                     ref_losses=audit_pool[base].tolist() if todo else None,
                     protect=sorted((base-selected)&self.shared),risk=sorted((selected-base)&self.shared),
                     held=trace,held_batches=ix,raw=len(raw),unique=len(distinct),evaluated=len(todo),
                     batches=len(indices),generation_s=generation,apply_s=apply_s,eval_s=eval_s,
                     decision_s=total,benchmark=bench,raw_eval_s=raw_s,raw_decision_s=raw_total,
                     diagnostic_s=diag_s)
