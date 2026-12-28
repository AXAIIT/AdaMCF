"""A-F fixed banks. Only search CE enters the production decision."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from only_train_once.optimizer.alpha_scheduler import LossGuidedAlphaScheduler

SPEC = json.loads(Path(__file__).with_name("pools.json").read_text(encoding="utf8"))
BANK = SPEC["bank"]
POOLS = SPEC["pools"]
assert all(min(w) >= 0 and abs(sum(w) - 1) < 1e-6 for w in BANK.values())
assert set(POOLS["E"]) < set(POOLS["F"])


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


class Bank(LossGuidedAlphaScheduler):
    def rules(self):
        return POOLS[self.arm]

    @torch.no_grad()
    def search(self, model, criterion, batches, indices, plan):
        start = stamp()
        assert list(self.keys) == [
            "l1_avg_magnitude",
            "rms_magnitude",
            "cosine_similarity",
            "fisher",
            "grad_weight_product",
        ]
        b = self.backend
        p = b.curr_pruning_period
        bank = self.rules()
        before = self.alpha.clone()
        weights = {
            k: torch.tensor(BANK[k], device=self.device, dtype=torch.float32)
            for k in bank
        }
        plans = {k: b.selection_plan(w) for k, w in weights.items()}
        ids = {k: tuple(sorted(v.selected)) for k, v in plans.items()}
        unique = list(dict.fromkeys(ids.values()))
        first = {key: next(k for k in bank if ids[k] == key) for key in unique}
        generation = stamp() - start
        # All arms use the same cyclic search schedule without a ramp-up.
        search_idx = [(4 * p + i) % len(self.probe_data[2]) for i in range(4)]
        batches = [self.probe_data[2][i] for i in search_idx]
        losses = {}
        if len(unique) > 1:
            for key, k in first.items():
                losses[key] = self._evaluate(
                    model, criterion, batches, plans[k], 0.0
                ).tolist()
        scored = stamp()
        winner = min(bank, key=lambda k: np.mean(losses[ids[k]])) if losses else bank[0]
        chosen = ids[winner]
        self.alpha = weights[winner]
        b.importance_score_criteria.update(zip(self.keys, self.alpha.tolist()))
        b._reaggregate_overall_from_alpha(self.alpha)
        post = b.selection_plan(self.alpha)
        assert tuple(sorted(post.selected)) == chosen
        self._expected = (p, post.selected)
        decided = stamp()
        # Diagnostics after the decision. Include matched counterfactual E on F's state.
        if "equal" not in plans:
            plans["equal"] = b.selection_plan(
                torch.tensor(BANK["equal"], device=self.device)
            )
        equal = tuple(sorted(plans["equal"].selected))
        traces = {"equal": plans["equal"], "actual": post, "prior": plan}
        shadow = None
        if self.arm == "F":
            shadow = (
                min(POOLS["E"], key=lambda k: np.mean(losses[ids[k]]))
                if losses
                else "equal"
            )
            traces["E"] = plans[shadow]
        held = self.probe_data[3]
        ix = [(4 * p + i) % len(held) for i in range(4)]
        hcache = {}
        diagnostics = {}
        for name, v in traces.items():
            key = tuple(sorted(v.selected))
            if key not in hcache:
                hcache[key] = self._evaluate(
                    model, criterion, [held[i] for i in ix], v, 0.0
                ).tolist()
            diagnostics[name] = {"selected": v.selected, "losses": hcache[key]}
        audit = stamp()
        shared = {
            i
            for g in b.param_groups
            if g["is_prunable"] and not g["is_auxiliary"] and len(g["p_names"]) > 3
            for i in range(
                g["global_start_idx"], g["global_start_idx"] + g["num_groups"]
            )
        }
        assert len(shared) == 112
        self._record(
            "decision",
            arm=self.arm,
            rule=winner,
            alpha=self.alpha.tolist(),
            prior_alpha=before.tolist(),
            shadow=shadow,
            choices={k: unique.index(ids[k]) for k in bank},
            sets=[{"ids": list(key), "search": losses.get(key)} for key in unique],
            search_idx=search_idx,
            held_idx=ix,
            held=diagnostics,
            unique=len(unique),
            raw=len(bank),
            forwards=4 * len(losses),
            audit_forwards=4 * len(hcache),
            changed=set(chosen) != set(equal),
            swaps=len(set(chosen) - set(equal)),
            shared=sorted(shared.intersection(chosen)),
            generation_s=generation,
            eval_s=scored - start - generation,
            apply_s=decided - scored,
            decision_s=decided - start,
            diagnostic_s=audit - decided,
        )
