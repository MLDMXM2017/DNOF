# -*- coding: utf-8 -*-
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn

torch.set_float32_matmul_precision('high')


class DNOFLightning(pl.LightningModule):

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        is_regression: bool = False,
        height: int = 6,
        n_trees: int = 10,
        ensemble_method: str = 'weighted',
        wt_init: bool = True,
        reg_hidden: int = 0,
        gating_a: float = 1.0,
        noise_sigma: float = 0.1,
        gating_activation: str = 'relu',
        gating_hidden_layers: List[int] = None,
        use_feature_selection: bool = True,
        selection_rate: float = 0.8,
        learning_rate: float = 1e-2,
        optimizer: str = 'adam',
        weight_decay: float = 0.0,
        scheduler: str = None,
        loss_fn: Optional[nn.Module] = None,
        metrics: Optional[Dict[str, nn.Module]] = None,
    ):
        super().__init__()

        self.save_hyperparameters()

        self.dnof = DNOF(
            in_dim=in_dim,
            out_dim=out_dim,
            is_regression=is_regression,
            height=height,
            n_trees=n_trees,
            ensemble_method=ensemble_method,
            wt_init=wt_init,
            reg_hidden=reg_hidden,
            gating_a=gating_a,
            noise_sigma=noise_sigma,
            gating_activation=gating_activation,
            gating_hidden_layers=gating_hidden_layers,
            use_feature_selection=use_feature_selection,
            selection_rate=selection_rate,
        )

        if loss_fn is None:
            self.loss_fn = nn.MSELoss() if is_regression else nn.CrossEntropyLoss()
        else:
            self.loss_fn = loss_fn

        self.metrics = metrics if metrics is not None else {}
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.scheduler_name = scheduler

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dnof(x)

    def configure_optimizers(self):
        name = self.optimizer_name.lower()
        if name == 'adam':
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif name == 'sgd':
            optimizer = torch.optim.SGD(
                self.parameters(), lr=self.learning_rate,
                weight_decay=self.weight_decay, momentum=0.9)
        else:
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        if self.scheduler_name is None:
            return optimizer
        return {'optimizer': optimizer}

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, 'train')

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        return self._shared_step(batch, batch_idx, 'val')

    def _shared_step(self, batch, batch_idx, stage: str):
        x, y = batch
        y_pred = self(x)
        if self.hparams.is_regression:
            loss = self.loss_fn(y_pred.squeeze(), y)
        else:
            loss = self.loss_fn(y_pred, y)
        self.log(f'{stage}_loss', loss, prog_bar=True)
        return {'loss': loss, 'preds': y_pred, 'targets': y}


class DNOF(nn.Module):
    # Full DNOF model

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        is_regression: bool = False,
        height: int = 6,
        n_trees: int = 10,
        ensemble_method: str = 'weighted',
        wt_init: bool = True,
        reg_hidden: int = 0,
        gating_a: float = 1.0,
        noise_sigma: float = 0.1,
        gating_activation: str = 'relu',
        gating_hidden_layers: List[int] = None,
        use_feature_selection: bool = True,
        selection_rate: float = 0.8,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.is_regression = is_regression
        self.height = height
        self.n_trees = n_trees
        self.use_feature_selection = use_feature_selection
        self.selection_rate = selection_rate

        # Global context network g(x)
        self.global_guidance_net = GlobalGuidanceNet(
            input_dim=in_dim,
            a=gating_a,
            noise_sigma=noise_sigma,
            activation=gating_activation,
            hidden_layer_list=gating_hidden_layers or [max(32, in_dim // 2)],
        )

        # N independently parameterized tree gating networks, one per tree
        self.feature_selectors = nn.ModuleList([
            FeatureSelector(
                input_dim=in_dim,
                a=gating_a,
                noise_sigma=noise_sigma,
                activation=gating_activation,
                selection_rate=selection_rate,
                tree_id=i,
            ) for i in range(n_trees)
        ])

        # Unified Oblique Decision Network
        self.uodn = UODN(
            in_dim=in_dim,
            out_dim=out_dim,
            is_regression=is_regression,
            height=height,
            n_trees=n_trees,
            wt_init=wt_init,
            reg_hidden=reg_hidden,
        )

        # Learnable ensemble weight logits, normalized by softmax at inference
        if ensemble_method == 'weighted':
            self.ensemble_logits = nn.Parameter(torch.ones(n_trees) / n_trees)
        else:
            self.ensemble_logits = None

        self.register_buffer('global_feature_importance', torch.zeros(in_dim))
        for i in range(n_trees):
            self.register_buffer(f'tree_feature_importance_{i}', torch.zeros(in_dim))
        self.tree_feature_importances = [
            getattr(self, f'tree_feature_importance_{i}') for i in range(n_trees)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        if self.use_feature_selection:
            # Step 1: global context vector g(x).
            global_guidance = self.global_guidance_net.compute_global_guidance(x)
            self._update_global_feature_stats(global_guidance.detach())
        else:
            global_guidance = None

        tree_feature_masks = []
        tree_feature_scores = []
        for tree_idx, selector in enumerate(self.feature_selectors):
            # Step 2: tree-specific feature scores and masks m_i(x).
            feature_mask, feature_scores = selector(x, global_guidance)
            tree_feature_masks.append(feature_mask)
            tree_feature_scores.append(feature_scores)
            self._update_tree_feature_stats(tree_idx, feature_scores.detach())

        if self.use_feature_selection:
            # Step 3: masked per-tree inputs x_i = x * m_i.
            x_multi_tree = self._apply_tree_masks(x, tree_feature_masks)
        else:
            x_multi_tree = x.unsqueeze(1).repeat(1, self.n_trees, 1)
        # Step 4: all trees evaluated by the shared UODN.
        tree_outputs = self.uodn(x_multi_tree)

        # Step 5: adaptive aggregation of tree outputs.
        if self.ensemble_logits is not None:
            ensemble_weights = torch.softmax(self.ensemble_logits, dim=0)
            final_output = (tree_outputs * ensemble_weights.view(1, -1, 1)).sum(dim=1)
        else:
            final_output = tree_outputs.mean(dim=1)

        return final_output

    def _apply_tree_masks(self, x, tree_feature_masks):
        masks_tensor = torch.stack(tree_feature_masks, dim=1)
        x_expanded = x.unsqueeze(1).repeat(1, self.n_trees, 1)
        return x_expanded * masks_tensor

    def _update_global_feature_stats(self, global_guidance):
        if global_guidance is not None:
            batch_importance = global_guidance.mean(dim=0)
            batch_importance = batch_importance.to(self.global_feature_importance.device)
            self.global_feature_importance = (
                0.9 * self.global_feature_importance + 0.1 * batch_importance)

    def _update_tree_feature_stats(self, tree_idx, feature_scores):
        if feature_scores is not None:
            batch_importance = feature_scores.mean(dim=0)
            tree_importance = self.tree_feature_importances[tree_idx]
            batch_importance = batch_importance.to(tree_importance.device)
            buffer_tensor = getattr(self, f'tree_feature_importance_{tree_idx}')
            buffer_tensor.data = 0.9 * tree_importance + 0.1 * batch_importance

    def get_feature_importance(self):
        return {
            'global': self.global_feature_importance,
            'trees': [imp for imp in self.tree_feature_importances],
        }


class GlobalGuidanceNet(nn.Module):
    # MLP producing the global context vector g(x) that conditions every tree selector.

    def __init__(self, input_dim: int, a: float, noise_sigma: float,
                 activation: str, hidden_layer_list: list):
        super().__init__()
        self.a = a
        self.act = self._get_activation(activation)

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layer_list:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self.act)
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, input_dim))
        self.network = nn.Sequential(*layers)

    def _get_activation(self, activation: str):
        activations = {'relu': nn.ReLU(), 'sigmoid': nn.Sigmoid(), 'tanh': nn.Tanh()}
        return activations.get(activation, nn.ReLU())

    def compute_global_guidance(self, x):
        return self.network(x)


class FeatureSelector(nn.Module):

    def __init__(self, input_dim: int, a: float, noise_sigma: float,
                 activation: str, selection_rate: float, tree_id: int):
        super().__init__()
        self.tree_id = tree_id
        self.selection_rate = selection_rate
        self.noise_sigma = noise_sigma
        self.a = a

        self.selector_net = nn.Sequential(
            nn.Linear(input_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Tanh(),
        )

        self.bias = nn.Parameter(torch.randn(input_dim) * 0.1)

    def forward(self, x, global_guidance=None):
        if global_guidance is not None:
            combined_input = torch.cat([x, global_guidance], dim=1)
        else:
            combined_input = torch.cat([x, torch.ones_like(x)], dim=1)

        base_weights = self.selector_net(combined_input)
        feature_scores = base_weights + self.bias.unsqueeze(0)
        feature_mask = self._create_feature_mask(feature_scores)
        return feature_mask, feature_scores

    def _create_feature_mask(self, feature_scores):
        # Top-k hard masking
        feature_dim = feature_scores.shape[1]

        if self.selection_rate >= 1.0:
            return torch.ones_like(feature_scores)

        k = int(self.selection_rate * feature_dim)
        _, topk_indices = torch.topk(feature_scores.abs(), k, dim=1)
        mask = torch.zeros_like(feature_scores)
        mask.scatter_(1, topk_indices, 1.0)

        if self.training and self.noise_sigma > 0:
            # Gaussian noise on masks during training only
            noise = torch.randn_like(mask) * self.noise_sigma
            mask = torch.clamp(mask + noise, 0, 1)
        return mask


class UODN(nn.Module):
    # Unified Oblique Decision Network: N oblique trees of height H share one linear split layer

    def __init__(self, in_dim: int, out_dim: int, is_regression: bool = False,
                 height: int = 6, n_trees: int = 10, wt_init: bool = True, reg_hidden: int = 0):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.is_regression = is_regression
        self.height = height
        self.n_trees = n_trees

        self.num_leaves = 2 ** height
        self.num_nodes = 2 ** height - 1
        self.wt_init = wt_init

        state_dim, action_dim, W, B, init_leaves = genDT(
            dim_in=in_dim, dim_out=out_dim, num_leaf=self.num_leaves)
        L, A = self.leaves_to_weight(init_leaves, len(B))

        self._initialize_network_layers(W, B, L, A)

        if not self.is_regression:
            repeated_A = np.tile(A, n_trees)
            self.mpool = MultiTreeMaxPool(repeated_A, n_trees, out_dim)

    def leaves_to_weight(self, init_leaves, num_nodes):
        num_leaves = len(init_leaves)
        L = np.zeros((num_leaves, 2 * num_nodes))
        A = np.zeros(num_leaves)

        for ix, leaf in enumerate(init_leaves):
            if len(leaf[0]) > 0:
                L[ix][leaf[0]] = 1
            if len(leaf[1]) > 0:
                L[ix][[nx + num_nodes for nx in leaf[1]]] = 1
            A[ix] = np.argmax(leaf[-1])
        return L, A

    def _initialize_network_layers(self, W, B, L, A):
        self.linear1 = nn.Linear(self.in_dim, self.num_nodes)
        if self.wt_init:
            with torch.no_grad():
                self.linear1.weight.data = torch.tensor(W, dtype=torch.float32)
                nn.init.orthogonal_(self.linear1.weight)
                nn.init.zeros_(self.linear1.bias)

        self.reluP = nn.ReLU()
        self.reluM = nn.ReLU()

        self.linear2 = nn.Linear(2 * self.num_nodes, self.num_leaves, bias=False)
        self.linear2.weight.data = torch.tensor(L, dtype=torch.float32)
        self.linear2.weight.requires_grad = False

        if self.is_regression:
            self.softmax = nn.Softmax(dim=-1)
            self.regression_layer = nn.Linear(self.num_leaves * self.n_trees, 1)

    def forward(self, x_multi_tree):
        # Shared oblique splits: ReLU+(Wx) and ReLU+(-Wx) give the 2M branch
        # activations, and the fixed path matrix L maps branches to leaf scores.
        batch_size, n_trees, in_dim = x_multi_tree.shape

        x_flat = x_multi_tree.view(-1, in_dim)
        x_nodes = self.linear1(x_flat)
        x_combined = torch.cat((self.reluP(x_nodes), self.reluM(-x_nodes)), dim=1)
        x_leaves = self.linear2(x_combined)
        x_leaves = x_leaves.view(batch_size * n_trees, self.num_leaves)

        if self.is_regression:
            x_leaves = self.softmax(x_leaves)
            x_hard = Sparser1.apply(x_leaves)
            x_leaves = x_hard - 0.5 * x_leaves.detach() + 0.5 * x_leaves
            output_flat = self.regression_layer(x_leaves)
        else:
            output_flat = self.mpool(x_leaves)

        return output_flat.view(batch_size, n_trees, -1)


class MultiTreeMaxPool(nn.Module):
    # Per-tree leaf-to-class aggregation: leaves sharing a class assignment are
    # combined by max, following the tree output definition in the UODN subsection.

    def __init__(self, leaf_actions, n_trees, out_dim):
        super().__init__()
        self.n_trees = n_trees
        self.out_dim = out_dim

        if hasattr(leaf_actions, 'detach'):
            leaf_actions = leaf_actions.detach().cpu().numpy()
        else:
            leaf_actions = np.array(leaf_actions)

        total_leaves = len(leaf_actions)
        leaves_per_tree = total_leaves // n_trees

        self.tree_groups = []
        for tree_idx in range(n_trees):
            start = tree_idx * leaves_per_tree
            end = total_leaves if tree_idx == n_trees - 1 else start + leaves_per_tree
            tree_leaf_actions = leaf_actions[start:end]

            node_groups = [np.where(tree_leaf_actions == action)[0]
                           for action in np.unique(tree_leaf_actions)]
            self.tree_groups.append(node_groups)

    def forward(self, x):
        batch_size, total_leaves = x.size()
        leaves_per_tree = total_leaves // self.n_trees

        out = torch.zeros((batch_size, self.out_dim), dtype=x.dtype, device=x.device)
        for tree_idx in range(self.n_trees):
            start = tree_idx * leaves_per_tree
            end = total_leaves if tree_idx == self.n_trees - 1 else start + leaves_per_tree
            tree_x = x[:, start:end]

            tree_output = torch.zeros((batch_size, len(self.tree_groups[tree_idx])),
                                      dtype=x.dtype, device=x.device)
            for i, group in enumerate(self.tree_groups[tree_idx]):
                valid_group = group[group < tree_x.size(1)]
                if len(valid_group) > 0:
                    tree_output[:, i], _ = torch.max(tree_x[:, valid_group], dim=1)
            out += tree_output / self.n_trees
        return out


class Sparser1(torch.autograd.Function):
    # Straight-through top-1 leaf selection used in the regression branch.

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = torch.zeros_like(input)
        output[torch.arange(input.shape[0]), input.argmax(-1)] = 1
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone()


def genDT(dim_in=784, dim_out=10, num_leaf=8):
    num_nodes = num_leaf - 1
    W = np.random.randn(num_nodes, dim_in)
    B = np.random.randn(num_nodes)
    init_leaves = generate_complete_binary_tree(num_leaf=num_leaf, dim_out=dim_out)
    return dim_in, dim_out, W, B, init_leaves


def generate_complete_binary_tree(num_leaf, dim_out):
    leaf_action = [0] * dim_out
    height = math.ceil(math.log2(num_leaf))
    leaf_nodes_lists = []
    stack = [(0, [], [])]
    controller_num = 0

    while stack:
        node, left_parents, right_parents = stack.pop()
        left_child = 2 * node + 1
        right_child = 2 * node + 2

        if len(left_parents) + len(right_parents) >= height:
            leaf_act = leaf_action.copy()
            leaf_act[controller_num] = 1
            controller_num += 1
            if controller_num == dim_out:
                controller_num = 0
            leaf_nodes_lists.append([left_parents, right_parents, leaf_act])
        else:
            stack.append((right_child, left_parents.copy(), right_parents + [node]))
            stack.append((left_child, left_parents + [node], right_parents.copy()))

    assert len(leaf_nodes_lists) == num_leaf, 'The number of leaf nodes is not correct'
    return leaf_nodes_lists
