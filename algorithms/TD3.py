
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Implementation of Twin Delayed Deep Deterministic Policy Gradients (TD3)
# Paper: https://arxiv.org/abs/1802.09477

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, mlp_hidden_dim, mlp_hidden_dim2=None):
        super(Actor, self).__init__()

        if mlp_hidden_dim2 is None:
            mlp_hidden_dim2 = mlp_hidden_dim

        self.l1 = nn.Linear(state_dim, mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(mlp_hidden_dim)
        self.l2 = nn.Linear(mlp_hidden_dim, mlp_hidden_dim2)
        self.ln2 = nn.LayerNorm(mlp_hidden_dim2)
        self.l3 = nn.Linear(mlp_hidden_dim2, action_dim)

        self.max_action = max_action

    def forward(self, state):
        a = F.silu(self.ln1(self.l1(state)))
        a = F.silu(self.ln2(self.l2(a)))
        return torch.tanh(self.l3(a))

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, mlp_hidden_dim, mlp_hidden_dim2=None):

        super(Critic, self).__init__()

        if mlp_hidden_dim2 is None:
            mlp_hidden_dim2 = mlp_hidden_dim

        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(mlp_hidden_dim)
        self.l2 = nn.Linear(mlp_hidden_dim, mlp_hidden_dim2)
        self.ln2 = nn.LayerNorm(mlp_hidden_dim2)
        self.l3 = nn.Linear(mlp_hidden_dim2, 1)

        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, mlp_hidden_dim)
        self.ln4 = nn.LayerNorm(mlp_hidden_dim)
        self.l5 = nn.Linear(mlp_hidden_dim, mlp_hidden_dim2)
        self.ln5 = nn.LayerNorm(mlp_hidden_dim2)
        self.l6 = nn.Linear(mlp_hidden_dim2, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        #use elu activation and layer normalization
        q1 = F.silu(self.ln1(self.l1(sa)))
        q1 = F.silu(self.ln2(self.l2(q1)))
        q1 = self.l3(q1)

        q2 = F.silu(self.ln4(self.l4(sa)))
        q2 = F.silu(self.ln5(self.l5(q2)))
        q2 = self.l6(q2)
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.silu(self.ln1(self.l1(sa)))
        q1 = F.silu(self.ln2(self.l2(q1)))
        q1 = self.l3(q1)
        return q1

class TD3(object):
    def __init__(
            self,
            state_dim,
            action_dim,
            max_action,
            device,
            ph_coeff=1,
            discount=0.99,
            tau=0.005,
            policy_noise=0.2,
            noise_clip=0.5,
            policy_freq=2,
            mlp_hidden_dim=256,
            mlp_hidden_dim2=None,
            loss_fn=None,
            transition_fn=None,
            **kwargs
    ):
        self.device = device

        self.actor = Actor(state_dim, action_dim, max_action,
                           mlp_hidden_dim, mlp_hidden_dim2).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=3e-4)

        self.critic = Critic(state_dim, action_dim, mlp_hidden_dim, mlp_hidden_dim2).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=3e-4)

        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.max_norm = 0.5

        self.ph_coeff = ph_coeff
        self.safety_layer = kwargs.get('safety_layer', None)
        self.safety_layer_requires_state = bool(kwargs.get('safety_layer_requires_state', False))

        self.total_it = 0
        self.loss_dict = {
            'critic_loss': 0,
            'physics_loss': 0,
            'actor_loss': 0
        }

    def select_action(self, state, **kwargs):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()

    def _apply_safety_layer(self, state, action):
        if self.safety_layer is None:
            return action, None
        if hasattr(self.safety_layer, 'to'):
            self.safety_layer = self.safety_layer.to(state.device)
        if hasattr(self.safety_layer, 'train'):
            self.safety_layer.train(self.actor.training)
        if self.safety_layer_requires_state:
            safe_action, cert = self.safety_layer(state, action)
        else:
            safe_action, cert = self.safety_layer(action)
        return safe_action, cert

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1

        # Sample replay buffer
        state, action, next_state, reward, not_done = replay_buffer.sample(
            batch_size)

        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)

            next_raw_action = (
                self.actor_target(next_state) + noise
            ).clamp(-self.max_action, self.max_action)
            next_action, _ = self._apply_safety_layer(next_state, next_raw_action)

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.discount * target_Q

        # Get current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)
        critic_q_mean = current_Q1.mean().item()

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + \
            F.mse_loss(current_Q2, target_Q)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        for param in self.critic.parameters():
            if param.grad is not None:
                critic_grad_norm += param.grad.data.norm(2).item() ** 2
        critic_grad_norm = critic_grad_norm ** 0.5
        # torch.nn.utils.clip_grad_norm_(
        #     self.critic.parameters(), max_norm=self.max_norm)
        self.critic_optimizer.step()

        self.loss_dict['critic_loss'] = critic_loss.item()
        self.loss_dict['critic_grad_norm'] = critic_grad_norm
        self.loss_dict['critic_q_mean'] = critic_q_mean
        self.loss_dict['current_q_mean'] = critic_q_mean
        self.loss_dict['target_q_mean'] = target_Q.mean().item()

        # Delayed policy updates
        if self.total_it % self.policy_freq == 0:
            raw_action = self.actor(state)
            safe_action, cert = self._apply_safety_layer(state, raw_action)
            actor_q = self.critic.Q1(state, safe_action)
            actor_loss = -actor_q.mean()
            if cert is not None and isinstance(cert, dict) and 'lambda' in cert:
                actor_loss = actor_loss + 1e-3 * (1.0 - cert['lambda'].mean())

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()

            actor_grad_norm = 0.0
            for param in self.actor.parameters():
                if param.grad is not None:
                    actor_grad_norm += param.grad.data.norm(2).item() ** 2
            actor_grad_norm = actor_grad_norm ** 0.5

            # torch.nn.utils.clip_grad_norm_(
            #     self.actor.parameters(), max_norm=self.max_norm)

            self.actor_optimizer.step()

            self.loss_dict['actor_loss'] = actor_loss.item()
            self.loss_dict['actor_grad_norm'] = actor_grad_norm
            self.loss_dict['actor_q_mean'] = actor_q.mean().item()

            if cert is not None and isinstance(cert, dict):
                lambda_vals = cert.get('lambda', None)
                if lambda_vals is not None:
                    self.loss_dict['ray_lambda_mean'] = lambda_vals.mean().item()
                    self.loss_dict['ray_lambda_min'] = lambda_vals.min().item()
                    self.loss_dict['ray_lambda_p05'] = torch.quantile(lambda_vals, 0.05).item()
                    self.loss_dict['ray_lambda_p50'] = torch.quantile(lambda_vals, 0.50).item()
                    self.loss_dict['ray_lambda_p95'] = torch.quantile(lambda_vals, 0.95).item()
                    self.loss_dict['ray_shield_activation_rate'] = (lambda_vals < 0.999).float().mean().item()

                backup_feasible = cert.get('backup_feasible', None)
                if backup_feasible is not None:
                    self.loss_dict['ray_backup_feasible_rate'] = backup_feasible.float().mean().item()
                backup_violation = cert.get('backup_violation', None)
                if backup_violation is not None:
                    self.loss_dict['ray_backup_max_violation'] = backup_violation.max().item()

                ratio_nan_count = cert.get('ratio_nan_count', None)
                if ratio_nan_count is not None:
                    self.loss_dict['ray_ratio_nan_count'] = ratio_nan_count.float().mean().item()
                ratio_inf_count = cert.get('ratio_inf_count', None)
                if ratio_inf_count is not None:
                    self.loss_dict['ray_ratio_inf_count'] = ratio_inf_count.float().mean().item()

                raw_action_saturation = cert.get('raw_action_saturation', None)
                if raw_action_saturation is not None:
                    self.loss_dict['raw_action_saturation_rate'] = raw_action_saturation.mean().item()

                action_delta_mean = cert.get('action_delta_mean', None)
                if action_delta_mean is not None:
                    self.loss_dict['ray_action_delta_mean'] = action_delta_mean.mean().item()

                raw_action_norm = cert.get('raw_action_norm', None)
                if raw_action_norm is not None:
                    self.loss_dict['raw_action_norm'] = raw_action_norm.mean().item()

                safe_action_norm = cert.get('safe_action_norm', None)
                if safe_action_norm is not None:
                    self.loss_dict['safe_action_norm'] = safe_action_norm.mean().item()

                mean_abs_safe_raw = cert.get('mean_abs_safe_raw', None)
                if mean_abs_safe_raw is not None:
                    self.loss_dict['mean_abs_safe_raw'] = mean_abs_safe_raw.mean().item()

                v_dir_norm = cert.get('v_dir_norm', None)
                if v_dir_norm is not None:
                    self.loss_dict['v_dir_norm'] = v_dir_norm.mean().item()

                v_dir_min = cert.get('v_dir_min', None)
                if v_dir_min is not None:
                    self.loss_dict['v_dir_min'] = v_dir_min.min().item()

                v_dir_max = cert.get('v_dir_max', None)
                if v_dir_max is not None:
                    self.loss_dict['v_dir_max'] = v_dir_max.max().item()

                base_voltage_min = cert.get('base_voltage_min', None)
                if base_voltage_min is not None:
                    self.loss_dict['base_voltage_min'] = base_voltage_min.min().item()

                base_voltage_max = cert.get('base_voltage_max', None)
                if base_voltage_max is not None:
                    self.loss_dict['base_voltage_max'] = base_voltage_max.max().item()

                v_pred_raw_min = cert.get('v_pred_raw_min', None)
                if v_pred_raw_min is not None:
                    self.loss_dict['v_pred_raw_min'] = v_pred_raw_min.min().item()

                v_pred_raw_max = cert.get('v_pred_raw_max', None)
                if v_pred_raw_max is not None:
                    self.loss_dict['v_pred_raw_max'] = v_pred_raw_max.max().item()

                p_bus_norm = cert.get('p_bus_norm', None)
                if p_bus_norm is not None:
                    self.loss_dict['p_bus_norm'] = p_bus_norm.mean().item()

                p_bus_min = cert.get('p_bus_min', None)
                if p_bus_min is not None:
                    self.loss_dict['p_bus_min'] = p_bus_min.min().item()

                p_bus_max = cert.get('p_bus_max', None)
                if p_bus_max is not None:
                    self.loss_dict['p_bus_max'] = p_bus_max.max().item()

                active_upper_count = cert.get('active_upper_count', None)
                if active_upper_count is not None:
                    self.loss_dict['active_upper_count'] = active_upper_count.float().mean().item()

                active_lower_count = cert.get('active_lower_count', None)
                if active_lower_count is not None:
                    self.loss_dict['active_lower_count'] = active_lower_count.float().mean().item()

                # NEW: repair + constraint reduction metrics
                repair_action_norm = cert.get('repair_action_norm', None)
                if repair_action_norm is not None:
                    self.loss_dict['repair_action_norm'] = repair_action_norm.mean().item()

                repair_active_rate = cert.get('repair_active_rate', None)
                if repair_active_rate is not None:
                    self.loss_dict['repair_active_rate'] = repair_active_rate.mean().item()

                active_bus_count = cert.get('active_bus_count', None)
                if active_bus_count is not None:
                    self.loss_dict['active_bus_count'] = active_bus_count.mean().item()

                total_buses = cert.get('total_buses', None)
                if total_buses is not None:
                    self.loss_dict['total_buses'] = total_buses.mean().item()

                constraint_reduction_ratio = cert.get('constraint_reduction_ratio', None)
                if constraint_reduction_ratio is not None:
                    self.loss_dict['constraint_reduction_ratio'] = constraint_reduction_ratio.mean().item()

                base_over_v = cert.get('base_over_voltage_count', None)
                if base_over_v is not None:
                    self.loss_dict['base_over_voltage_count'] = base_over_v.mean().item()

                base_under_v = cert.get('base_under_voltage_count', None)
                if base_under_v is not None:
                    self.loss_dict['base_under_voltage_count'] = base_under_v.mean().item()

            # Update the frozen target models
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data)

            # input()

        return self.loss_dict

    def save(self, filename):
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.critic_optimizer.state_dict(),
                   filename + "_critic_optimizer")

        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(),
                   filename + "_actor_optimizer")

    def load(self, filename, map_location=None):
        self.critic.load_state_dict(torch.load(filename + "_critic", weights_only=True, map_location=map_location))
        self.critic_optimizer.load_state_dict(
            torch.load(filename + "_critic_optimizer", weights_only=True, map_location=map_location))
        self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(torch.load(filename + "_actor", weights_only=True, map_location=map_location))
        self.actor_optimizer.load_state_dict(
            torch.load(filename + "_actor_optimizer", weights_only=True, map_location=map_location))
        self.actor_target = copy.deepcopy(self.actor)
