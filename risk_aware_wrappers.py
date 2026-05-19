import math
import numpy as np
import gymnasium as gym


class RiskAwareObservationWrapper(gym.ObservationWrapper):
    """
    Observation-only dimensionality reduction wrapper.

    Design goals:
    - keep action space untouched
    - aggregate high-dimensional EV states into risk-aware cluster features
    - avoid NaN/inf for empty clusters
    """

    CLUSTER_FEATURE_DIM = 6

    def __init__(
        self,
        env,
        cluster_count=71,
        high_risk_soc_threshold=0.30,
        departure_guard_steps=8,
        include_global_features=True,
        include_grid_features=True,
    ):
        super().__init__(env)
        self.cluster_count = int(max(1, cluster_count))
        self.high_risk_soc_threshold = float(high_risk_soc_threshold)
        self.departure_guard_steps = int(max(0, departure_guard_steps))
        self.include_global_features = bool(include_global_features)
        self.include_grid_features = bool(include_grid_features)

        self._global_feature_dim = 3 if self.include_global_features else 0
        self._grid_feature_dim = 3 if self.include_grid_features else 0
        obs_dim = self.cluster_count * self.CLUSTER_FEATURE_DIM + self._global_feature_dim + self._grid_feature_dim

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

    def _safe_env_attr(self, name, default=None):
        try:
            return self.env.get_wrapper_attr(name)
        except Exception:
            return getattr(self.env, name, default)

    def _cluster_id(self, cs_id, transformer_id, n_transformers):
        if n_transformers <= 0:
            n_transformers = 1
        base = int(transformer_id) % n_transformers

        # If there are more clusters than transformers, split each transformer into micro-buckets.
        buckets_per_transformer = int(math.ceil(self.cluster_count / float(n_transformers)))
        if buckets_per_transformer <= 1:
            return base % self.cluster_count

        local_bucket = int(cs_id) % buckets_per_transformer
        return int((base * buckets_per_transformer + local_bucket) % self.cluster_count)

    def _ev_metrics(self, ev, current_step):
        if ev is None:
            return 0.0, 0.0, 0.0, 0.0

        battery_capacity = max(float(getattr(ev, "battery_capacity", 0.0)), 1e-6)
        current_capacity = float(getattr(ev, "current_capacity", 0.0))
        desired_capacity = float(getattr(ev, "desired_capacity", current_capacity))
        departure_step = float(getattr(ev, "time_of_departure", current_step))

        soc = np.clip(current_capacity / battery_capacity, 0.0, 1.0)
        gap = max(0.0, desired_capacity - current_capacity)
        gap_norm = np.clip(gap / battery_capacity, 0.0, 1.0)

        rem_steps = max(0.0, departure_step - float(current_step))
        urgency = 1.0 / (1.0 + rem_steps)

        departure_risk = rem_steps <= float(self.departure_guard_steps)
        soc_risk = soc < self.high_risk_soc_threshold
        high_risk = 1.0 if (soc_risk or (departure_risk and gap > 0.0)) else 0.0

        return float(gap_norm), float(urgency), float(soc), float(high_risk)

    def _cluster_port_capacity(self, charging_stations, n_transformers):
        cap = np.zeros(self.cluster_count, dtype=np.float32)
        for cs in charging_stations:
            cs_id = int(getattr(cs, "id", 0))
            tr_id = int(getattr(cs, "connected_transformer", cs_id % max(1, n_transformers)))
            c_id = self._cluster_id(cs_id, tr_id, n_transformers)
            cap[c_id] += float(max(1, int(getattr(cs, "n_ports", 1))))

        # Protect against division by zero when a cluster has no mapped ports.
        cap = np.maximum(cap, 1.0)
        return cap

    def _build_obs(self):
        charging_stations = self._safe_env_attr("charging_stations", [])
        current_step = int(self._safe_env_attr("current_step", 0))
        simulation_length = max(1, int(self._safe_env_attr("simulation_length", 1)))
        n_transformers = int(self._safe_env_attr("number_of_transformers", 1))

        counts = np.zeros(self.cluster_count, dtype=np.float32)
        gap_sum = np.zeros(self.cluster_count, dtype=np.float32)
        urg_sum = np.zeros(self.cluster_count, dtype=np.float32)
        min_soc = np.full(self.cluster_count, np.inf, dtype=np.float32)
        max_urg = np.zeros(self.cluster_count, dtype=np.float32)
        high_risk_count = np.zeros(self.cluster_count, dtype=np.float32)

        cluster_cap = self._cluster_port_capacity(charging_stations, n_transformers)

        for cs in charging_stations:
            cs_id = int(getattr(cs, "id", 0))
            tr_id = int(getattr(cs, "connected_transformer", cs_id % max(1, n_transformers)))
            c_id = self._cluster_id(cs_id, tr_id, n_transformers)

            evs_connected = getattr(cs, "evs_connected", [])
            for ev in evs_connected:
                if ev is None:
                    continue

                gap_norm, urgency, soc, high_risk = self._ev_metrics(ev, current_step)
                counts[c_id] += 1.0
                gap_sum[c_id] += gap_norm
                urg_sum[c_id] += urgency
                min_soc[c_id] = min(min_soc[c_id], soc)
                max_urg[c_id] = max(max_urg[c_id], urgency)
                high_risk_count[c_id] += high_risk

        obs = []
        for c in range(self.cluster_count):
            cnt = counts[c]
            if cnt > 0.0:
                mean_gap = float(gap_sum[c] / cnt)
                mean_urg = float(urg_sum[c] / cnt)
                min_soc_c = float(min_soc[c])
                max_urg_c = float(max_urg[c])
                high_risk_ratio = float(high_risk_count[c] / cnt)
            else:
                mean_gap = 0.0
                mean_urg = 0.0
                min_soc_c = 0.0
                max_urg_c = 0.0
                high_risk_ratio = 0.0

            occ_norm = float(np.clip(cnt / cluster_cap[c], 0.0, 1.0))
            obs.extend([
                occ_norm,
                float(np.clip(mean_gap, 0.0, 1.0)),
                float(np.clip(mean_urg, 0.0, 1.0)),
                float(np.clip(min_soc_c, 0.0, 1.0)),
                float(np.clip(max_urg_c, 0.0, 1.0)),
                float(np.clip(high_risk_ratio, 0.0, 1.0)),
            ])

        if self.include_global_features:
            step_progress = float(current_step) / float(simulation_length)
            price_signal = 0.0
            load_signal = 0.0

            charge_prices = self._safe_env_attr("charge_prices", None)
            if charge_prices is not None:
                try:
                    t_idx = int(np.clip(current_step, 0, charge_prices.shape[1] - 1))
                    price_signal = float(np.mean(charge_prices[:, t_idx]))
                except Exception:
                    price_signal = 0.0

            current_power_usage = self._safe_env_attr("current_power_usage", None)
            if current_power_usage is not None:
                try:
                    p_idx = int(np.clip(current_step - 1, 0, len(current_power_usage) - 1))
                    load_signal = float(current_power_usage[p_idx])
                except Exception:
                    load_signal = 0.0

            obs.extend([
                float(np.clip(step_progress, 0.0, 1.0)),
                float(np.tanh(price_signal)),
                float(np.tanh(load_signal / 1000.0)),
            ])

        if self.include_grid_features:
            # Grid-aware risk context (normalized) so policy can proactively avoid violations.
            violation_ratio = 0.0
            mean_violation_norm = 0.0
            max_violation_norm = 0.0

            node_voltage = self._safe_env_attr("node_voltage", None)
            if node_voltage is not None:
                try:
                    v = np.asarray(node_voltage)
                    if v.ndim == 2:
                        v_idx = int(np.clip(current_step - 1, 0, v.shape[1] - 1))
                        vm = v[:, v_idx]
                    else:
                        vm = v.reshape(-1)

                    raw_violation = np.maximum(np.abs(1.0 - vm) - 0.05, 0.0)
                    # Normalize by 0.05 p.u. (distance from 0.95/1.05 to 0.90/1.10 band).
                    violation_norm = np.clip(raw_violation / 0.05, 0.0, 1.0)

                    if violation_norm.size > 0:
                        violation_ratio = float(np.mean(raw_violation > 0.0))
                        mean_violation_norm = float(np.mean(violation_norm))
                        max_violation_norm = float(np.max(violation_norm))
                except Exception:
                    violation_ratio = 0.0
                    mean_violation_norm = 0.0
                    max_violation_norm = 0.0

            obs.extend([
                float(np.clip(violation_ratio, 0.0, 1.0)),
                float(np.clip(mean_violation_norm, 0.0, 1.0)),
                float(np.clip(max_violation_norm, 0.0, 1.0)),
            ])

        obs = np.asarray(obs, dtype=np.float32)
        np.nan_to_num(obs, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        return obs

    def observation(self, observation):
        # The input observation is intentionally ignored;
        # we rebuild a compact risk-aware representation from env internals.
        return self._build_obs()
