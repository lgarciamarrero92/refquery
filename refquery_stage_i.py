"""Stage I training for the RefQuery model.

The module prepares source-domain appliance and mains windows, trains the
shared encoder and multitask head, and saves the artefacts required by
Stage II and Stage III.
"""
import json
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from nilmtk import DataSet
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (Concatenate, Conv1D, Dense, Flatten, Input,
                                     Layer, MaxPooling1D, Multiply, Reshape, Subtract)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

class BinaryF1(tf.keras.metrics.Metric):
    """Binary F1 score at the fixed 0.5 activation threshold."""
    def __init__(self, name="f1", threshold=0.5, dtype=None, **kwargs):
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.float32)  # (N,)
        y_pred = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)  # (N,)

        y_pred_bin = tf.cast(y_pred >= self.threshold, tf.float32)

        tp = tf.reduce_sum(y_pred_bin * y_true)
        fp = tf.reduce_sum(y_pred_bin * (1.0 - y_true))
        fn = tf.reduce_sum((1.0 - y_pred_bin) * y_true)

        if sample_weight is not None:
            sample_weight = tf.cast(tf.reshape(sample_weight, [-1]), tf.float32)
            tp = tf.reduce_sum(sample_weight * y_pred_bin * y_true)
            fp = tf.reduce_sum(sample_weight * y_pred_bin * (1.0 - y_true))
            fn = tf.reduce_sum(sample_weight * (1.0 - y_pred_bin) * y_true)

        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)

    def result(self):
        precision = self.tp / (self.tp + self.fp + K.epsilon())
        recall    = self.tp / (self.tp + self.fn + K.epsilon())
        return 2.0 * precision * recall / (precision + recall + K.epsilon())

    def reset_state(self):
        for v in (self.tp, self.fp, self.fn):
            v.assign(0.0)

    def reset_states(self):
        self.reset_state()

class L2Normalize(tf.keras.layers.Layer):
    """Apply L2 normalization to each embedding."""
    def __init__(self, axis=1, eps=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
        self.eps = eps

    def call(self, x):
        s = tf.reduce_sum(tf.square(x), axis=self.axis, keepdims=True)
        return x * tf.math.rsqrt(tf.maximum(s, self.eps))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"axis": self.axis, "eps": self.eps})
        return cfg
class RefQuery:
    """Prepare source-domain data and train the Stage I RefQuery models."""

    def __init__(
        self,
        frequency,
        sequence_length,
        power_threshold=20,
        min_window_gap_s = 0,
        random_seed = 42,
        embedding_size=128,
        head_size = 128,
        pred_idx = None,
        disaggregator_model_path = "best_disaggregator_model.h5",
        head_model_path = "best_head_model.h5",
        embedding_model_path = "best_embedding_model.h5",
        normalization_path = "norm.json",
    ):

        self.frequency = frequency
        self.min_window_gap_s = min_window_gap_s
        self.sequence_length = sequence_length
        self.pred_idx = pred_idx if pred_idx is not None else sequence_length // 2
        self.power_threshold = power_threshold
        self.disaggregator_model_path = disaggregator_model_path
        self.head_model_path = head_model_path
        self.embedding_model_path = embedding_model_path
        self.normalization_path = normalization_path
        self.embedding_size = embedding_size
        self.head_size = head_size

        self.train_datasets = []
        self.target_appliances = None
        self.random_seed = random_seed

        self.type_mapping = {}

    def add_train_dataset(self, path, buildings_info, mains_ac_type='active', appliance_ac_type='active'):
        """Register source-domain buildings and time ranges for Stage I training."""
        dataset_info = {
            'path': path,
            'buildings': buildings_info,
            'mains_ac_type': mains_ac_type,
            'appliance_ac_type': appliance_ac_type
        }
        self.train_datasets.append(dataset_info)
        print(f"Added dataset {path} with buildings {list(buildings_info.keys())}")

    def set_target_appliances(self, appliances, type_mapping=None):
        """Select appliance types and optional mappings used to merge meter labels."""
        self.target_appliances = appliances
        self.type_mapping = type_mapping if type_mapping else {}
        print(f"Set target appliances: {self.target_appliances}")
        if self.type_mapping:
            print(f"Using type mapping: {self.type_mapping}")

    def dropna(self, mains_df, appliance_df):
        """Drop missing readings and retain timestamps common to both signals."""
        mains_df = mains_df.dropna()
        appliance_df = appliance_df.dropna()
        ix = mains_df.index.intersection(appliance_df.index)
        mains_df = mains_df.loc[ix]
        appliance_df = appliance_df.loc[ix]

        return mains_df, appliance_df
    
    def load_data(self):
        """
        Load aligned mains and appliance sequences from every registered
        source-domain building. Meters with the same mapped appliance type
        are summed before window preparation.
        """
        appliance_type_sequences = {}
        mains_type_sequences = {}

        appliance_type_total_wh = {}

        datasets = self.train_datasets

        for dataset_info in datasets:
            dataset_path = dataset_info['path']
            mains_ac_type = dataset_info['mains_ac_type']
            appliance_ac_type = dataset_info['appliance_ac_type']

            print(f"Loading dataset from {dataset_path}")
            dataset = DataSet(dataset_path)

            for building, building_data in dataset_info['buildings'].items():
                print(f"  Loading data for building {building} from {building_data['start_time']} to {building_data['end_time']}")
                elec = dataset.buildings[building].elec
                dataset.set_window(start=building_data['start_time'], end=building_data['end_time'])

                try:
                    mains_power_series = next(elec.mains().load(
                        physical_quantity='power', ac_type=mains_ac_type, sample_period=self.frequency
                    ))
                except (KeyError, StopIteration):
                    print(f"Could not load mains data for building {building}. Skipping.")
                    continue

                appliance_meter_groups = {}

                for meter in elec.meters_directly_downstream_of_mains().meters:
                    if ('power', appliance_ac_type) not in meter.available_columns():
                        continue

                    raw_type = meter.appliances[0].identifier.type
                    mapped_type = self.type_mapping.get(raw_type, raw_type)

                    if self.target_appliances and mapped_type not in self.target_appliances:
                        continue

                    appliance_meter_groups.setdefault(mapped_type, []).append(meter)

                for appliance_type, meters in appliance_meter_groups.items():
                    appliance_df = None
                    valid_meters = 0

                    for meter in meters:
                        try:
                            temp_df = next(meter.load(
                                physical_quantity='power',
                                ac_type=appliance_ac_type,
                                sample_period=self.frequency
                            ))
                        except (KeyError, StopIteration):
                            print(f"  Skipping invalid meter for appliance '{appliance_type}' in building {building}.")
                            continue

                        if temp_df is None or len(temp_df.columns) == 0:
                            print(
                                f"  Skipping meter with no matching power columns "
                                f"for appliance '{appliance_type}' in building {building} "
                                f"(ac_type={appliance_ac_type})."
                            )
                            continue

                        temp_df = temp_df.iloc[:, [0]]  # first available power column

                        if appliance_df is None:
                            appliance_df = temp_df
                        else:
                            appliance_df = appliance_df.add(temp_df, fill_value=0)

                        valid_meters += 1

                    if valid_meters == 0 or appliance_df is None:
                        continue

                    mains_aligned, appliance_df = self.dropna(mains_power_series, appliance_df)

                    appliance_type_sequences.setdefault(appliance_type, []).append(appliance_df.values)
                    mains_type_sequences.setdefault(appliance_type, []).append(mains_aligned.values)

                    seq_total_wh = appliance_df.values.sum() * (self.frequency / 3600.0)
                    appliance_type_total_wh[appliance_type] = appliance_type_total_wh.get(appliance_type, 0.0) + seq_total_wh

                    print(f"    Aggregated {valid_meters} meters for appliance '{appliance_type}' in building {building}.")
                    print(f"    Sequence energy for '{appliance_type}' in building {building}: {seq_total_wh:.2f} Wh")

        print("Total sequences loaded per appliance type:")
        for appliance in appliance_type_sequences:
            n_app_seqs = len(appliance_type_sequences[appliance])
            n_mains_seqs = len(mains_type_sequences[appliance])
            total_wh = appliance_type_total_wh.get(appliance, 0.0)
            total_kwh = total_wh / 1000.0

            print(
                f"  {appliance}: {n_app_seqs} appliance sequences, "
                f"{n_mains_seqs} mains sequences, "
                f"total consumption = {total_wh:.2f} Wh ({total_kwh:.3f} kWh)"
            )

        return appliance_type_sequences, mains_type_sequences

    def compute_on_mask(
        self,
        ap_seq,
        *,
        threshold_watts,
        window_hours: float,
        min_on_s: float = 3.0,
        min_off_s: float = 3.0,
    ):
        """
        Build a binary ON mask from an appliance power sequence.

        A centered moving minimum removes the local baseline before applying
        the power threshold. Short ON intervals are removed and short OFF
        gaps are bridged using durations converted with ``self.frequency``.

        Returns:
        mask : np.uint8 array (N,), values in {0,1}.
        """
        from collections import deque

        if threshold_watts is None:
            raise ValueError("`threshold_watts` (Watts) is required.")
        if window_hours is None or float(window_hours) <= 0:
            raise ValueError("`window_hours` must be a positive number (hours).")
        if not hasattr(self, "frequency"):
            raise AttributeError("Expected `self.frequency` (seconds per sample).")

        sample_period_s = float(self.frequency)  # seconds per sample

        # Convert the baseline window from hours to samples.
        win = max(1, int(round(float(window_hours) * 3600.0 / sample_period_s)))
        if win % 2 == 0:
            win += 1
        pad = win // 2

        x = np.asarray(ap_seq, dtype=np.float32).ravel()
        x[np.isnan(x)] = 0.0
        N = x.size
        if N == 0:
            return np.zeros(0, dtype=np.uint8)

        def moving_min_centered(a, window, pad_):
            ap = np.pad(a, (pad_, pad_), mode="edge")
            dq = deque()
            out = np.empty(ap.size - window + 1, dtype=a.dtype)
            for i, val in enumerate(ap):
                while dq and ap[dq[-1]] >= val:
                    dq.pop()
                dq.append(i)
                if dq[0] <= i - window:
                    dq.popleft()
                if i >= window - 1:
                    out[i - (window - 1)] = ap[dq[0]]
            return out

        baseline  = moving_min_centered(x, win, pad)
        detrended = x - baseline
        detrended[detrended < 0.0] = 0.0

        mask = (detrended > float(threshold_watts)).astype(np.uint8)

        # Convert duration settings from seconds to samples.
        def to_samples_ge1(seconds: float) -> int:
            return max(1, int(round(float(seconds) / sample_period_s)))

        min_on_samples = to_samples_ge1(min_on_s)
        bridge_off_samples = to_samples_ge1(min_off_s)

        def rle_runs(b):
            i = 0
            while i < N:
                v = b[i]
                j = i + 1
                while j < N and b[j] == v:
                    j += 1
                yield int(v), i, j  # (value, start, end)
                i = j

        if min_on_samples > 1:
            for v, s, e in list(rle_runs(mask)):
                if v == 1 and (e - s) < min_on_samples:
                    mask[s:e] = 0

        if bridge_off_samples > 0:
            for v, s, e in list(rle_runs(mask)):
                if v == 0 and (e - s) < bridge_off_samples:
                    left_on  = (s > 0) and (mask[s - 1] == 1)
                    right_on = (e < N) and (mask[e] == 1)
                    if left_on and right_on:
                        mask[s:e] = 1

        return mask.astype(np.uint8)

    def split_valid_subsequences(self, power_series, mask, max_sequences=None):
        """
        For each ON run in `mask`, return one window start index of length L centered
        on the run's midpoint. Only include runs for which the centered window
        fully fits within the signal (no clipping).

        Returns
        -------
        List[int]: start indices (one per ON run, centered, fully inside array)
        """
        if not hasattr(self, "sequence_length") or int(self.sequence_length) <= 0:
            raise AttributeError("Expected positive `self.sequence_length` (samples).")

        L = int(self.sequence_length)

        x = np.asarray(power_series, dtype=np.float32).ravel()
        m = np.asarray(mask).astype(np.uint8).ravel()

        if x.size != m.size:
            raise ValueError("`power_series` and `mask` must have the same length.")
        N = x.size
        if N == 0 or N < L:
            return []

        on_runs = []
        i = 0
        while i < N:
            if m[i] == 1:
                j = i + 1
                while j < N and m[j] == 1:
                    j += 1
                on_runs.append((i, j))
                i = j
            else:
                i += 1

        if not on_runs:
            return []

        starts = []
        for s, e in on_runs:
            c = (s + e) // 2
            start = c - (L // 2)
            if start >= 0 and (start + L) <= N:
                starts.append(int(start))

        if max_sequences is not None:
            starts = starts[:int(max_sequences)]

        return starts
    
    def _fit_z_normalizers(self, ref_signals, query_signals, y_power):
        """Fit z-score statistics for reference windows, mains, and power."""
        def _mean_std(x: np.ndarray):
            x = np.asarray(x, dtype=np.float32)
            if x.size == 0:
                return 0.0, 1.0
            m = float(np.mean(x))
            s = float(np.std(x))
            return m, (s if s > 0 else 1.0)

        q_mean, q_std = _mean_std(query_signals.reshape(-1))
        r_mean, r_std = _mean_std(ref_signals.reshape(-1))
        p_mean, p_std = _mean_std(y_power.reshape(-1))

        self._query_mean = q_mean
        self._query_std  = q_std
        self._ref_mean   = r_mean
        self._ref_std    = r_std
        self._power_mean = p_mean
        self._power_std  = p_std

    def save_normalization(self):
        """Write the normalization statistics required by later stages."""
        path = self.normalization_path
        payload = {
            "version": 2,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sequence_length": int(self.sequence_length),
            "pred_idx": int(self.pred_idx),
            "frequency": float(self.frequency),
            "query_mean": float(getattr(self, "_query_mean", 0.0)),
            "query_std":  float(getattr(self, "_query_std",  1.0)),
            "ref_mean":   float(getattr(self, "_ref_mean",   0.0)),
            "ref_std":    float(getattr(self, "_ref_std",    1.0)),
            "power_mean": float(getattr(self, "_power_mean", 0.0)),
            "power_std":  float(getattr(self, "_power_std",  1.0)),
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[norm] Saved normalization to '{path}'")

    def prepare_data(self, appliance_type_sequences, mains_type_sequences):
        """Build normalized reference/query windows and seq2point targets."""
        L = self.sequence_length
        gap_samples = max(1, int(self.min_window_gap_s / self.frequency))
        rng = random.Random(getattr(self, "random_seed", None))

        pred_idx = max(0, min(L - 1, int(self.pred_idx)))
        left_pad = pred_idx
        right_pad = L - 1 - pred_idx

        ref_signals, query_signals, y_power, y_on, window_keys = [], [], [], [], []

        for ap_type, ap_seqs in appliance_type_sequences.items():
            mains_seqs = mains_type_sequences.get(ap_type, [])
            if not mains_seqs:
                print(f"No mains data for '{ap_type}'. Skipping.")
                continue

            for mains_idx, (ap_seq, mains_seq) in enumerate(zip(ap_seqs, mains_seqs)):
                if ap_seq is None or mains_seq is None:
                    continue

                ap_seq = np.asarray(ap_seq, dtype=np.float32).ravel()
                mains_seq = np.asarray(mains_seq, dtype=np.float32).ravel()
                if len(ap_seq) < L:
                    continue

                mask_full = self.compute_on_mask(
                    ap_seq,
                    threshold_watts=self.power_threshold,
                    window_hours=24,
                    min_on_s=60,
                    min_off_s=300,
                ).astype(np.float32)

                starts = self.split_valid_subsequences(ap_seq, mask_full)

                if not starts:
                    continue

                ref_bank = [ap_seq[s:s + L].astype(np.float32, copy=True) for s in starts]

                if not ref_bank:
                    continue

                ap_pad = np.pad(ap_seq, (left_pad, right_pad), mode='edge')
                mains_pad = np.pad(mains_seq, (left_pad, right_pad), mode='edge')
                mask_pad = np.pad(mask_full, (left_pad, right_pad), mode='constant', constant_values=0)

                for start in range(0, len(ap_seq), gap_samples):
                    end = start + L

                    seg_ap = ap_pad[start:end]
                    seg_mains = mains_pad[start:end]
                    seg_mask = mask_pad[start:end]

                    selected_ref = rng.choice(ref_bank)

                    seg_mains = seg_mains - np.min(seg_mains, axis=0, keepdims=True)
                    seg_ap    = seg_ap    - np.min(seg_ap,    axis=0, keepdims=True)
                    selected_ref = selected_ref - np.min(selected_ref, axis=0, keepdims=True)

                    query_signals.append(seg_mains)

                    y_on.append(seg_mask[pred_idx])
                    y_power.append(seg_ap[pred_idx])


                    ref_signals.append(selected_ref)
                    window_keys.append(f"{ap_type}_{mains_idx}")

        query_signals = np.asarray(query_signals, dtype=np.float32).reshape(-1, L, 1)
        ref_signals   = np.asarray(ref_signals,   dtype=np.float32).reshape(-1, L, 1)

        y_power = np.asarray(y_power, dtype=np.float32).reshape(-1, 1, 1)
        y_on    = np.asarray(y_on,    dtype=np.float32).reshape(-1, 1, 1)

        # Fit and save the normalization statistics for this Stage-I run.
        self._fit_z_normalizers(ref_signals, query_signals, y_power)
        self.save_normalization()

        eps = 1e-12
        query_signals = (query_signals - self._query_mean) / (self._query_std + eps)
        ref_signals   = (ref_signals   - self._ref_mean)   / (self._ref_std + eps)
        y_power       = (y_power       - self._power_mean) / (self._power_std + eps)

        print(
            f"Prepared {len(query_signals)} samples "
            f"(window gap >= {gap_samples} samples = {gap_samples * self.frequency:.1f}s) | pred_idx={pred_idx}"
        )

        return ref_signals, query_signals, y_power, y_on, window_keys

    def build_feature_extractor(self, embedding_size, normalize=False, return_raw=False):
        """Build the shared one-dimensional CNN feature extractor."""
        
        input_signal = Input(shape=(self.sequence_length, 1))

        x = Conv1D(32, 3, activation="relu", strides=2, padding="same")(input_signal)
        x = MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

        x = Conv1D(32, 3, activation="relu", strides=1, padding="same")(x)
        x = MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

        x = Conv1D(64, 3, activation="relu", strides=1, padding="same")(x)
        x = MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

        x = Conv1D(64, 3, activation="relu", strides=1, padding="same")(x)
        x = MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

        x = Conv1D(128, 3, activation="relu", strides=1, padding="same")(x)
        x = MaxPooling1D(pool_size=2, strides=2, padding="same")(x)

        x = Flatten()(x)

        if return_raw:
            return Model(inputs=input_signal, outputs=x)

        feature_embedding = Dense(embedding_size, activation=None)(x)

        if normalize:
            feature_embedding = L2Normalize(axis=1, name="feat_l2norm")(feature_embedding)

        return Model(inputs=input_signal, outputs=feature_embedding)
    
    def build_disaggregation_model(self):
        """Build the Stage I model with power-regression and ON/OFF heads."""
        feature_extractor = self.build_feature_extractor(
            self.embedding_size,
            normalize=True
        )
        ref_signal   = Input(shape=(self.sequence_length, 1), name="ref_signal")
        query_signal = Input(shape=(self.sequence_length, 1), name="query_signal")

        query_features = feature_extractor(query_signal)
        ref_features   = feature_extractor(ref_signal)

        combined_features = Concatenate(name="combined_features")([ref_features, query_features])

        diff    = Subtract(name="rq_diff")([query_features, ref_features])   # (B, E)
        sq_diff = Multiply(name="rq_sqdiff")([diff, diff])                  # (B, E)
        prod    = Multiply(name="rq_prod")([query_features, ref_features])  # (B, E)

        combined_plus = Concatenate(name="combined_features_plus")(
            [combined_features, sq_diff, prod]  # (B, 2E + E + E) = (B, 4E)
        )

        x = Dense(self.head_size, activation="relu", name="shared_fc_1")(combined_plus)
        x = Dense(self.head_size, activation="relu", name="shared_fc_2")(x)

        output_units = 1
        
        cls_out = Dense(
            output_units,
            activation="sigmoid",
            name="onoff_classification"
        )(x)

        delta_z = Dense(output_units, activation='relu', name="delta_power_z")(x)

        gated_delta = Multiply()([cls_out, delta_z])
        
        b_off = float(-self._power_mean / self._power_std)

        # Keep the zero-power baseline fixed in normalized power space.
        power_z_layer = Dense(
            output_units,
            activation=None,
            use_bias=True,
            kernel_initializer=tf.keras.initializers.Ones(),
            bias_initializer=tf.keras.initializers.Constant(b_off),
            name="power_z"
        )
        power_z_layer.trainable = False
        reg_out = power_z_layer(gated_delta)
        reg_out = Reshape((output_units, 1), name="power_regression_reshaped")(reg_out)
        cls_out = Reshape((output_units, 1), name="onoff_classification_reshaped")(cls_out)

        disaggregation_model = Model(
            inputs=[ref_signal, query_signal],
            outputs=[reg_out, cls_out],
            name="disaggregation_multitask_model"
        )

        disaggregation_model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss={
                "power_regression_reshaped": "mse",
                "onoff_classification_reshaped": "binary_crossentropy",
            },
            loss_weights={
                "power_regression_reshaped": 1.0,
                "onoff_classification_reshaped": 1.0,
            },
            metrics={
                "power_regression_reshaped": ["mae"],
                "onoff_classification_reshaped": [
                    "accuracy",
                    BinaryF1(threshold=0.5, name="f1")
                ],
            },
        )

        return disaggregation_model
    
    def train_model(
        self,
        ref_signals,
        query_signals,
        y_power,
        y_on,
        window_keys,
        batch_size=1024,
        epochs=1000,
        patience=5,
        min_delta=1e-4,
        val_home_fraction=0.2,
        split_seed=42,
    ):
        """
        Train the multitask model with a validation split by home.

        ``window_keys`` associates every window with its source building, so
        buildings held out for validation do not appear in training.
        """

        ref_signals = np.asarray(ref_signals)
        query_signals = np.asarray(query_signals)
        y_power = np.asarray(y_power)
        y_on = np.asarray(y_on)

        n = len(window_keys)
        assert ref_signals.shape[0] == n
        assert query_signals.shape[0] == n
        assert y_power.shape[0] == n
        assert y_on.shape[0] == n

        self.disaggregator_model = self.build_disaggregation_model()

        home_ids = np.array([str(k).rsplit("_", 1)[-1] for k in window_keys])
        unique_homes = np.unique(home_ids)

        rng = np.random.default_rng(split_seed)
        n_val_homes = max(1, int(round(val_home_fraction * len(unique_homes))))
        n_val_homes = min(n_val_homes, len(unique_homes) - 1) if len(unique_homes) > 1 else 1

        val_homes = rng.choice(unique_homes, size=n_val_homes, replace=False)
        val_mask = np.isin(home_ids, val_homes)
        train_mask = ~val_mask

        ref_train, ref_val = ref_signals[train_mask], ref_signals[val_mask]
        query_train, query_val = query_signals[train_mask], query_signals[val_mask]
        y_power_train, y_power_val = y_power[train_mask], y_power[val_mask]
        y_on_train, y_on_val = y_on[train_mask], y_on[val_mask]

        print(f"Unique homes total: {len(unique_homes)}")
        print(f"Train homes: {len(np.unique(home_ids[train_mask]))}, Val homes: {len(np.unique(home_ids[val_mask]))}")
        print("Val homes:", sorted(map(str, val_homes.tolist())))

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=1,
        )

        model_checkpoint = ModelCheckpoint(
            self.disaggregator_model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        )

        feature_extractor_saver = FeatureExtractorSaver(
            model=self.disaggregator_model,
            save_path=self.embedding_model_path,
        )

        head_saver = DisaggHeadSaver(
            disagg_model=self.disaggregator_model,
            save_path=self.head_model_path,
        )

        history = self.disaggregator_model.fit(
            x=[ref_train, query_train],
            y={
                "power_regression_reshaped": y_power_train,
                "onoff_classification_reshaped": y_on_train,
            },
            validation_data=(
                [ref_val, query_val],
                {
                    "power_regression_reshaped": y_power_val,
                    "onoff_classification_reshaped": y_on_val,
                },
            ),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[
                early_stopping,
                model_checkpoint,
                feature_extractor_saver,
                head_saver,
            ],
            verbose=1,
        )

        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        plt.plot(history.history["loss"], label="Training Total Loss")
        plt.plot(history.history["val_loss"], label="Validation Total Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Training and Validation Loss - Multitask Disaggregation")
        plt.grid(True)
        plt.show()

        print("Training completed. Best model saved to:", self.disaggregator_model_path)

        return history

    
class FeatureExtractorSaver(Callback):
    """Save the shared embedding model when validation loss improves."""
    def __init__(self, model, save_path):
        super().__init__()
        self.disaggregator_model = model
        self.best_val_loss = float('inf')
        self.save_path = save_path

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get('val_loss')
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss

            query_signal_input = self.disaggregator_model.get_layer("query_signal").input
            query_features_output = self.disaggregator_model.get_layer("combined_features").input[1]

            query_feature_extractor = Model(inputs=query_signal_input, outputs=query_features_output, name="query_feature_extractor")
            query_feature_extractor.save(self.save_path)

            print(f"Saved feature extractor (val_loss improved to {val_loss:.5f})")

class DisaggHeadSaver(Callback):
    """Save the best multitask prediction head in embedding space."""

    def __init__(self, disagg_model, save_path):
        super().__init__()
        self.disagg_model = disagg_model
        self.best_val_loss = float("inf")
        self.save_path = save_path

    def _collect_needed_layers(self, combined_layer, out_layers):
        """Collect the head layers that connect embeddings to both outputs."""
        needed_layers = set()

        def collect(layer):
            if layer in needed_layers:
                return
            needed_layers.add(layer)
            if layer == combined_layer:
                return
            for node in layer._inbound_nodes:
                in_tensors = node.input_tensors
                if not isinstance(in_tensors, (list, tuple)):
                    in_tensors = [in_tensors]
                for t in in_tensors:
                    if not hasattr(t, "_keras_history"):
                        continue
                    parent_layer = t._keras_history[0]
                    if parent_layer is not None:
                        collect(parent_layer)

        for l in out_layers:
            collect(l)

        needed_layers.add(combined_layer)
        return needed_layers

    @staticmethod
    def _tensor_key(tensor):
        return tensor.ref() if hasattr(tensor, "ref") else tensor

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get("val_loss")
        if val_loss is None:
            return

        if val_loss >= self.best_val_loss:
            return

        self.best_val_loss = val_loss
        print(f"\n[HeadSaver] Saving head (new best val_loss={val_loss:.5f})")

        combined_layer = self.disagg_model.get_layer("combined_features")

        reg_out_layer = self.disagg_model.get_layer("power_regression_reshaped")
        cls_out_layer = self.disagg_model.get_layer("onoff_classification_reshaped")

        out_layers = [reg_out_layer, cls_out_layer]

        inputs_to_combined = combined_layer.input
        if not isinstance(inputs_to_combined, (list, tuple)) or len(inputs_to_combined) != 2:
            raise ValueError(
                "'combined_features' is expected to take exactly two inputs "
                "(ref_embedding, query_embedding). Got: "
                f"{inputs_to_combined}"
            )

        ref_emb_tensor, query_emb_tensor = inputs_to_combined
        ref_dim   = int(ref_emb_tensor.shape[-1])
        query_dim = int(query_emb_tensor.shape[-1])

        needed_layers = self._collect_needed_layers(combined_layer, out_layers)

        ref_in   = Input(shape=(ref_dim,),   name="ref_embedding")
        query_in = Input(shape=(query_dim,), name="query_embedding")

        tensor_map = {
            self._tensor_key(ref_emb_tensor):   ref_in,
            self._tensor_key(query_emb_tensor): query_in,
        }

        combined_out = combined_layer([ref_in, query_in])

        if isinstance(combined_layer.output, (list, tuple)):
            for orig_t, new_t in zip(combined_layer.output, combined_out):
                tensor_map[self._tensor_key(orig_t)] = new_t
        else:
            tensor_map[self._tensor_key(combined_layer.output)] = combined_out

        processed_layers = {combined_layer}

        max_iters = len(needed_layers) * 3
        for _ in range(max_iters):
            made_progress = False

            for layer in list(needed_layers):
                if layer in processed_layers or layer == combined_layer:
                    continue

                chosen_node = None
                for node in layer._inbound_nodes:
                    in_tensors = node.input_tensors
                    if not isinstance(in_tensors, (list, tuple)):
                        in_tensors = [in_tensors]
                    if all(self._tensor_key(t) in tensor_map for t in in_tensors):
                        chosen_node = node
                        break

                if chosen_node is None:
                    continue

                orig_inputs = chosen_node.input_tensors
                if not isinstance(orig_inputs, (list, tuple)):
                    orig_inputs = [orig_inputs]
                new_inputs = [tensor_map[self._tensor_key(t)] for t in orig_inputs]

                if len(new_inputs) == 1:
                    new_out = layer(new_inputs[0])
                else:
                    new_out = layer(new_inputs)

                orig_outputs = chosen_node.output_tensors
                if not isinstance(orig_outputs, (list, tuple)):
                    orig_outputs = [orig_outputs]

                if isinstance(new_out, (list, tuple)):
                    for ot, nt in zip(orig_outputs, new_out):
                        tensor_map[self._tensor_key(ot)] = nt
                else:
                    tensor_map[self._tensor_key(orig_outputs[0])] = new_out

                processed_layers.add(layer)
                made_progress = True

            if all(l in processed_layers for l in out_layers):
                break

            if not made_progress:
                raise ValueError(
                    "Could not rebuild the head graph: stuck while processing "
                    "layers. Check that 'combined_features' and the head "
                    "output layers are connected as expected."
                )

        reg_out_new = tensor_map[self._tensor_key(reg_out_layer.output)]
        cls_out_new = tensor_map[self._tensor_key(cls_out_layer.output)]

        head_model = Model(
            inputs=[ref_in, query_in],
            outputs=[reg_out_new, cls_out_new],
            name="disagg_head",
        )

        head_model.save(self.save_path)
        print(f"Saved head model to: {self.save_path}")

