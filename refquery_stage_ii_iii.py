from collections import OrderedDict
import os
import json
import re
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from nilmtk.disaggregate import Disaggregator
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Layer, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
# ---------------------------------------------------------------------- #
# NumPy sliding_window_view compatibility (NumPy < 1.20 fallback)
# ---------------------------------------------------------------------- #
try:
    from numpy.lib.stride_tricks import sliding_window_view
except ImportError:
    from numpy.lib.stride_tricks import as_strided

    def sliding_window_view(x: np.ndarray, window_length: int) -> np.ndarray:
        """
        Basic sliding_window_view fallback for 1D arrays.
        Returns an array of shape (n_windows, window_length).
        """
        x = np.ascontiguousarray(x)
        n = x.size - window_length + 1
        if n <= 0:
            raise ValueError(
                f"window_length {window_length} is too large for array size {x.size}"
            )
        stride = x.strides[0]
        return as_strided(x, shape=(n, window_length), strides=(stride, stride))

class ReferenceNotReadyError(Exception):
    pass
    
class L2Normalize(tf.keras.layers.Layer):
    def __init__(self, axis=1, eps=1e-12, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
        self.eps = eps

    def call(self, x):
        # x / sqrt(max(sum(x^2), eps))
        s = tf.reduce_sum(tf.square(x), axis=self.axis, keepdims=True)
        return x * tf.math.rsqrt(tf.maximum(s, self.eps))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"axis": self.axis, "eps": self.eps})
        return cfg

# ---------------------------------------------------------------------- #
# Trainable ref-embedding layer (ONLY trainable parameter, in ref space)
# ---------------------------------------------------------------------- #
class LearnedRefEmbedding(Layer):
    """
    Layer that contains a single trainable reference embedding of shape (E_ref,).

    Given an input batch of shape (batch_size, E_query), it ignores the values
    and simply broadcasts the same ref embedding to every item in the batch.

    The learned Stage-II reference embedding is passed to the frozen head.
    """

    def __init__(self, ref_embedding_size, **kwargs):
        super().__init__(**kwargs)
        self.ref_embedding_size = ref_embedding_size

    def build(self, input_shape):
        self.ref_emb = self.add_weight(
            name="ref_emb",
            shape=(self.ref_embedding_size,),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        emb = self.ref_emb[tf.newaxis, :]
        batch_size = tf.shape(inputs)[0]
        return tf.tile(emb, [batch_size, 1])  # (B, E_ref)


# ---------------------------------------------------------------------- #
# Main RefQuery disaggregator
# ---------------------------------------------------------------------- #
class RefQuery(Disaggregator):
    """Run RefQuery Stage II adaptation and Stage III disaggregation.

    The pretrained Stage-I query encoder and multitask head are frozen. During
    adaptation, RefQuery learns one randomly initialized reference embedding
    for each appliance using the joint power (MSE) and activation (BCE) loss
    defined in the paper. During inference, those embeddings condition the
    frozen head to estimate appliance power and activation from mains windows.
    """

    def __init__(self, params: dict):
        super().__init__()
        self.MODEL_NAME = "RefQuery"

        self.batch_size = params.get("batch_size", 1024)
        self.random_seed = params.get("random_seed")
        self._rng = np.random.default_rng(self.random_seed)

        # Paths to the models you saved during training
        package_dir = Path(__file__).resolve().parent
        pretrained_dir = package_dir / "pretrained"
        self.query_embedding_path = params.get(
            "query_embedding_path", str(pretrained_dir / "best_embedding_model_E128_H128.h5")
        )
        self.head_path = params.get("head_path", str(pretrained_dir / "best_head_model_E128_H128.h5"))
        self.norm_path = params.get("norm_path", str(pretrained_dir / "norm.json"))

        # Ref optimization hyperparameters
        self.n_epochs = params.get("n_epochs", 1000)
        self.ref_opt_lr = params.get("ref_opt_lr", 1e-2)
        self.estimate_onoff_threshold = bool(params.get("estimate_onoff_threshold", False))
        self.onoff_threshold = 0.5
        self.onoff_threshold_grid = np.linspace(0.01, 1.0, 100, dtype=np.float32)

        # Learned ref embeddings per appliance: {app_name: {"ref_embedding": np.ndarray(E_ref,)}}
        self.appliance_params: OrderedDict[str, dict] = OrderedDict()

        # Load feature extractors and head model
        self._build_and_load_models()

        # Load z-normalization statistics
        self.load_normalization(self.norm_path)

    def load_normalization(self, path='./norm.json'):
        with open(path, "r") as f:
            payload = json.load(f)

        required_fields = (
            "query_mean", "query_std", "power_mean", "power_std",
            "sequence_length", "pred_idx", "frequency",
        )
        missing_fields = [field for field in required_fields if field not in payload]
        if missing_fields:
            raise ValueError(f"Normalization file is missing: {', '.join(missing_fields)}")

        self._query_mean = float(payload["query_mean"])
        self._query_std = float(payload["query_std"])
        self._power_mean = float(payload["power_mean"])
        self._power_std = float(payload["power_std"])
        self.sequence_length = int(payload["sequence_length"])
        self.pred_idx = int(payload["pred_idx"])
        self.sample_rate = float(payload["frequency"])

        self._znorm_fitted = True
        print(f"[norm] Loaded normalization from '{path}'")

    def _znorm_mains_windows(self, v: np.ndarray) -> np.ndarray:
        """
        Given a 1D mains vector v (raw), pad and create sliding windows
        of length L, then z-normalize using query_mean/std.

        Seq2point-style: one window per original sample, aligned so that
        windows[i, self.pred_idx] corresponds to v[i].

        Returns array of shape (len(v), L).
        """
        L = self.sequence_length
        pred_idx = int(self.pred_idx)
        pred_idx = max(0, min(L - 1, pred_idx))  # clamp

        left_pad = pred_idx
        right_pad = L - 1 - pred_idx

        v = v.astype(np.float32)
        v_pad = np.pad(v, (left_pad, right_pad), mode="constant", constant_values=(0, 0))

        windows = sliding_window_view(v_pad, L)  # (len(v), L)
        windows = windows - np.min(windows, axis=1, keepdims=True)
        windows = (windows - self._query_mean) / self._query_std
        return windows.astype(np.float32)

    def _znorm_power(self, v: np.ndarray) -> np.ndarray:
        return ((v.astype(np.float32) - self._power_mean) / self._power_std).astype(
            np.float32
        )

    def _denorm_power(self, v_norm: np.ndarray) -> np.ndarray:
        return v_norm * self._power_std + self._power_mean

    # ------------------------------------------------------------------ #
    # Model loading: Stage-I query encoder and multitask head
    # ------------------------------------------------------------------ #
    def _build_and_load_models(self) -> None:
        # 1) Query embedding model
        if not os.path.exists(self.query_embedding_path):
            raise FileNotFoundError(
                f"Query embedding model not found at '{self.query_embedding_path}'"
            )
        self.query_embedding_model = load_model(
            self.query_embedding_path, compile=False,
                custom_objects={
                    "L2Normalize": L2Normalize,
                    "tf": tf,
                },
        )
        self.query_embedding_model.trainable = False
        for l in self.query_embedding_model.layers:
            l.trainable = False

        q_out_shape = self.query_embedding_model.output_shape
        if len(q_out_shape) != 2:
            raise ValueError(
                f"Expected query embedding model to output (None, E_query), got {q_out_shape}"
            )
        self.query_embedding_size = int(q_out_shape[1])
        print(
            f"[init] Loaded query embedding model with size={self.query_embedding_size}"
        )

        # The head defines the reference-embedding dimension.
        if not os.path.exists(self.head_path):
            raise FileNotFoundError(
                f"Head model not found at '{self.head_path}'. "
                f"Make sure you saved it with DisaggHeadSaver."
            )
        self.head_model = load_model(self.head_path, compile=False,            
            custom_objects={
                "L2Normalize": L2Normalize,
                "tf": tf,
            },
        )
        
        self.head_model.trainable = False
        for l in self.head_model.layers:
            l.trainable = False

        in_shapes = self.head_model.input_shape
        if not isinstance(in_shapes, (list, tuple)) or len(in_shapes) != 2:
            raise ValueError(
                f"Head model should have 2 inputs (ref_emb, query_emb), got {in_shapes}."
            )

        self.ref_embedding_size = int(in_shapes[0][1])
        if in_shapes[1][1] != self.query_embedding_size:
            raise ValueError(
                f"Head query input must have size {self.query_embedding_size}, got {in_shapes}."
            )

        out_shape = self.head_model.output_shape  # (None, output_units)
        if len(out_shape) != 2:
            raise ValueError(
                f"Head output shape should be (None, output_units), got {out_shape}."
            )
        
        self.output_units = 1 #Seq2point

        print(
            f"[init] Loaded head model from '{self.head_path}' "
            f"with output_units={self.output_units} and froze all weights."
        )

        # Sanity: no trainable weights in any frozen model
        assert len(self.query_embedding_model.trainable_weights) == 0
        assert len(self.head_model.trainable_weights) == 0

    # ------------------------------------------------------------------ #
    # NILMtk API: no baseline training
    # ------------------------------------------------------------------ #
    def partial_fit(self, train_mains, train_appliances, **load_kwargs):
        """Run Stage II adaptation on NILMTK's training split.

        NILMTK and NILMTK-Contrib pass ``train_mains`` as a list of mains
        DataFrames and ``train_appliances`` as ``(appliance_name, chunks)``
        pairs.  Those are the exact inputs expected by :meth:`fine_tune`, so
        the training split becomes RefQuery's reference-embedding adaptation
        stage.  The frozen Stage I encoder and head are never retrained here.
        """
        mains = [self._resample_to_method_rate(chunk) for chunk in train_mains]
        appliances = [
            (name, [self._resample_to_method_rate(chunk) for chunk in chunks])
            for name, chunks in train_appliances
        ]
        return self.fine_tune(mains, appliances)

    def _resample_to_method_rate(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Resample a NILMTK chunk to the sampling period stored in norm.json."""
        if not isinstance(chunk.index, pd.DatetimeIndex) or len(chunk) < 2:
            return chunk
        observed_rate = chunk.index.to_series().diff().dropna().dt.total_seconds().median()
        if np.isclose(observed_rate, self.sample_rate):
            return chunk
        frequency = pd.to_timedelta(self.sample_rate, unit="s")
        return chunk.resample(frequency).mean().interpolate(method="time").ffill().bfill()

    # ------------------------------------------------------------------ #
    # Helpers: ref embedding initialization (in ref embedding space)
    # ------------------------------------------------------------------ #
    def _init_ref_emb_random(self, app_name: str) -> np.ndarray:
        """
        Initialize ref embedding as a small random vector (no GT information).
        """
        print(f"[{app_name}] using a random initial reference embedding.")
        emb = self._rng.normal(
            loc=0.0, scale=0.01, size=(self.ref_embedding_size,)
        ).astype(np.float32)
        return emb

    @staticmethod
    def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true).astype(bool).ravel()
        y_pred = np.asarray(y_pred).astype(bool).ravel()

        tp = np.count_nonzero(y_true & y_pred)
        fp = np.count_nonzero(~y_true & y_pred)
        fn = np.count_nonzero(y_true & ~y_pred)
        denom = (2 * tp) + fp + fn
        if denom == 0:
            return 0.0
        return float((2 * tp) / denom)

    def _select_onoff_threshold(
        self,
        cls_probs: np.ndarray,
        y_onoff: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Select the classification threshold with the best F1 on adaptation data.

        Ties keep the threshold closest to ``self.onoff_threshold`` so enabling
        the sweep does not move away from 0.5 unless it improves F1.
        """
        cls_probs = np.asarray(cls_probs, dtype=np.float32).ravel()
        y_onoff = np.asarray(y_onoff, dtype=np.float32).ravel() >= 0.5

        best_threshold = float(self.onoff_threshold)
        best_f1 = self._binary_f1(y_onoff, cls_probs >= best_threshold)
        best_distance = abs(best_threshold - self.onoff_threshold)

        for threshold in self.onoff_threshold_grid:
            threshold = float(threshold)
            f1 = self._binary_f1(y_onoff, cls_probs >= threshold)
            distance = abs(threshold - self.onoff_threshold)
            if (f1 > best_f1) or (np.isclose(f1, best_f1) and distance < best_distance):
                best_threshold = threshold
                best_f1 = f1
                best_distance = distance

        return best_threshold, best_f1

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

        The mask removes a slowly varying baseline with a centered moving
        minimum, thresholds the residual power, removes short ON intervals,
        and bridges short OFF gaps. Durations are converted from seconds with
        the sampling period stored in ``norm.json``.

        Returns:
        mask : np.uint8 array (N,), values in {0,1}.
        """
        from collections import deque

        if threshold_watts is None:
            raise ValueError("`threshold_watts` (Watts) is required.")
        if window_hours is None or float(window_hours) <= 0:
            raise ValueError("`window_hours` must be a positive number (hours).")

        sample_period_s = float(self.sample_rate)  # seconds per sample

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

        # centered moving minimum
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

        # threshold (user-provided)
        mask = (detrended > float(threshold_watts)).astype(np.uint8)

        # Convert duration settings from seconds to samples.
        def to_samples_ge1(seconds: float) -> int:
            return max(1, int(round(float(seconds) / sample_period_s)))

        min_on_samples     = to_samples_ge1(min_on_s)
        bridge_off_samples = to_samples_ge1(min_off_s)             # <<< bridge gaps < min_off_s

        # RLE
        def rle_runs(b):
            i = 0
            while i < N:
                v = b[i]
                j = i + 1
                while j < N and b[j] == v:
                    j += 1
                yield int(v), i, j  # (value, start, end)
                i = j

        # 1) Remove short ON bursts
        if min_on_samples > 1:
            for v, s, e in list(rle_runs(mask)):
                if v == 1 and (e - s) < min_on_samples:
                    mask[s:e] = 0

        # 2) Bridge OFF gaps shorter than min_off_s
        if bridge_off_samples > 0:
            for v, s, e in list(rle_runs(mask)):
                if v == 0 and (e - s) < bridge_off_samples:
                    left_on  = (s > 0) and (mask[s - 1] == 1)
                    right_on = (e < N) and (mask[e] == 1)
                    if left_on and right_on:
                        mask[s:e] = 1

        return mask.astype(np.uint8)

    def fine_tune(
        self,
        fine_tune_elec: Sequence[pd.DataFrame],
        fine_tune_submeters: Sequence[Tuple[str, Sequence[pd.DataFrame]]],
    ) -> None:
        """
        Adapt one randomly initialized reference embedding per appliance.

        The pretrained query encoder and multitask head remain frozen. For
        each appliance, only its reference embedding is optimized with the
        joint normalized-power and ON/OFF losses. Early stopping monitors the
        training loss because Stage II has no validation split.
        """
        import gc

        if not fine_tune_elec:
            raise KeyError("fine_tune_elec must contain at least one mains DataFrame.")

        L = self.sequence_length

        # 1) Build mains design matrix once (windowed mains)
        mains_windows_all = []
        for mains in fine_tune_elec:
            v = mains.values.flatten()
            windows = self._znorm_mains_windows(v)
            mains_windows_all.append(pd.DataFrame(windows))

        X_all = pd.concat(mains_windows_all, axis=0).values.reshape((-1, L, 1))
        N_total = X_all.shape[0]
        print(f"[fine_tune] Prepared {N_total} mains windows (normalized).")

        # 2) Precompute query embeddings ONCE for all appliances
        q_embs_all = self.query_embedding_model.predict(
            X_all, batch_size=self.batch_size, verbose=0
        )  # (N_total, E_q)
        E_q = self.query_embedding_size
        assert q_embs_all.shape[1] == E_q, \
            f"Query embedding dimension mismatch: got {q_embs_all.shape[1]}, expected {E_q}"

        # Freeze the pretrained head during adaptation.
        self.head_model.trainable = False
        for l in self.head_model.layers:
            l.trainable = False

        for app_name, app_df_list in fine_tune_submeters:
            if not app_df_list:
                raise KeyError(
                    f"No submeter data for '{app_name}' to set/fine-tune ref embedding."
                )

            app_tag = re.sub(r"[^0-9a-zA-Z_]+", "_", app_name)

            # Appliance power (1D)
            ap_seq = pd.concat(app_df_list, axis=0).values.flatten().astype(np.float32)

            # ON/OFF target used by the classification loss.
            onoff_full = self.compute_on_mask(
                ap_seq,
                threshold_watts=20,
                window_hours=24,
                min_on_s=60,
                min_off_s=300,
            ).astype(np.float32).reshape(-1, 1)  # (T,1)

            # Power target
            y_power_full = self._znorm_power(ap_seq).reshape(-1, 1)  # (T,1)

            # Align mains windows and appliance samples
            N = min(X_all.shape[0], y_power_full.shape[0], onoff_full.shape[0])
            if N == 0:
                raise KeyError(f"No overlapping samples to fine-tune '{app_name}'.")

            q_embs  = q_embs_all[:N]  # (N, E_q)
            y_power = y_power_full[:N].reshape(N, self.output_units)  # (N,U)
            y_onoff = onoff_full[:N].reshape(N, self.output_units)    # (N,U)

            # Fit targets
            y_fit = [y_power, y_onoff]

            # Random reference embedding.
            init_emb = self._init_ref_emb_random(app_name)

            target_desc = "power+onoff (multitask)"
            print(
                f"[{app_name}] Fine-tuning ref embedding on {q_embs.shape[0]} samples "
                f"(target={target_desc}, embedding space, no val)."
            )

            # Build the adaptation model. Its only trainable weight is the
            # appliance reference embedding.
            E_r = self.ref_embedding_size
            q_in = Input(shape=(E_q,), name=f"q_emb_input_{app_tag}")
            ref_layer = LearnedRefEmbedding(E_r, name=f"ref_emb_{app_tag}")
            r_emb = ref_layer(q_in)
            reg_out, cls_out = self.head_model([r_emb, q_in])
            reg_out_2d = tf.keras.layers.Lambda(
                lambda x: tf.squeeze(x, axis=-1), name=f"reg_out_{app_tag}"
            )(reg_out)
            cls_out_2d = tf.keras.layers.Lambda(
                lambda x: tf.squeeze(x, axis=-1), name=f"cls_out_{app_tag}"
            )(cls_out)
            ref_opt_model = Model(
                inputs=q_in,
                outputs=[reg_out_2d, cls_out_2d],
                name=f"ref_opt_{app_tag}",
            )

            for layer in ref_opt_model.layers:
                if not isinstance(layer, LearnedRefEmbedding):
                    layer.trainable = False
            trainable_weights = ref_opt_model.trainable_weights
            assert len(trainable_weights) == 1 and "ref_emb" in trainable_weights[0].name, \
                f"[{app_name}] Expected only ref_emb trainable, got {[w.name for w in trainable_weights]}"

            ref_opt_model.compile(
                optimizer=Adam(learning_rate=self.ref_opt_lr),
                loss=["mse", "binary_crossentropy"],
            )
            ref_opt_model.get_layer(f"ref_emb_{app_tag}").set_weights([init_emb])

            early_stopping = EarlyStopping(
                monitor="loss",
                patience=5,
                restore_best_weights=True,
                min_delta=1e-4,
                verbose=1,
            )
            ref_opt_model.fit(
                q_embs,
                y_fit,
                epochs=self.n_epochs,
                batch_size=self.batch_size,
                shuffle=True,
                callbacks=[early_stopping],
                verbose=1,
            )

            loss_after = ref_opt_model.evaluate(
                q_embs, y_fit, verbose=0, batch_size=self.batch_size
            )
            if isinstance(loss_after, (list, tuple)) and len(loss_after) >= 3:
                print(
                    f"[{app_name}] Adaptation loss: total={loss_after[0]:.6f}, "
                    f"reg={loss_after[1]:.6f}, cls={loss_after[2]:.6f}"
                )
            else:
                print(f"[{app_name}] Adaptation loss: total={float(loss_after):.6f}")

            final_emb = ref_opt_model.get_layer(f"ref_emb_{app_tag}").get_weights()[0]
            final_emb = final_emb.astype(np.float32)

            onoff_threshold = self.onoff_threshold
            threshold_f1 = None
            if self.estimate_onoff_threshold:
                refb = np.tile(final_emb[None, :], (N, 1))
                _, cls_pred = self.head_model.predict(
                    [refb, q_embs], batch_size=self.batch_size, verbose=0
                )
                onoff_threshold, threshold_f1 = self._select_onoff_threshold(
                    cls_pred.reshape(N), y_onoff.reshape(N)
                )
                print(
                    f"[{app_name}] Selected ON/OFF threshold={onoff_threshold:.3f} "
                    f"on adaptation F1={threshold_f1:.4f}"
                )

            del ref_opt_model
            gc.collect()

            # Save parameters
            self.appliance_params[app_name] = {
                "ref_embedding": final_emb,
                "onoff_threshold": float(onoff_threshold),
                "onoff_threshold_f1": threshold_f1,
            }
            np.save(f"{app_tag}_ref_embedding.npy", final_emb)
    

    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    def refquery(self, mains_chunks: Sequence[pd.DataFrame]) -> List[pd.DataFrame]:
        """
        Disaggregate mains_chunks using seq2point:

        - build z-normalized windows over mains,
        - map each to QUERY embedding via query_embedding_model (frozen),
        - broadcast learned REF embedding and feed [ref_emb, q_emb] into head_model,
        - use the classification head with either the fixed ON/OFF threshold
          or the per-appliance threshold selected during Stage II,
        - zero-out power where mask==0,
        - enforce power_appliance[t] <= mains[t],
        - denormalize predictions to Watts, clip at 0.

        Returns
        -------
        List[pd.DataFrame]
            One DataFrame per mains chunk, columns = appliance names, values = power [W]
            after ON/OFF masking and mains constraint.
        """
        if not self.appliance_params:
            raise ReferenceNotReadyError("No ref embeddings: run fine_tune first.")

        L = self.sequence_length
        outputs: List[pd.DataFrame] = []

        for mains in mains_chunks:
            original_index = mains.index
            mains = self._resample_to_method_rate(mains)
            # mains is expected to be a single-channel DataFrame
            v = mains.values.flatten().astype(np.float32)  # (T_raw,)
            windows = self._znorm_mains_windows(v)
            X = windows.reshape((-1, L, 1))
            N = X.shape[0]

            # Precompute query embeddings
            q_embs = self.query_embedding_model.predict(
                X, batch_size=self.batch_size, verbose=0
            )  # (N, E_query)

            # Make sure we have mains at the same length N (seq2point alignment)
            mains_for_windows = v[:N]
            mains_for_windows = np.clip(mains_for_windows, 0.0, None)  # safety

            est_dict = {}

            for app_name, params in self.appliance_params.items():
                ref_emb = params["ref_embedding"].astype(np.float32)  # (E_ref,)
                thr = float(params.get("onoff_threshold", self.onoff_threshold))


                # Broadcast ref embedding: (N, E_ref)
                refb = np.tile(ref_emb[None, :], (N, 1))

                # head_model has TWO outputs: [regression_output, classification_output]
                reg_pred, cls_pred = self.head_model.predict(
                    [refb, q_embs], batch_size=self.batch_size, verbose=0
                )  # shapes: (N, out_units, 1) each in seq2point

                # Flatten to (N,) for seq2point (out_units == 1)
                reg_pred_norm = reg_pred.reshape(N)
                cls_probs     = cls_pred.reshape(N)  # sigmoid probs in [0,1]

                # ---- ON/OFF mask from classification ----
                raw_mask = (cls_probs >= thr).astype(np.uint8)  # (N,)

                # ---- Power prediction ----
                preds = self._denorm_power(reg_pred_norm)  # back to Watts
                preds = np.where(preds < 0, 0, preds)          # no negative predictions

                # Set predicted power to zero when the appliance is OFF.
                preds = preds * raw_mask  # (N,)

                # ---- Enforce appliance power <= mains power ----
                preds = np.minimum(preds, mains_for_windows)

                # Build time series aligned with mains.index
                # Assumes len(mains.index) == N or that you're using seq2point
                est_series = pd.Series(preds.astype(np.float32), index=mains.index[:N])
                est_dict[app_name] = est_series

            estimates = pd.DataFrame(est_dict, dtype=np.float32)
            if not estimates.index.equals(original_index):
                estimates = estimates.reindex(original_index, method="nearest")
            outputs.append(estimates)

        return outputs


    def disaggregate_chunk(
        self,
        test_main_list: Sequence[pd.DataFrame],
        model=None,
        do_preprocessing: bool = True,
    ) -> List[pd.DataFrame]:
        """
        NILMtk wrapper around refquery.
        `model` override is ignored; this RefQuery is tied to the saved
        Stage-I query-encoder and head weights.
        """
        return self.refquery(test_main_list)
