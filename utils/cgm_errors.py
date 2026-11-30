"""Realistic CGM sensor errors for the G2P2C / simglucose environment.

Own contribution (BIOE70077 coursework). Extends simglucose's CGMSensor and
adds three error components on top of the simulator's default noise model:

  1. lag        - extra first-order delay between glucose and the sensor reading
  2. calibration - time-varying gain and constant offset: (a0 + a1 * days) * G + b0
  3. dropouts   - signal gaps during which the last valid reading is held

Parameter ranges follow the Dexcom G6 error model of Vettoretti et al.,
Sensors 2019, 19(23):5320 (tau, a0, a1, b0).

With the default arguments the sensor behaves exactly like CGMSensor.
"""
import math
import numpy as np
from simglucose.sensor.cgm import CGMSensor


class RealisticCGMSensor(CGMSensor):
    def __init__(self, params, seed=None, lag_tau=0.0, gain=1.0,
                 gain_drift_per_day=0.0, offset=0.0,
                 dropout_prob=0.0, dropout_len=0):
        # Error settings (store before super().__init__, which calls the seed setter)
        self.lag_tau = float(lag_tau)                    # minutes; 0 = no extra lag
        self.gain = float(gain)                          # a0, unitless
        self.gain_drift_per_day = float(gain_drift_per_day)  # a1, per day
        self.offset = float(offset)                      # b0, mg/dL
        self.dropout_prob = float(dropout_prob)          # chance a gap starts at a sample
        self.dropout_len = float(dropout_len)            # gap length, minutes
        super().__init__(params, seed=seed)

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        # Same noise generator as the parent, plus our own state and a separate
        # random stream for dropouts, so the default noise is left untouched.
        CGMSensor.seed.fset(self, seed)
        self._reset_error_state()

    def _reset_error_state(self):
        self._lagged_G = None
        self._gap_left = 0.0
        self._dropout_rng = np.random.RandomState(
            None if self._seed is None else (self._seed + 12345) % 2**31)
        self.clean_CGM = 0.0                          # latest error-free reading
        self._clean_window = []                       # error-free value at each of the last 5 minutes
        self.clean_CGM_avg = 0.0                      # their 5-min average, as the simulator reports CGM

    def reset(self):
        super().reset()
        self._reset_error_state()

    def _record_clean(self):
        """Keep the error-free value for each simulated minute and average the last 5 exactly as
        simglucose's env.step() averages the sensor output, so clean_CGM_avg equals the
        observation an error-free sensor would have produced."""
        self._clean_window.append(self.clean_CGM)
        self._clean_window = self._clean_window[-int(self.sample_time):]
        avg = 0.0
        for v in self._clean_window:
            avg += v / self.sample_time
        self.clean_CGM_avg = avg

    def measure(self, patient):
        if patient.t % self.sample_time != 0:
            self._record_clean()
            return self._last_CGM                     # zero-order hold between samples

        G_true = patient.observation.Gsub             # true subcutaneous glucose, before any error
        G = G_true

        # 1. Lag: exact discretisation of a first-order filter, dG/dt = (G - G_lag) / tau
        if self.lag_tau > 0:
            if self._lagged_G is None:
                self._lagged_G = G
            alpha = 1.0 - math.exp(-self.sample_time / self.lag_tau)
            self._lagged_G += alpha * (G - self._lagged_G)
            G = self._lagged_G

        # 2. Calibration error: (a0 + a1 * days) * G + b0
        days = patient.t / 1440.0
        G = (self.gain + self.gain_drift_per_day * days) * G + self.offset

        # Default simulator noise and sensor range, as in CGMSensor
        noise = next(self._noise_generator)           # drawn once, shared by both readings below
        # Reading an error-free sensor would give (identical to the original CGMSensor).
        # Used only by the evaluation's start-of-day check, never seen by the agent.
        self.clean_CGM = min(max(G_true + noise, self._params["min"]), self._params["max"])
        self._record_clean()
        CGM = G + noise
        CGM = min(max(CGM, self._params["min"]), self._params["max"])

        # 3. Dropouts: hold the last valid reading during a gap
        if self._gap_left > 0:
            self._gap_left -= self.sample_time
            return self._last_CGM
        if (self.dropout_prob > 0 and self._last_CGM > 0
                and self._dropout_rng.rand() < self.dropout_prob):
            self._gap_left = self.dropout_len - self.sample_time
            return self._last_CGM

        self._last_CGM = CGM
        return CGM


def sensor_error_kwargs(args):
    """Read the error settings from the command-line arguments."""
    return dict(lag_tau=args.cgm_lag_tau, gain=args.cgm_gain,
                gain_drift_per_day=args.cgm_gain_drift, offset=args.cgm_offset,
                dropout_prob=args.cgm_dropout_prob, dropout_len=args.cgm_dropout_len)


def uses_sensor_errors(args):
    """True if any error component is switched on."""
    return (getattr(args, "cgm_lag_tau", 0) > 0 or getattr(args, "cgm_gain", 1) != 1
            or getattr(args, "cgm_gain_drift", 0) != 0 or getattr(args, "cgm_offset", 0) != 0
            or getattr(args, "cgm_dropout_prob", 0) > 0)
