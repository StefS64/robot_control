class PID:
    def __init__(
        self,
        gain_prop: float,
        gain_int: float,
        gain_der: float,
        sensor_period: float,
        output_limits: tuple[float, float],
    ):
        self.gain_prop = gain_prop
        self.gain_der = gain_der
        self.gain_int = gain_int
        self.sensor_period = sensor_period
        # TODO: define additional attributes you might need

        self.integral_error = 0.0
        self.output_limits = output_limits
        # END OF TODO

    # TODO: implement function which computes the output signal
    # The controller should output only in the range of output_limits
    def output_signal(
        self, commanded_variable: float, sensor_readings: list[float]
    ) -> float:
        reading_now, reading_prev = sensor_readings

        current_error = reading_now - commanded_variable
        prev_error = reading_prev - commanded_variable

        error_derive = (current_error - prev_error) / self.sensor_period

        self.integral_error += current_error * self.sensor_period

        change = (
            self.gain_prop * current_error
            + self.gain_der * error_derive
            + self.gain_int * self.integral_error
        )

        def clamp(hi, lo, x):
            return max(lo, min(x, hi))

        lower_limit, upper_limit = self.output_limits
        return float(clamp(upper_limit, lower_limit, change))

    # END OF TODO
