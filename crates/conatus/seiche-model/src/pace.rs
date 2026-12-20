use std::time::Duration;

pub const TICK_DT: f32 = 1.0 / 60.0;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Speed(u32);

impl Speed {
    pub const MIN: Speed = Speed(200);
    pub const MAX: Speed = Speed(50_000);
    pub const REAL_TIME: Speed = Speed(1_000);
    pub const UNCAPPED: Speed = Speed(u32::MAX);

    pub const fn from_milli(milli: u32) -> Self {
        Speed(if milli < Self::MIN.0 {
            Self::MIN.0
        } else if milli > Self::MAX.0 {
            Self::MAX.0
        } else {
            milli
        })
    }

    pub fn from_factor(factor: f32) -> Self {
        if !factor.is_finite() {
            return Self::REAL_TIME;
        }
        Self::from_milli((factor.max(0.0) * 1_000.0).round().min(u32::MAX as f32) as u32)
    }

    pub const fn milli(self) -> u32 {
        self.0
    }

    pub fn factor(self) -> f32 {
        if self == Self::UNCAPPED {
            f32::INFINITY
        } else {
            self.0 as f32 / 1_000.0
        }
    }
}

impl Default for Speed {
    fn default() -> Self {
        Self::REAL_TIME
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepBudget {
    pub per_frame: Duration,
    pub clock: fn() -> Duration,
    pub margin: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StepBudgetSpec {
    pub per_frame: Duration,
    pub margin: Duration,
}

pub const DEFAULT_BUDGET_SHARE: f64 = 0.5;

pub const FALLBACK_DISPLAY_PERIOD: Duration = Duration::from_nanos(16_666_667);

pub fn display_period(millihertz: Option<u32>) -> Duration {
    millihertz
        .filter(|&rate| rate > 0)
        .map_or(FALLBACK_DISPLAY_PERIOD, |rate| {
            Duration::from_nanos(1_000_000_000_000 / u64::from(rate))
        })
}

impl StepBudget {
    pub fn spec(&self) -> StepBudgetSpec {
        StepBudgetSpec {
            per_frame: self.per_frame,
            margin: self.margin,
        }
    }

    pub fn from_spec(spec: StepBudgetSpec, clock: fn() -> Duration) -> Self {
        Self {
            per_frame: spec.per_frame,
            clock,
            margin: spec.margin,
        }
    }

    pub fn of_period(
        period: Duration,
        share: f64,
        clock: fn() -> Duration,
        margin: Duration,
    ) -> Self {
        Self {
            per_frame: period.mul_f64(share),
            clock,
            margin,
        }
    }

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    pub fn for_display(millihertz: Option<u32>) -> Self {
        Self::of_period(
            display_period(millihertz),
            DEFAULT_BUDGET_SHARE,
            monotonic_clock,
            Duration::ZERO,
        )
    }
}

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub fn monotonic_clock() -> Duration {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PaceStats {
    pub ticks: u64,
    pub effective_speed: Option<f32>,
    pub budget_bound: bool,
}

pub const TICK_DURATION: Duration = Duration::from_nanos(16_666_667);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElapsedStepConfig {
    pub max_elapsed: Duration,
    pub max_steps: u32,
}

impl Default for ElapsedStepConfig {
    fn default() -> Self {
        Self {
            max_elapsed: Duration::from_millis(50),
            max_steps: 3,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElapsedStepReport {
    pub steps: u32,
    pub discarded_elapsed: Duration,
    pub carried_elapsed: Duration,
    pub settling: bool,
    pub owed_steps: u32,
    pub budget_bound: bool,
    pub compute: Option<Duration>,
    pub admitted: u32,
    pub admitted_until: Option<Duration>,
}
