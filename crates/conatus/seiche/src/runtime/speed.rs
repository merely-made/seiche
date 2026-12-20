use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use euclid::default::Point2D;

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub use seiche_model::pace::monotonic_clock;
pub use seiche_model::pace::{
    DEFAULT_BUDGET_SHARE, FALLBACK_DISPLAY_PERIOD, PaceStats, Speed, StepBudget, display_period,
};

use super::TICK_DURATION;
use crate::{LayoutSnapshot, NodeKey};
#[cfg(feature = "engine")]
use super::{InlinePhysics, LayoutView, TICK_DT, should_tick};
#[cfg(feature = "engine")]
use crate::Simulation;

pub(super) const TICK_NS: u64 = 16_666_667;
pub(super) const TICK_UNITS: u64 = TICK_NS * 1_000;
const METER_FRAMES: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Driver {
    Frame,
    Elapsed,
}

#[derive(Default)]
pub(super) struct Meter {
    frames: VecDeque<(u64, u32)>,
}

impl Meter {
    pub(super) fn record(&mut self, wall_ns: u64, steps: u32) {
        if self.frames.len() == METER_FRAMES {
            self.frames.pop_front();
        }
        self.frames.push_back((wall_ns, steps));
    }

    pub(super) fn clear(&mut self) {
        self.frames.clear();
    }

    pub(super) fn speed(&self) -> Option<f32> {
        let (wall, steps) = self.frames.iter().fold((0u64, 0u64), |(w, s), &(fw, fs)| {
            (w + fw, s + u64::from(fs))
        });
        (wall > 0).then(|| (steps as f64 * TICK_NS as f64 / wall as f64) as f32)
    }
}

pub(super) struct Pace {
    pub(super) speed: Speed,
    pub(super) owed: u64,
    pub(super) driver: Option<Driver>,
    pub(super) budget: Option<StepBudget>,
    forecast: Duration,
    pub(super) previous: Option<HashMap<NodeKey, Point2D<f32>>>,
    pub(super) meter: Meter,
    pub(super) ticks: u64,
    pub(super) budget_bound: bool,
}

impl Default for Pace {
    fn default() -> Self {
        Self {
            speed: Speed::REAL_TIME,
            owed: 0,
            driver: None,
            budget: None,
            forecast: Duration::ZERO,
            previous: None,
            meter: Meter::default(),
            ticks: 0,
            budget_bound: false,
        }
    }
}

impl Pace {
    pub(super) fn for_actor(
        speed: Speed,
        ticks: u64,
        budget: Option<seiche_model::StepBudgetSpec>,
        clock: fn() -> Duration,
    ) -> Self {
        Self {
            speed,
            ticks,
            budget: Some(actor_budget(budget, clock)),
            ..Self::default()
        }
    }

    pub(super) fn forget(&mut self) {
        self.owed = 0;
        self.previous = None;
    }

    pub(super) fn drive(&mut self, driver: Driver) {
        if self.driver != Some(driver) {
            self.owed = 0;
            self.driver = Some(driver);
        }
    }

    pub(super) fn milli(&self) -> u32 {
        if self.speed == Speed::UNCAPPED && self.budget.is_none() {
            Speed::MAX.milli()
        } else {
            self.speed.milli()
        }
    }

    pub(super) fn owe(&mut self, wall_ns: u64) {
        let units = u128::from(wall_ns) * u128::from(self.milli());
        self.owed = self
            .owed
            .saturating_add(units.min(u128::from(u64::MAX)) as u64);
    }

    pub(super) fn owed_steps(&self) -> u32 {
        (self.owed / TICK_UNITS).min(u64::from(u32::MAX)) as u32
    }

    pub(super) fn scaled_cap(&self, cap: u32) -> u32 {
        let scaled = (u64::from(cap) * u64::from(self.milli())).div_ceil(1_000);
        scaled.min(u64::from(u32::MAX)) as u32
    }

    pub(super) fn stats(&self) -> PaceStats {
        PaceStats {
            ticks: self.ticks,
            effective_speed: self.meter.speed(),
            budget_bound: self.budget_bound,
        }
    }
}

#[derive(Default)]
pub(super) struct Stepped {
    pub(super) steps: u32,
    pub(super) budget_bound: bool,
    pub(super) compute: Option<Duration>,
    pub(super) admitted: u32,
    pub(super) admitted_until: Option<Duration>,
}

#[cfg(feature = "engine")]
#[allow(clippy::too_many_arguments)]
pub(super) fn step_owed(
    sim: &mut Simulation,
    pace: &mut Pace,
    ticks_remaining: &mut u32,
    dragging: bool,
    halted: bool,
    cap: u32,
    floor: u32,
    clock: Option<fn() -> Duration>,
) -> Stepped {
    let mut out = Stepped::default();
    let budget = pace.budget.filter(|_| pace.speed > Speed::REAL_TIME);
    let start = clock.map(|now| now());
    if pace.speed < Speed::REAL_TIME
        && pace.previous.is_none()
        && pace.owed < TICK_UNITS
        && should_tick(sim, *ticks_remaining, dragging, halted)
    {
        pace.owed += TICK_UNITS;
    }
    while pace.owed >= TICK_UNITS
        && out.steps < cap
        && should_tick(sim, *ticks_remaining, dragging, halted)
    {
        let gated = budget.is_some() && out.steps >= floor.max(1);
        if let (Some(budget), Some(start)) = (budget, start)
            && gated
            && (budget.clock)().saturating_sub(start) + pace.forecast + budget.margin
                > budget.per_frame
        {
            out.budget_bound = true;
            break;
        }
        if pace.speed < Speed::REAL_TIME {
            pace.previous = Some(sim.positions().collect());
        }
        let before = budget.map(|budget| (budget.clock)());
        sim.tick(TICK_DT);
        if let (Some(budget), Some(before), Some(start)) = (budget, before, start) {
            let after = (budget.clock)();
            let cost = after.saturating_sub(before);
            pace.forecast = cost.max(pace.forecast - pace.forecast / 8);
            if gated {
                out.admitted += 1;
                out.admitted_until = Some(after.saturating_sub(start));
            }
        }
        *ticks_remaining = ticks_remaining.saturating_sub(1);
        pace.ticks += 1;
        pace.owed -= TICK_UNITS;
        out.steps += 1;
    }
    out.compute = clock
        .zip(start)
        .map(|(now, start)| now().saturating_sub(start));
    pace.budget_bound = out.budget_bound;
    out
}

#[cfg(feature = "engine")]
pub(super) fn fold(p: &mut InlinePhysics, view: &mut LayoutView, settling: bool) {
    p.generation = p.generation.wrapping_add(1);
    let mut snapshot = p.sim.snapshot(p.generation);
    draw(&mut p.pace, &mut snapshot, settling);
    view.apply_snapshot(&snapshot);
}

pub(super) fn draw(pace: &mut Pace, snapshot: &mut LayoutSnapshot, settling: bool) {
    if !settling || pace.speed >= Speed::REAL_TIME {
        pace.previous = None;
        return;
    }
    let Some(previous) = &pace.previous else {
        return;
    };
    let alpha = pace.owed as f32 / TICK_UNITS as f32;
    for (node, position) in &mut snapshot.positions {
        if let Some(from) = previous.get(node) {
            *position = from.lerp(*position, alpha);
        }
    }
}

#[cfg(feature = "engine")]
pub(super) fn actor_interval(
    sim: &mut Simulation,
    pace: &mut Pace,
    ticks_remaining: &mut u32,
    dragging: bool,
    halted: bool,
    wall_ns: u64,
) {
    pace.drive(Driver::Frame);
    pace.owe(TICK_NS);
    let clock = pace.budget.map(|budget| budget.clock);
    let stepped = step_owed(
        sim,
        pace,
        ticks_remaining,
        dragging,
        halted,
        u32::MAX,
        1,
        clock,
    );
    let settling = should_tick(sim, *ticks_remaining, dragging, halted);
    if settling {
        pace.owed %= TICK_UNITS;
        pace.meter.record(wall_ns, stepped.steps);
    } else {
        pace.owed = 0;
        pace.meter.clear();
    }
}

pub(super) fn actor_budget(
    spec: Option<seiche_model::StepBudgetSpec>,
    clock: fn() -> Duration,
) -> StepBudget {
    spec.map_or(
        StepBudget {
            per_frame: TICK_DURATION,
            clock,
            margin: Duration::ZERO,
        },
        |spec| StepBudget::from_spec(spec, clock),
    )
}

#[cfg(feature = "actor")]
pub(super) fn thread_clock() -> Duration {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed()
}

#[cfg(feature = "engine")]
pub(super) fn advance_frame(p: &mut InlinePhysics, view: &mut LayoutView) -> bool {
    p.pace.drive(Driver::Frame);
    let moving = should_tick(&p.sim, p.ticks_remaining, p.dragging, p.halted);
    if moving {
        p.pace.owe(TICK_NS);
    }
    let clock = p.pace.budget.map(|budget| budget.clock);
    let stepped = step_owed(
        &mut p.sim,
        &mut p.pace,
        &mut p.ticks_remaining,
        p.dragging,
        p.halted,
        u32::MAX,
        1,
        clock,
    );
    let settling = should_tick(&p.sim, p.ticks_remaining, p.dragging, p.halted);
    settle_meter(p, TICK_NS, stepped.steps, settling);
    fold(p, view, settling);
    settling
}

#[cfg(feature = "engine")]
pub(super) fn settle_meter(p: &mut InlinePhysics, wall_ns: u64, steps: u32, settling: bool) {
    if settling {
        p.pace.owed %= TICK_UNITS;
        p.pace.meter.record(wall_ns, steps);
    } else {
        p.pace.owed = 0;
        p.pace.meter.clear();
    }
}

pub(super) fn nanos(duration: Duration) -> u64 {
    duration.as_nanos().min(u128::from(u64::MAX)) as u64
}

const _: () = assert!(TICK_DURATION.as_nanos() == TICK_NS as u128);

#[cfg(all(test, feature = "engine"))]
mod tests;
