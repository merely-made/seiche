use std::time::Duration;

pub use seiche_model::pace::{ElapsedStepConfig, ElapsedStepReport, TICK_DURATION};

#[cfg(feature = "engine")]
use super::speed::{self, Driver, TICK_UNITS};
use super::{LayoutView, Physics};
#[cfg(feature = "engine")]
use super::should_tick;

impl Physics {
    pub fn reset_elapsed(&mut self) {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => {
                if p.pace.driver == Some(Driver::Elapsed) {
                    p.pace.forget();
                }
            },
            Self::Actor(_) | Self::Remote(_) => {},
        }
    }

    #[cfg_attr(not(feature = "engine"), allow(unused_variables))]
    pub fn advance_elapsed(
        &mut self,
        view: &mut LayoutView,
        elapsed: Duration,
        config: ElapsedStepConfig,
    ) -> ElapsedStepReport {
        match self {
            #[cfg(feature = "engine")]
            Self::Inline(p) => {
                p.pace.drive(Driver::Elapsed);
                let milli = u64::from(p.pace.milli());
                let accepted = elapsed.min(config.max_elapsed);
                p.pace.owe(speed::nanos(accepted));
                let owed_steps = p.pace.owed_steps();
                let cap = p.pace.scaled_cap(config.max_steps);
                let floor = (speed::nanos(accepted) / speed::TICK_NS)
                    .min(u64::from(config.max_steps)) as u32;
                let clock = p.pace.budget.map(|budget| budget.clock);
                let stepped = speed::step_owed(
                    &mut p.sim,
                    &mut p.pace,
                    &mut p.ticks_remaining,
                    p.dragging,
                    p.halted,
                    cap,
                    floor,
                    clock,
                );
                let settling = should_tick(&p.sim, p.ticks_remaining, p.dragging, p.halted);
                let carried = if settling {
                    p.pace.owed % TICK_UNITS
                } else {
                    0
                };
                let dropped = p.pace.owed - carried;
                speed::settle_meter(p, speed::nanos(elapsed), stepped.steps, settling);
                let report = ElapsedStepReport {
                    steps: stepped.steps,
                    discarded_elapsed: (elapsed - accepted)
                        .saturating_add(Duration::from_nanos(dropped / milli)),
                    carried_elapsed: Duration::from_nanos(carried / milli),
                    settling,
                    owed_steps,
                    budget_bound: stepped.budget_bound,
                    compute: stepped.compute,
                    admitted: stepped.admitted,
                    admitted_until: stepped.admitted_until,
                };
                speed::fold(p, view, settling);
                report
            },
            Self::Actor(_) => ElapsedStepReport {
                settling: self.advance_frame(view),
                ..ElapsedStepReport::default()
            },
            Self::Remote(p) => {
                let before = p.pace.ticks;
                p.fold_latest(view);
                ElapsedStepReport {
                    steps: u32::try_from(p.pace.ticks.saturating_sub(before)).unwrap_or(u32::MAX),
                    settling: p.settling,
                    ..ElapsedStepReport::default()
                }
            },
        }
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests;
