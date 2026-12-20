use super::*;

#[test]
#[ignore = "diagnostic: prints Orbit's term ledger"]
fn diag_orbit_terms() {
    let control = run(
        "instrument control: exclusion alone, no damping",
        &Fixture::p2(),
        19.0,
        0.0,
        vec![Part::new("exclusion", NodeExclusion::default())],
        6,
    );
    let (w, du) = control.exclusion_check.unwrap();
    assert!(
        (w - du).abs() < 0.02 * du.abs(),
        "the ledger books exclusion's work as its energy drop: {w:.0} against {du:.0}"
    );
    for fixture in [Fixture::p2(), Fixture::generated()] {
        run(
            "catalog Orbit",
            &fixture,
            19.0,
            2.5,
            catalog_parts(&fixture, None),
            120,
        );
        for drop in ["exclusion", "gravitation", "counter-damping", "kick"] {
            run(
                &format!("without {drop}"),
                &fixture,
                19.0,
                2.5,
                catalog_parts(&fixture, Some(drop)),
                120,
            );
        }
        let mut with_centring = catalog_parts(&fixture, None);
        with_centring.push(Part::new("centring", Boundary::default()));
        run(
            "with centring (Boundary 0.08)",
            &fixture,
            19.0,
            2.5,
            with_centring,
            120,
        );
    }
}

#[test]
#[ignore = "diagnostic: prints the candidate fixes' readings"]
fn diag_orbit_candidates() {
    let catalog = Recipe::catalog();
    let candidates: Vec<(&str, Recipe)> = vec![
        ("catalog", catalog),
        (
            "brake only",
            Recipe {
                counter: Counter::Brake,
                ..catalog
            },
        ),
        ("reach 2 only", catalog.reach(2.0)),
        (
            "reach 2 + brake",
            Recipe {
                counter: Counter::Brake,
                ..catalog.reach(2.0)
            },
        ),
        (
            "reach 1.5 + brake",
            Recipe {
                counter: Counter::Brake,
                ..catalog.reach(1.5)
            },
        ),
        (
            "reach 3 + brake",
            Recipe {
                counter: Counter::Brake,
                ..catalog.reach(3.0)
            },
        ),
        (
            "reach 2 + cap",
            Recipe {
                counter: Counter::Cap,
                ..catalog.reach(2.0)
            },
        ),
        (
            "reach 2 + centring 0.02",
            Recipe {
                centring: Some(0.02),
                ..catalog.reach(2.0)
            },
        ),
        (
            "reach 2 + softening 72",
            Recipe {
                softening: 72.0,
                ..catalog.reach(2.0)
            },
        ),
        (
            "no exclusion + brake",
            Recipe {
                exclusion: None,
                counter: Counter::Brake,
                ..catalog
            },
        ),
        (
            "tangential only",
            Recipe {
                counter: Counter::Tangential,
                ..catalog
            },
        ),
        (
            "reach 2 + tangential",
            Recipe {
                counter: Counter::Tangential,
                ..catalog.reach(2.0)
            },
        ),
        (
            "reach 3 + tangential",
            Recipe {
                counter: Counter::Tangential,
                ..catalog.reach(3.0)
            },
        ),
        (
            "no exclusion + tangential",
            Recipe {
                exclusion: None,
                counter: Counter::Tangential,
                ..catalog
            },
        ),
    ];
    for fixture in [Fixture::p2(), Fixture::generated()] {
        for (label, recipe) in &candidates {
            run(label, &fixture, 19.0, 2.5, recipe.parts(&fixture), 120);
        }
    }
}

#[test]
#[ignore = "diagnostic: prints the leading candidate's readings"]
fn diag_orbit_leading() {
    let catalog = Recipe::catalog();
    let tangential = |reach: f32| Recipe {
        counter: Counter::Tangential,
        ..catalog.reach(reach)
    };
    let own = Recipe {
        counter: Counter::Own(2.5),
        ..catalog.reach(2.0)
    };
    for fixture in [Fixture::p2(), Fixture::generated()] {
        run(
            "reach 1.5 + tangential",
            &fixture,
            19.0,
            2.5,
            tangential(1.5).parts(&fixture),
            120,
        );
        for damping in [0.82, 0.7] {
            run(
                "reach 2 + tangential",
                &fixture,
                19.0,
                damping,
                tangential(2.0).parts(&fixture),
                120,
            );
        }
        run(
            "reach 2 + tangential",
            &fixture,
            40.0,
            2.5,
            tangential(2.0).parts(&fixture),
            120,
        );
        for damping in [0.82, 0.0] {
            run(
                "reach 2 + own radial damping 2.5",
                &fixture,
                19.0,
                damping,
                own.parts(&fixture),
                120,
            );
        }
    }
}

#[test]
#[ignore = "diagnostic: prints the ruled Orbit over the sweep and at no damping"]
fn diag_orbit_ruled() {
    let catalog = Recipe::catalog();
    let ruled = Recipe {
        counter: Counter::Law,
        centring: Some(0.02),
        ..catalog.reach(2.0)
    };
    let tested = Recipe {
        counter: Counter::Tangential,
        ..ruled
    };
    sweep("ruled (Gravity's Tangential)", &ruled);
    sweep("tested (the diagnostic's Tangential)", &tested);
    for fixture in [Fixture::p2(), Fixture::generated()] {
        run(
            "ruled, no damping",
            &fixture,
            19.0,
            0.0,
            ruled.parts(&fixture),
            120,
        );
        run(
            "control: today's Orbit at no damping",
            &fixture,
            19.0,
            0.0,
            catalog.parts(&fixture),
            120,
        );
    }
}

#[test]
#[ignore = "diagnostic: prints the ruled Orbit and floored variants at no damping"]
fn diag_orbit_no_damping() {
    let ruled = Recipe {
        counter: Counter::Law,
        centring: Some(0.02),
        ..Recipe::catalog().reach(2.0)
    };
    sweep_at("ruled, no damping", &ruled, &[0.0]);
    for floor in [0.82, 0.7] {
        sweep_at(
            &format!("ruled + radial floor {floor}, no damping"),
            &Recipe {
                counter: Counter::Own(floor),
                ..ruled
            },
            &[0.0],
        );
    }
}

#[test]
#[ignore = "diagnostic: prints the floored Orbit at four dampings"]
fn diag_orbit_floor() {
    let ruled = Recipe {
        counter: Counter::Law,
        centring: Some(0.02),
        ..Recipe::catalog().reach(2.0)
    };
    sweep_at("ruled with its floor", &ruled, &[0.0, 0.7, 0.82, 2.5]);
    sweep_at(
        "control: no floor",
        &Recipe {
            radial_floor: 0.0,
            ..ruled
        },
        &[0.0],
    );
}
