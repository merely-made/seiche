use super::*;

impl DynamicsSpec {
    pub fn new(root: Node) -> Self {
        Self {
            version: DYNAMICS_SPEC_VERSION,
            seed: DEFAULT_SEED,
            root,
            channels: BTreeMap::new(),
            realization: Realization::default(),
            target: None,
            bars: Vec::new(),
        }
    }

    #[cfg(feature = "serde")]
    pub(super) fn read(wire: SpecWire, reader: u16) -> Result<Self, SpecVersionError> {
        if wire.version > reader {
            return Err(SpecVersionError {
                found: wire.version,
                reader,
            });
        }
        Ok(Self {
            version: reader,
            seed: wire.seed,
            root: wire.root,
            channels: wire.channels,
            realization: wire.realization,
            target: wire.target,
            bars: wire.bars,
        })
    }

    pub fn depth(&self) -> usize {
        self.root.depth()
    }

    pub fn derive(&self, catalog: &dyn SpecCatalog) -> Result<Derived, SpecError> {
        let depth = self.depth();
        if depth > MAX_DEPTH {
            return Err(SpecError::Depth {
                depth,
                max: MAX_DEPTH,
            });
        }
        check_number(self.realization.damping(), "realization", "damping")?;
        if let Some(target) = &self.target {
            target.check()?;
        }
        let mut leaves = Vec::new();
        self.root
            .declare("root", PresetAt::Law, self.seed, catalog, &mut leaves)?;
        let by_path: HashMap<&str, &DerivedLeaf> = leaves
            .iter()
            .map(|leaf| (leaf.path.as_str(), leaf))
            .collect();
        self.root.admit("root", Context::Root, catalog, &by_path)?;
        Ok(Derived { depth, leaves })
    }
}
