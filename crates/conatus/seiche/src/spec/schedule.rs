use super::*;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Stage {
    pub node: Node,
    pub stop: Stop,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub capture: Option<Role>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "kebab-case")
)]
pub enum Stop {
    Rest,
    Frames(u32),
    LawDone,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "kebab-case", deny_unknown_fields)
)]
pub enum Realization {
    Integrate {
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        damping: Option<f64>,
    },
}

impl Default for Realization {
    fn default() -> Self {
        Realization::Integrate { damping: None }
    }
}

impl Realization {
    pub(super) fn damping(&self) -> Option<f64> {
        match self {
            Realization::Integrate { damping } => *damping,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Target {
    pub arrangement: String,
    #[cfg_attr(feature = "serde", serde(default = "default_pull"))]
    pub anchored_pull: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub default_role: Role,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub groups: Option<GroupRoles>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "BTreeMap::is_empty")
    )]
    pub items: BTreeMap<String, Role>,
}

#[cfg(feature = "serde")]
fn default_pull() -> f64 {
    f64::from(crate::DEFAULT_ANCHOR_STIFFNESS)
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct GroupRoles {
    pub channel: String,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "BTreeMap::is_empty")
    )]
    pub roles: BTreeMap<String, Role>,
}

impl Target {
    pub(super) fn check(&self) -> Result<(), SpecError> {
        check_number(Some(self.anchored_pull), "target", "anchored_pull")?;
        if let Some(groups) = &self.groups
            && !groups.channel.starts_with("groups.")
        {
            return Err(SpecError::Invalid {
                path: "target.groups".into(),
                reason: format!(
                    "group roles are keyed by a groups.* channel, not {}",
                    groups.channel
                ),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Bar {
    pub observable: Observable,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub at_least: Option<f64>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub at_most: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetAt {
    Law,
    Overlay,
}

impl PresetAt {
    pub(super) fn word(self) -> &'static str {
        match self {
            PresetAt::Law => "law",
            PresetAt::Overlay => "overlay",
        }
    }
}
