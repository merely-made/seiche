use std::collections::{BTreeMap, HashMap};

use crate::NodeKey;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "kebab-case")
)]
pub enum Role {
    #[default]
    Seeded,
    Anchored,
    Pinned,
}

impl Role {
    pub const ALL: [Role; 3] = [Role::Seeded, Role::Anchored, Role::Pinned];

    pub fn id(self) -> &'static str {
        match self {
            Role::Seeded => "seeded",
            Role::Anchored => "anchored",
            Role::Pinned => "pinned",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Role::Seeded => "Seeded",
            Role::Anchored => "Anchored",
            Role::Pinned => "Pinned",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.id() == id)
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Axes {
    pub x: bool,
    pub y: bool,
}

impl Axes {
    pub const NONE: Axes = Axes { x: false, y: false };
    pub const BOTH: Axes = Axes { x: true, y: true };

    pub fn any(self) -> bool {
        self.x || self.y
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoleTable {
    pub default: Role,
    pub groups: BTreeMap<String, Role>,
    pub items: HashMap<NodeKey, Role>,
}

impl RoleTable {
    pub fn uniform(role: Role) -> Self {
        Self {
            default: role,
            ..Self::default()
        }
    }

    pub fn role(&self, key: NodeKey, group: Option<&str>) -> Role {
        if let Some(role) = self.items.get(&key) {
            return *role;
        }
        group
            .and_then(|group| self.groups.get(group))
            .copied()
            .unwrap_or(self.default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_specific_scope_wins() {
        let (a, b, c) = (NodeKey::new(0), NodeKey::new(1), NodeKey::new(2));
        let mut table = RoleTable::uniform(Role::Anchored);
        table.groups.insert("site".into(), Role::Pinned);
        table.items.insert(c, Role::Seeded);
        assert_eq!(table.role(a, None), Role::Anchored, "the recipe default");
        assert_eq!(
            table.role(b, Some("site")),
            Role::Pinned,
            "a group override"
        );
        assert_eq!(
            table.role(c, Some("site")),
            Role::Seeded,
            "an item overrides its group"
        );
        assert_eq!(RoleTable::default().role(a, None), Role::Seeded, "F23");
        for role in Role::ALL {
            assert_eq!(Role::parse(role.id()), Some(role));
        }
    }
}
