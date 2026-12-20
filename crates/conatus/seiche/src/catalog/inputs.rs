use std::borrow::Cow;
use std::collections::HashMap;

use seiche_model::{
    ForceSetDescriptor, LawInputsData, LawSources, MeaningTable, PhysicsComposition,
    PhysicsDepthSource, PhysicsKindSource, PhysicsLaw, PhysicsMassSource, PhysicsOverlay,
};

use super::algo;
use crate::NodeKey;

pub trait Channels {
    fn mass_degree(&self, nodes: &[NodeKey], edges: &[(NodeKey, NodeKey)]) -> Vec<(NodeKey, f32)>;
    fn mass_pagerank(&self, nodes: &[NodeKey], edges: &[(NodeKey, NodeKey)])
    -> Vec<(NodeKey, f32)>;
    fn groups_coloring(
        &self,
        nodes: &[NodeKey],
        edges: &[(NodeKey, NodeKey)],
    ) -> Vec<(NodeKey, u32)>;
    fn groups_component(
        &self,
        nodes: &[NodeKey],
        edges: &[(NodeKey, NodeKey)],
    ) -> Vec<(NodeKey, u32)>;
    fn groups_degree(&self, nodes: &[NodeKey], edges: &[(NodeKey, NodeKey)])
    -> Vec<(NodeKey, u32)>;
    fn depth_roots(&self, nodes: &[NodeKey], edges: &[(NodeKey, NodeKey)]) -> Vec<(NodeKey, u32)>;
    fn depth_layers(&self, nodes: &[NodeKey], edges: &[(NodeKey, NodeKey)]) -> Vec<(NodeKey, u32)>;
    fn depth_focus(
        &self,
        nodes: &[NodeKey],
        edges: &[(NodeKey, NodeKey)],
        focus: NodeKey,
    ) -> Vec<(NodeKey, u32)>;
    fn edges_spanning(
        &self,
        nodes: &[NodeKey],
        edges: &[(NodeKey, NodeKey)],
    ) -> Vec<(NodeKey, NodeKey)>;
    fn distances_hops(
        &self,
        nodes: &[NodeKey],
        edges: &[(NodeKey, NodeKey)],
    ) -> Vec<(NodeKey, NodeKey, f32)>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeaningGroups<'a> {
    pub groups: Cow<'a, [(NodeKey, u32)]>,
    pub unknown: u32,
}

pub struct LawInputs<'a> {
    pub(super) nodes: Vec<NodeKey>,
    pub(super) edges: Vec<(NodeKey, NodeKey)>,
    pub(super) sites: Cow<'a, HashMap<NodeKey, String>>,
    clusters: Option<Cow<'a, [(NodeKey, u32)]>>,
    meaning: Option<MeaningGroups<'a>>,
    channels: Option<Box<dyn Channels + 'a>>,
    revision: Option<u64>,
}

impl<'a> LawInputs<'a> {
    pub fn from_parts(
        mut nodes: Vec<NodeKey>,
        edges: Vec<(NodeKey, NodeKey)>,
        sites: HashMap<NodeKey, String>,
    ) -> Self {
        nodes.sort_by_key(|key| key.index());
        Self {
            nodes,
            edges,
            sites: Cow::Owned(sites),
            clusters: None,
            meaning: None,
            channels: None,
            revision: None,
        }
    }

    pub fn from_data(data: &LawInputsData) -> LawInputs<'static> {
        LawInputs::from_parts(
            data.nodes.clone(),
            data.edges.clone(),
            data.sites.iter().cloned().collect(),
        )
        .with_revision(data.revision)
        .with_clusters(data.clusters.clone().map(Cow::Owned))
        .with_meaning(data.meaning.clone().map(|table| MeaningGroups {
            groups: Cow::Owned(table.groups),
            unknown: table.unknown,
        }))
    }

    pub fn to_data(&self) -> LawInputsData {
        let mut sites: Vec<(NodeKey, String)> =
            self.sites.iter().map(|(k, v)| (*k, v.clone())).collect();
        sites.sort_by_key(|(key, _)| key.index());
        LawInputsData {
            nodes: self.nodes.clone(),
            edges: self.edges.clone(),
            sites,
            clusters: self.clusters.as_ref().map(|c| c.to_vec()),
            meaning: self.meaning.as_ref().map(|m| MeaningTable {
                groups: m.groups.to_vec(),
                unknown: m.unknown,
            }),
            revision: self.revision,
        }
    }

    #[must_use]
    pub fn with_revision(mut self, revision: Option<u64>) -> Self {
        self.revision = revision;
        self
    }

    pub fn describe(
        &self,
        law: PhysicsLaw,
        composition: Option<&PhysicsComposition>,
        overlays: &[PhysicsOverlay],
        sources: LawSources,
    ) -> ForceSetDescriptor {
        ForceSetDescriptor {
            law,
            composition: composition.cloned(),
            overlays: overlays.to_vec(),
            sources,
            inputs: self.to_data(),
            contact_cutoff: None,
        }
    }

    #[must_use]
    pub fn with_edges(mut self, edges: Vec<(NodeKey, NodeKey)>) -> Self {
        self.edges = edges;
        self
    }

    #[must_use]
    pub fn with_sites(mut self, sites: Cow<'a, HashMap<NodeKey, String>>) -> Self {
        self.sites = sites;
        self
    }

    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Cow<'a, [(NodeKey, u32)]>>) -> Self {
        self.clusters = clusters;
        self
    }

    #[must_use]
    pub fn with_meaning(mut self, meaning: Option<MeaningGroups<'a>>) -> Self {
        self.meaning = meaning;
        self
    }

    #[must_use]
    pub fn with_channels(mut self, channels: Box<dyn Channels + 'a>) -> Self {
        self.channels = Some(channels);
        self
    }

    pub fn nodes(&self) -> &[NodeKey] {
        &self.nodes
    }

    pub fn edges(&self) -> &[(NodeKey, NodeKey)] {
        &self.edges
    }

    pub fn sites(&self) -> &HashMap<NodeKey, String> {
        &self.sites
    }

    fn site_groups(&self) -> Vec<(NodeKey, u32)> {
        let mut ids: HashMap<String, u32> = HashMap::new();
        self.nodes
            .iter()
            .map(|&key| {
                let site = self.sites.get(&key).cloned().unwrap_or_default();
                let next = ids.len() as u32;
                (key, *ids.entry(site).or_insert(next))
            })
            .collect()
    }

    fn cluster_groups(&self) -> Option<Vec<(NodeKey, u32)>> {
        Some(self.clusters.as_ref()?.to_vec())
    }

    fn meaning_groups(&self) -> Option<Vec<(NodeKey, u32)>> {
        let meaning = self.meaning.as_ref()?;
        let of: HashMap<NodeKey, u32> = meaning.groups.iter().copied().collect();
        Some(
            self.nodes
                .iter()
                .map(|&key| (key, of.get(&key).copied().unwrap_or(meaning.unknown)))
                .collect(),
        )
    }

    fn degree_groups(&self) -> Vec<(NodeKey, u32)> {
        match &self.channels {
            Some(channels) => channels.groups_degree(&self.nodes, &self.edges),
            None => algo::degree_bands(&self.nodes, &self.edges),
        }
    }

    pub fn groups(&self, source: PhysicsKindSource) -> Vec<(NodeKey, u32)> {
        match source {
            PhysicsKindSource::Site => self.site_groups(),
            PhysicsKindSource::Cluster => {
                self.cluster_groups().unwrap_or_else(|| self.site_groups())
            },
            PhysicsKindSource::Coloring => self.coloring_groups(),
            PhysicsKindSource::Component => self.component_groups(),
            PhysicsKindSource::Degree => self.degree_groups(),
            PhysicsKindSource::Meaning => {
                self.meaning_groups().unwrap_or_else(|| self.site_groups())
            },
        }
    }

    pub fn coloring_groups(&self) -> Vec<(NodeKey, u32)> {
        match &self.channels {
            Some(channels) => channels.groups_coloring(&self.nodes, &self.edges),
            None => algo::coloring_groups(&self.nodes, &self.edges),
        }
    }

    pub fn component_groups(&self) -> Vec<(NodeKey, u32)> {
        match &self.channels {
            Some(channels) => channels.groups_component(&self.nodes, &self.edges),
            None => algo::component_groups(&self.nodes, &self.edges),
        }
    }

    pub fn page_rank_weights(&self) -> Vec<(NodeKey, f32)> {
        match &self.channels {
            Some(channels) => channels.mass_pagerank(&self.nodes, &self.edges),
            None => algo::page_rank_weights(&self.nodes, &self.edges),
        }
    }

    pub fn mass_values(&self, source: PhysicsMassSource) -> Vec<(NodeKey, f32)> {
        match source {
            PhysicsMassSource::Degree => match &self.channels {
                Some(channels) => channels.mass_degree(&self.nodes, &self.edges),
                None => algo::mass_degree(&self.nodes, &self.edges),
            },
            PhysicsMassSource::PageRank => self.page_rank_weights(),
        }
    }

    pub fn depth_values(
        &self,
        source: PhysicsDepthSource,
        focus: Option<NodeKey>,
    ) -> Vec<(NodeKey, u32)> {
        self.depths(source, focus)
    }

    pub fn masses(&self, source: PhysicsMassSource) -> Vec<(NodeKey, f32)> {
        self.mass_values(source)
            .into_iter()
            .map(|(key, value)| (key, 1.0 + value))
            .collect()
    }

    pub fn kinds(&self, source: PhysicsKindSource) -> (Vec<(NodeKey, u8)>, usize) {
        let groups = self.groups(source);
        let distinct = groups
            .iter()
            .map(|(_, g)| *g)
            .max()
            .map_or(0, |g| g as usize + 1);
        let kind_count = distinct.clamp(1, 8);
        let kinds = groups
            .into_iter()
            .map(|(key, g)| (key, (g as usize % kind_count) as u8))
            .collect();
        (kinds, kind_count)
    }

    pub fn root_depths(&self) -> Vec<(NodeKey, u32)> {
        match &self.channels {
            Some(channels) => channels.depth_roots(&self.nodes, &self.edges),
            None => algo::root_depths(&self.nodes, &self.edges),
        }
    }

    pub fn layer_depths(&self) -> Vec<(NodeKey, u32)> {
        match &self.channels {
            Some(channels) => channels.depth_layers(&self.nodes, &self.edges),
            None => algo::layer_depths(&self.nodes, &self.edges),
        }
    }

    pub fn focus_depths(&self, focus: Option<NodeKey>) -> Vec<(NodeKey, u32)> {
        let Some(focus) = focus else {
            return self.root_depths();
        };
        match &self.channels {
            Some(channels) => channels.depth_focus(&self.nodes, &self.edges, focus),
            None => algo::focus_depths(&self.nodes, &self.edges, focus),
        }
    }

    pub(super) fn depths(
        &self,
        source: PhysicsDepthSource,
        focus: Option<NodeKey>,
    ) -> Vec<(NodeKey, u32)> {
        match source {
            PhysicsDepthSource::Roots => self.root_depths(),
            PhysicsDepthSource::Layers => self.layer_depths(),
            PhysicsDepthSource::Focus => self.focus_depths(focus),
        }
    }

    pub fn skeleton_edges(&self) -> Vec<(NodeKey, NodeKey)> {
        match &self.channels {
            Some(channels) => channels.edges_spanning(&self.nodes, &self.edges),
            None => algo::spanning_edges(&self.nodes, &self.edges),
        }
    }

    pub fn weighted_distances(&self) -> Vec<(NodeKey, NodeKey, f32)> {
        match &self.channels {
            Some(channels) => channels.distances_hops(&self.nodes, &self.edges),
            None => algo::hop_distances(&self.nodes, &self.edges),
        }
    }
}
