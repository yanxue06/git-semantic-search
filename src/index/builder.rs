use std::collections::HashMap;

use chrono::Utc;
use tracing::debug;

use crate::embedding::ModelManager;
use crate::git::CommitInfo;

use super::{IndexEntry, IndexError, SemanticIndex};

/// Collects entries newest first, so the first one is always HEAD.
pub struct IndexBuilder {
    entries: Vec<IndexEntry>,
    /// Entries of the index being updated, by commit hash, until they are kept.
    stored: HashMap<String, IndexEntry>,
    model_manager: ModelManager,
    model_version: String,
    include_diffs: bool,
    created_at: Option<chrono::DateTime<Utc>>,
}

impl IndexBuilder {
    pub fn new(mut model_manager: ModelManager, include_diffs: bool) -> Result<Self, IndexError> {
        model_manager.init()?;
        let model_version = model_manager.model_version();

        Ok(Self {
            entries: Vec::new(),
            stored: HashMap::new(),
            model_manager,
            model_version,
            include_diffs,
            created_at: None,
        })
    }

    pub fn from_existing(
        index: SemanticIndex,
        mut model_manager: ModelManager,
    ) -> Result<Self, IndexError> {
        let model_version = model_manager.model_version();
        // Vectors from two models can't be compared, so appending to an index
        // another model built would corrupt every search over it. Callers
        // rebuild instead; this is the backstop.
        if index.model_version != model_version {
            return Err(IndexError::ModelMismatch {
                index: index.model_version,
                active: model_version,
            });
        }

        model_manager.init()?;
        let include_diffs = index.metadata.include_diffs;
        let created_at = Some(index.metadata.created_at);

        let mut stored = HashMap::new();
        for entry in index.entries {
            stored.insert(entry.commit.hash.clone(), entry);
        }

        Ok(Self {
            entries: Vec::new(),
            stored,
            model_manager,
            model_version,
            include_diffs,
            created_at,
        })
    }

    /// Carry a commit over from the index being updated, vector and all.
    /// Returns false if that index doesn't have it.
    pub fn keep_commit(&mut self, hash: &str) -> bool {
        match self.stored.remove(hash) {
            Some(entry) => {
                self.entries.push(entry);
                true
            }
            None => false,
        }
    }

    pub fn add_commit(&mut self, commit: CommitInfo) -> Result<(), IndexError> {
        debug!("Adding commit: {}", &commit.hash[..7]);

        let text = commit.to_text(self.include_diffs);
        let embedding_array = self.model_manager.encode_document(&text)?;
        let embedding = embedding_array.to_vec();

        let entry = IndexEntry { commit, embedding };
        self.entries.push(entry);

        Ok(())
    }

    pub fn build(self) -> SemanticIndex {
        let last_commit = match self.entries.first() {
            Some(newest) => newest.commit.hash.clone(),
            None => "unknown".to_string(),
        };

        let mut index = SemanticIndex::new(self.model_version, last_commit, self.include_diffs);
        index.entries = self.entries;
        index.metadata.total_commits = index.entries.len();
        index.metadata.updated_at = Utc::now();
        if let Some(created_at) = self.created_at {
            index.metadata.created_at = created_at;
        }

        index
    }
}
