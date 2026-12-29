use git2::{ErrorCode, Oid, Repository};
use std::path::Path;
use tracing::debug;

use super::diff::DiffExtractor;
use super::{CommitInfo, GitError};

pub struct RepositoryParser {
    repo: Repository,
}

impl RepositoryParser {
    pub fn new(path: &Path) -> Result<Self, GitError> {
        let repo = Repository::discover(path).map_err(GitError::RepositoryNotFound)?;

        Ok(Self { repo })
    }

    /// The commit HEAD points at.
    pub fn head(&self) -> Result<Oid, GitError> {
        match self.repo.head() {
            Ok(head) => Ok(head.peel_to_commit()?.id()),
            Err(err) if err.code() == ErrorCode::UnbornBranch => Err(GitError::NoHead),
            Err(err) => Err(err.into()),
        }
    }

    /// Every commit HEAD can reach, newest first.
    pub fn history(&self) -> Result<Vec<Oid>, GitError> {
        let mut revwalk = self.repo.revwalk()?;
        revwalk.push(self.head()?)?;
        revwalk.set_sorting(git2::Sort::TOPOLOGICAL | git2::Sort::TIME)?;

        let mut history = Vec::new();
        for oid in revwalk {
            history.push(oid?);
        }
        Ok(history)
    }

    pub fn parse_commit(&self, oid: Oid, include_diff: bool) -> Result<CommitInfo, GitError> {
        let commit = self.repo.find_commit(oid)?;

        // Old commits can be Latin-1. Losing an accent beats losing the message.
        let hash = oid.to_string();
        let author = String::from_utf8_lossy(commit.author().name_bytes()).to_string();
        let message = String::from_utf8_lossy(commit.message_bytes()).to_string();
        let date = chrono::DateTime::from_timestamp(commit.time().seconds(), 0).unwrap_or_default();

        let diff_summary = if include_diff {
            DiffExtractor::extract_diff(&self.repo, &commit)?
        } else {
            String::new()
        };

        debug!("Parsed commit: {} by {} at {}", &hash[..7], author, date);

        Ok(CommitInfo {
            hash,
            author,
            date,
            message,
            diff_summary,
        })
    }

    pub fn parse_commits(&self, include_diffs: bool) -> Result<Vec<CommitInfo>, GitError> {
        let mut commits = Vec::new();
        for oid in self.history()? {
            commits.push(self.parse_commit(oid, include_diffs)?);
        }
        Ok(commits)
    }
}
