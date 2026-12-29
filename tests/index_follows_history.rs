//! The index must hold exactly the commits HEAD can reach, whatever happened to
//! the history since the last run.
//!
//! These drive the binary against real repositories, with the tiny model from
//! `tests/fixtures`, so nothing touches the network. Each test gets its own
//! HOME, which Windows ignores, hence Unix only.
#![cfg(unix)]

use git_semantic::index::{IndexStorage, SemanticIndex};
use std::fs;
use std::process::{Command, Output};
use tempfile::TempDir;

struct Sandbox {
    home: TempDir,
    repo: TempDir,
}

impl Sandbox {
    /// An empty repository, with the tiny model already chosen.
    fn new() -> Self {
        let sandbox = Self {
            home: TempDir::new().unwrap(),
            repo: TempDir::new().unwrap(),
        };
        sandbox.git(1, &["init", "--quiet", "--initial-branch=main"]);
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-mean");
        sandbox.ok(&["model", model]);
        sandbox
    }

    /// Run git in the repository. Commits it makes are dated January `day`.
    fn git(&self, day: u32, args: &[&str]) -> String {
        let date = format!("2024-01-{day:02}T12:00:00Z");
        let output = Command::new("git")
            .args(args)
            .current_dir(self.repo.path())
            .env("HOME", self.home.path())
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "Test Author")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_AUTHOR_DATE", &date)
            .env("GIT_COMMITTER_NAME", "Test Author")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_DATE", &date)
            .output()
            .unwrap();
        assert!(output.status.success(), "git {args:?}: {}", stderr(&output));
        String::from_utf8_lossy(&output.stdout).to_string()
    }

    fn commit(&self, day: u32, message: &str) {
        self.git(
            day,
            &["commit", "--quiet", "--allow-empty", "--message", message],
        );
    }

    /// Run the binary with this sandbox as HOME, inside the repository.
    fn run(&self, args: &[&str]) -> Output {
        let home = self.home.path();
        Command::new(env!("CARGO_BIN_EXE_git-semantic"))
            .args(args)
            .current_dir(self.repo.path())
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("XDG_DATA_HOME", home.join(".local").join("share"))
            .env_remove("RUST_LOG")
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
        String::from_utf8_lossy(&output.stdout).to_string()
    }

    fn load_index(&self) -> SemanticIndex {
        IndexStorage::new(self.repo.path()).unwrap().load().unwrap()
    }

    /// Fail unless the index holds every commit `git log` lists and no others.
    fn assert_index_matches_history(&self) {
        let mut indexed = Vec::new();
        for entry in self.load_index().entries {
            indexed.push(entry.commit.message.trim().to_string());
        }
        indexed.sort();

        let log = self.git(1, &["log", "--format=%s"]);
        let mut history: Vec<&str> = log.lines().collect();
        history.sort();

        assert_eq!(indexed, history);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

#[test]
fn a_merged_branch_is_indexed_even_when_its_commits_are_older() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "base");
    sandbox.git(1, &["switch", "--quiet", "--create", "feature"]);
    sandbox.commit(2, "add google oauth sign in");
    sandbox.commit(3, "handle expired oauth tokens");

    // main moves on and gets indexed before the branch lands, so the branch's
    // commits are all older than the newest one in the index.
    sandbox.git(1, &["switch", "--quiet", "main"]);
    sandbox.commit(5, "update the changelog");
    sandbox.ok(&["index"]);

    sandbox.git(
        6,
        &[
            "merge",
            "--quiet",
            "--no-ff",
            "--message",
            "merge feature",
            "feature",
        ],
    );
    sandbox.ok(&["index"]);

    sandbox.assert_index_matches_history();
}

#[test]
fn a_commit_missing_from_an_older_index_is_filled_in() {
    let sandbox = Sandbox::new();
    for day in 1..=4 {
        sandbox.commit(day, &format!("commit {day}"));
    }
    sandbox.ok(&["index"]);

    // What earlier releases left behind: current with HEAD, but with a hole.
    let storage = IndexStorage::new(sandbox.repo.path()).unwrap();
    let mut index = storage.load().unwrap();
    index.entries.remove(2);
    storage.save(&index).unwrap();

    sandbox.ok(&["index"]);

    sandbox.assert_index_matches_history();
}

#[test]
fn amending_a_commit_embeds_only_that_commit() {
    let sandbox = Sandbox::new();
    for day in 1..=4 {
        sandbox.commit(day, &format!("commit {day}"));
    }
    sandbox.ok(&["index"]);

    sandbox.git(
        5,
        &[
            "commit",
            "--quiet",
            "--amend",
            "--allow-empty",
            "--message",
            "reworded",
        ],
    );
    let stdout = sandbox.ok(&["index"]);

    assert!(stdout.contains("1 new commit"), "{stdout}");
    sandbox.assert_index_matches_history();
}

#[test]
fn commits_that_left_the_history_leave_the_index() {
    let sandbox = Sandbox::new();
    for day in 1..=3 {
        sandbox.commit(day, &format!("commit {day}"));
    }
    sandbox.ok(&["index"]);

    sandbox.git(4, &["reset", "--quiet", "--hard", "HEAD~1"]);
    sandbox.ok(&["index"]);

    sandbox.assert_index_matches_history();
}

#[test]
fn updating_gives_the_same_index_as_rebuilding() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.commit(2, "second");
    sandbox.ok(&["index"]);
    sandbox.commit(3, "third");
    sandbox.ok(&["index"]);
    let updated = sandbox.load_index();

    sandbox.ok(&["index", "--force"]);
    let rebuilt = sandbox.load_index();

    assert_eq!(updated.last_commit, rebuilt.last_commit);
    assert_eq!(updated.entries.len(), rebuilt.entries.len());
    for (left, right) in updated.entries.iter().zip(&rebuilt.entries) {
        assert_eq!(left.commit.hash, right.commit.hash);
        assert_eq!(left.embedding, right.embedding);
    }
}

#[test]
fn a_quick_index_stays_quick_and_still_picks_up_new_commits() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.ok(&["index", "--quick"]);

    for (day, command) in [(2, "index"), (3, "update")] {
        sandbox.commit(day, &format!("before {command}"));
        sandbox.ok(&[command]);

        sandbox.assert_index_matches_history();
        assert!(!sandbox.load_index().metadata.include_diffs);
    }
}

#[test]
fn switching_a_quick_index_to_full_still_takes_force() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.ok(&["index", "--quick"]);

    let stdout = sandbox.ok(&["index", "--full"]);
    assert!(stdout.contains("--force"), "{stdout}");
    assert!(!sandbox.load_index().metadata.include_diffs);

    sandbox.ok(&["index", "--full", "--force"]);
    assert!(sandbox.load_index().metadata.include_diffs);
}

#[test]
fn force_rebuilds_an_index_that_no_longer_loads() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.ok(&["index"]);
    fs::write(sandbox.repo.path().join(".git/semantic-index"), "garbage").unwrap();

    let refused = sandbox.run(&["index"]);
    assert!(!refused.status.success());
    assert!(stderr(&refused).contains("--force"), "{}", stderr(&refused));

    sandbox.ok(&["index", "--force"]);
    sandbox.assert_index_matches_history();
}

#[test]
fn a_repository_without_commits_says_so() {
    let sandbox = Sandbox::new();

    for args in [vec!["index"], vec!["search", "anything"]] {
        let output = sandbox.run(&args);
        assert!(!output.status.success());
        assert!(
            stderr(&output).contains("no commits yet"),
            "{}",
            stderr(&output)
        );
    }
}

#[test]
fn search_says_when_head_has_moved_past_the_index() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.ok(&["index"]);
    let note = "HEAD has moved";

    let current = sandbox.run(&["search", "first"]);
    assert!(!stderr(&current).contains(note), "{}", stderr(&current));

    sandbox.commit(2, "second");
    let behind = sandbox.run(&["search", "first", "--json"]);
    assert!(stderr(&behind).contains(note), "{}", stderr(&behind));
    serde_json::from_slice::<serde_json::Value>(&behind.stdout).unwrap();

    sandbox.ok(&["index"]);
    let caught_up = sandbox.run(&["search", "first"]);
    assert!(!stderr(&caught_up).contains(note), "{}", stderr(&caught_up));
}

#[test]
fn a_branch_without_commits_can_still_search_the_old_index() {
    let sandbox = Sandbox::new();
    sandbox.commit(1, "first");
    sandbox.ok(&["index"]);

    sandbox.git(2, &["switch", "--quiet", "--orphan", "fresh-start"]);

    let stdout = sandbox.ok(&["search", "first"]);
    assert!(stdout.contains("first"), "{stdout}");
}
